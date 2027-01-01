using ForwardDiff
using LinearAlgebra
using Random
using RiskPlanning
using RiskPlanning.EntryCount: joint_covariance, entry_rate, side_flux, JointCovariance, SideGeometry
using RiskPlanning.GaussianIntegrals: normal_cdf, normal_mass, scaled_normal_mass, log_positive_part, truncated_mean, gauss_nodes
using SpecialFunctions: SpecialFunctions
using StaticArrays

"Entry count of an edge through the public `entry_rate`, without the precomputed constants or the cut of far obstacles."
function _reference_edge_cost(cost::EntryCountCost{K}, a::SVector{3}, b::SVector{3}) where {K}
	dt = b[3] - a[3]
	p, v = SVector(a[1], a[2]), (SVector(b[1], b[2]) - SVector(a[1], a[2])) / dt
	x, w = gauss_nodes(Val(K))
	total = cost.λ * dt
	h = dt / ceil(dt / cost.step - 1e-9)
	for o in cost.targets
		r = sum(Iterators.product(0:h:(dt - h / 2), 1:K)) do (first, i)
			t = a[3] + first + x[i] * h
			g = p + v * (first + x[i] * h) - nominal_position(o.motion, t)
			w[i] * entry_rate(cost.rule, joint_covariance(cost.robot_error, o.error, t), o.boundary, g, v - o.motion.velocity)
		end
		total += o.severity * r * h
	end
	return total
end

function _random_edges(rng, n; lo = SVector(-1.0, -5.0), hi = SVector(11.0, 5.0), vmax = 1.5, horizon = 12.0)
	return map(1:n) do _
		a = SVector(lo[1] + (hi[1] - lo[1]) * rand(rng), lo[2] + (hi[2] - lo[2]) * rand(rng), horizon * rand(rng))
		dt = 2.0 * rand(rng) + 1e-3
		d = vmax * dt * sqrt(rand(rng)) * normalize(randn(rng, SVector{2}))
		(a, SVector(a[1] + d[1], a[2] + d[2], a[3] + dt))
	end
end

"A sliding robot among a moving pedestrian (moments change in time) and still uncertain boxes (moments fixed)."
function _mixed_scene()
	robot = Robot(box_polygon(1.2, 0.5), TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2))
	walking = Obstacle(regular_polygon(Val(8), 0.25), LinearMotion(SVector(5.5, -4.4), SVector(0.0, 1.0)),
		ConstantVelocity(position_std = 0.05, velocity_std = 0.05, noise = 0.08))
	still = Obstacle(box_polygon(0.8, 0.6), LinearMotion(SVector(3.0, 0.4)), ConstantVelocity(position_std = 0.15); severity = 2.0)
	far = Obstacle(box_polygon(0.5, 0.5), LinearMotion(SVector(9.0, 3.5)), FrozenError(SMatrix{2, 2}(0.01, 0.0, 0.0, 0.02)))
	return Scene(robot, (walking, still, far))
end

@testset "Edge pricing" begin
	@testset "error functions and their derivatives" begin
		for x in (-40.0, -7.0, -1.3, 0.0, 0.4, 2.0, 7.5, 40.0)
			@test normal_cdf(x) ≈ SpecialFunctions.erfc(-x / sqrt(2)) / 2 rtol = 1e-13
			@test normal_mass(x, x + 1) ≈ SpecialFunctions.erf(x / sqrt(2), (x + 1) / sqrt(2)) / 2 rtol = 1e-12
			# derivatives of the wrappers against those of SpecialFunctions, which ForwardDiff knows
			@test ForwardDiff.derivative(normal_cdf, x) ≈ ForwardDiff.derivative(t -> SpecialFunctions.erfc(-t / sqrt(2)) / 2, x) rtol = 1e-12
			@test ForwardDiff.derivative(t -> normal_mass(t, t + 1), x) ≈
				ForwardDiff.derivative(t -> SpecialFunctions.erf(t / sqrt(2), (t + 1) / sqrt(2)) / 2, x) rtol = 1e-10 atol = 1e-300
			@test ForwardDiff.derivative(t -> normal_mass(t, 0.3), x) ≈ ForwardDiff.derivative(t -> SpecialFunctions.erf(t / sqrt(2), 0.3 / sqrt(2)) / 2, x) rtol = 1e-10 atol = 1e-300
		end
		# erfcx branches: far tails, where a central difference of the value is still accurate
		for (f, x) in ((t -> scaled_normal_mass(0.1, t, t + 0.7), 3.0), (t -> scaled_normal_mass(0.1, t, t + 0.7), -9.0), (t -> log_positive_part(t)[1], -8.0), (t -> truncated_mean(t, t + 0.5), 6.0))
			h = 1e-6
			@test ForwardDiff.derivative(f, x) ≈ (f(x + h) - f(x - h)) / 2h rtol = 1e-5
		end
	end

	@testset "flux through a side against the integral it stands for" begin
		rng = Xoshiro(3)
		for _ in 1:40
			A = randn(rng, 4, 4)
			Σ = SMatrix{4, 4}(0.1 * (A * A' + 0.1I))
			p, v = SVector(1, 2), SVector(3, 4)
			J = JointCovariance(Σ[p, p], Σ[v, p], Σ[v, v])
			g, dg = randn(rng, SVector{2}), randn(rng, SVector{2})
			a, b = randn(rng, SVector{2}), randn(rng, SVector{2})
			l = norm(b - a)
			n = SVector(b[2] - a[2], a[1] - b[1]) / l
			flux = sum(range(0.5 / 4000, 1 - 0.5 / 4000; length = 4000)) do s # density times mean inward speed, point by point
				w = -(g + a + s * (b - a)) # error that puts the obstacle on this point of the boundary
				speed = dot(dg + J.K * w, n)
				σ = sqrt(dot(n, J.cond * n))
				exp(-dot(w, J.ww_inv * w) / 2) / (2π * sqrt(det(J.ww))) * (speed * normal_cdf(speed / σ) + σ * exp(-(speed / σ)^2 / 2) / sqrt(2π))
			end * l / 4000
			@test side_flux(GaussPoints{20}(), J, SideGeometry(a, b), g, dg) ≈ flux rtol = 1e-4 atol = 1e-8
		end
	end

	@testset "precomputed and cut edges match the reference" begin
		scene = _mixed_scene()
		edges = _random_edges(Xoshiro(11), 3000)
		for cost in (EntryCountCost(scene), EntryCountCost(scene, 0.01; nodes = Val(8)), EntryCountCost(scene; rule = GaussPoints{6}()),
			EntryCountCost(scene; rule = FirstOrder()))
			@test map(o -> o.fixed !== nothing, cost.targets) == (false, true, true)
			fast = [cost(a, b) for (a, b) in edges]
			slow = [_reference_edge_cost(cost, a, b) for (a, b) in edges]
			@test maximum(abs.(fast .- slow)) < 1e-12
			@test count(iszero, fast .- cost.λ .* [b[3] - a[3] for (a, b) in edges]) > 0 # some edges are far from everything
		end
	end

	@testset "lazy graph prices fewer edges for the same plan" begin
		robot = sliding_robot()
		scene = pedestrian_scene(221; robot, pedestrians = 2, uncertain = 3, certain = 1)
		problem = SceneProblem(scene; horizon = 14.0, objective = SoftRiskLimit(0.01; steepness = 100.0))
		plans = map((true, false)) do lazy
			plan!(SpaceTimeGraph(; seed = 4, n_samples = 2000, reach = 3.0, sampler = SpaceTimeSampler(goal_bias = 0.03), lazy), problem; refine = false)
		end
		@test all(is_successful, plans)
		@test plans[1].graph.costs_to_come == plans[2].graph.costs_to_come
		@test plans[1].graph.path == plans[2].graph.path
		@test plans[1].value == plans[2].value
		for seed in 1:6, objective in (problem.objective, WeightedTime(0.01), SoftRiskLimit(Inf)), lazy in (true, false)
			hard = SceneProblem(pedestrian_scene(seed; certain = 1); objective)
			full, pruned = (plan!(SpaceTimeGraph(; seed, n_samples = 1200, reach = 2.5, sampler = SpaceTimeSampler(goal_bias = 0.03), lazy, prune), hard; refine = false).graph for prune in (false, true))
			@test pruned.path == full.path && pruned.cost == full.cost
			@test length(pruned.states) < length(full.states)
		end
	end
end
