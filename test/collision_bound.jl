using LinearAlgebra
using Random
using RiskPlanning
using RiskPlanning.EntryCountCosts: PieceLaw, GrowingLaw, _majorant, _axis, _det
using RiskPlanning.GaussianIntegrals: log_positive_part
using StaticArrays

@testset "Bound with the integral over the time" begin
	states(solution) = [SVector(p[1], p[2], t) for (p, t) in zip(solution.path.points, solution.path.times)]
	accurate(scene, path) = entry_count(EntryCountCost(scene; nodes = Val(8), step = 0.1), path)

	@testset "the larger covariance" begin
		rng = Xoshiro(1)
		for _ in 1:200
			law = GrowingLaw(0.01 + 0.1rand(rng), 0.01 + 0.2rand(rng), 0.01rand(rng), 0.02rand(rng))
			t1 = rand(rng) < 0.2 ? 0.0 : 8rand(rng)
			t2 = t1 + 0.02 + rand(rng)
			majorant = _majorant(law, t1, t2)
			# the log of the density at the same error is never above the log of the majorant, and the linear part is right
			for t in range(t1, t2; length = 9)
				s, (cov, factor) = _axis(law, t), majorant(t)
				S, B = [s[1] s[2]; s[2] s[3]], [cov.ww[1, 1] (cov.K * cov.ww)[1, 1]; 0 0]
				B[2, 1], B[2, 2] = B[1, 2], cov.cond[1, 1] + cov.K[1, 1]^2 * cov.ww[1, 1]
				@test minimum(eigvals(Symmetric(B - S))) >= -1e-12
				@test factor >= log(det(B) / _det(s)) - 1e-12
			end
		end
	end

	@testset "above the count and close to it" begin
		for k in (1, 2, 5, 9)
			scene = paper_scene(k)
			plan = plan!(SpaceTimeGraph(n_samples = 2000, seed = k, reach = 2.0, sampler = SpaceTimeSampler(goal_bias = 0.03)), SceneProblem(scene); refine = false)
			path = states(plan)
			N = accurate(scene, path)
			values = [collision_bound(scene, path; step).entries / N for step in (1 / 4, 1 / 8, 1 / 16, 1 / 32)]
			@test all(>=(1 - 1e-6), values)
			@test values[3] < 1.02
			@test values[end] <= values[1] + 1e-9
		end
	end

	@testset "the start" begin
		box(x) = Scene(Robot(box_polygon(1.2, 0.5), TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2)), (Obstacle(box_polygon(0.4, 0.4), SVector(x, 0.0), ConstantVelocity(position_std = 0.1)),))
		still = [SVector(0.0, 0.0, 0.0), SVector(0.0, 0.0, 0.1)]
		σ = hypot(0.2, 0.1)
		for x in (0.5, 1.0, 1.5)
			e = σ * randn(Xoshiro(2), 2, 400_000)
			p = count(i -> abs(x + e[1, i]) <= 0.8 && abs(e[2, i]) <= 0.45, axes(e, 2)) / size(e, 2)
			@test collision_bound(box(x), still).start >= p - 4sqrt(p / size(e, 2))
			@test collision_bound(box(x), still).start ≈ p atol = 4sqrt(p / size(e, 2)) # exact for two boxes
		end
	end

	@test_throws ArgumentError collision_bound(Scene(Robot(disk(0.3), ConstantVelocity(position_std = 0.1, velocity_std = 0.1)), (Obstacle(disk(0.3), SVector(1.0, 0.0), ConstantVelocity(position_std = 0.1)),)), [SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 1.0)])

	@testset "the curvature of log ψ falls" begin # used by `UpperBound` to read the smallest curvature at one end
		curvature = [log_positive_part(x)[3] for x in -8:0.01:12]
		@test all(<(0), diff(curvature))
		@test all(x -> 0 < x < 1, curvature)
	end
end
