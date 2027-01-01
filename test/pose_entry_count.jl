using LinearAlgebra
using Random
using RiskPlanning
using StaticArrays
using Statistics

@testset "Bicycle and uncertain heading" begin
	bike = BicycleDynamics(0.7, 0.6)
	body = translate(box_polygon(1.2, 0.5), SVector(0.3, 0.0))
	person = regular_polygon(Val(8), 0.25)
	start = SVector(0.0, 0.0, 0.0)

	@testset "poses and steering" begin
		rng = Xoshiro(1)
		pose() = SVector(4rand(rng), 4rand(rng), 2π * rand(rng))
		pairs = [(pose(), pose()) for _ in 1:2000]
		@test maximum(norm(pose_difference(b, end_pose(a, steer(bike, a, b)))) for (a, b) in pairs) < 1e-9
		@test all(path_length(steer(bike, a, b)) >= hypot(b[1] - a[1], b[2] - a[2]) - 1e-9 for (a, b) in pairs)
		@test all(abs(s.curvature) <= 1 / min_turning_radius(bike) + 1e-12 for (a, b) in pairs for s in steer(bike, a, b))
		@test maximum(norm(pose_compose(a, pose_difference(a, b))[SVector(1, 2)] - b[SVector(1, 2)]) for (a, b) in pairs) < 1e-9
		@test isempty(steer(bike, start, start))
		straight = steer(bike, start, SVector(2.0, 0.0, 0.0))
		@test straight == [ArcSegment(0.0, 2.0)]

		# A turn in place must be expressed as a forward path of three arcs.
		origin = SVector(0.0f0, 0.0f0, 0.0f0)
		target = SVector(0.0f0, 0.0f0, Float32(π))
		turn = steer(BicycleDynamics(0.7f0, 0.6f0), origin, target)
		@test turn isa Vector{ArcSegment{Float32}}
		@test length(turn) == 3
		@test norm(pose_difference(target, end_pose(origin, turn))) < 1e-5
		# the exact motion solves the differential equation
		u, h = SVector(1.3, 0.4), 1e-6
		x = SVector(0.2, -0.1, 0.7)
		@test (propagate(bike, x, u, h) - x) / h ≈ SVector(1.3cos(0.7), 1.3sin(0.7), 1.3tan(0.4) / 0.7) atol = 1e-5
	end

	@testset "noise moves the mean of the pose error towards the inside of a turn" begin
		tracked = BicycleError(bike; speed_std = 0.15, steer_std = 0.12, along = 0.8, lateral = 0.6, heading = 1.2)
		first_error = initial_moments(tracked; position_std = 0.05, heading_std = 0.03)
		MC, κ, h = RiskPlanning.MonteCarlo, 0.489, 0.01
		grid, nominal = MC.sample_path(ArcPath(start, 1.0, [ArcSegment(κ, 4.0)]), h)
		controls = MC._controls(tracked, nominal)
		step, factor = RiskPlanning.ErrorModels.transition(tracked, h), cholesky(Symmetric(first_error.cov)).L
		rng = Xoshiro(3)
		ends = map(1:40_000) do _
			ξ = factor * randn(rng, SVector{5, Float64})
			x, δ = pose_compose(start, ξ[SVector(1, 2, 3)]), ξ[SVector(4, 5)]
			for i in 1:(length(grid) - 1)
				x, δ = MC._drive(rng, tracked, x, δ, controls[i], 1.0, step)
			end
			pose_difference(nominal[end][1], x)
		end
		predicted = propagate_moments(tracked, first_error, 1.0, κ, 4.0)
		@test predicted.mean[2] > 0.01
		@test all(abs.(mean(ends) - predicted.mean[SVector(1, 2, 3)]) .< 0.002)
		straight = propagate_moments(tracked, first_error, 1.0, 0.0, 4.0)
		@test abs(straight.mean[2]) < 1e-9 # by symmetry
	end

	@testset "biarcs" begin
		rng = Xoshiro(2)
		pose() = SVector(4rand(rng), 4rand(rng), 2π * rand(rng))
		pairs = [(pose(), pose()) for _ in 1:5000]
		paths = [(a, b, biarc(bike, a, b)) for (a, b) in pairs]
		found = filter(p -> p[3] !== nothing, paths)
		@test length(found) > 300
		@test maximum(norm(pose_difference(b, end_pose(a, path))) for (a, b, path) in found) < 1e-9
		@test all(abs(s.curvature) <= 1 / min_turning_radius(bike) + 1e-9 for (_, _, path) in found for s in path)
		@test all(path_length(path) >= path_length(steer(bike, a, b)) - 1e-9 for (a, b, path) in found) # Dubins is the shortest
		# one arc or one line is found again, also turned around the plane
		for κ in (-0.9, -0.3, 1e-7, 0.0, 0.4), l in (1e-3, 0.5, 2.5), heading in (0.0, 2.0, -3.0)
			a = SVector(0.3, -0.2, heading)
			path = biarc(bike, a, end_pose(a, [ArcSegment(κ, l)]))
			@test path_length(path) ≈ l rtol = 1e-8
			@test all(s -> isapprox(s.curvature, κ; atol = 1e-6), path)
		end
		u_turn = biarc(bike, start, SVector(0.0, 3.0, Float64(π)))
		@test path_length(u_turn) ≈ 1.5π
		@test isempty(biarc(bike, start, start))
		@test biarc(bike, start, SVector(-2.0, 0.0, 0.0)) === nothing # behind
		@test biarc(bike, start, SVector(0.0, 0.0, 1.0)) === nothing # turning in place
		@test biarc(bike, start, SVector(0.5, 0.5, 0.0)) === nothing # too tight
		# other splits connect more poses and leave the others as they are
		split = [biarc(bike, a, b; any_split = true) for (a, b) in pairs]
		@test all(k -> paths[k][3] === nothing || split[k] == paths[k][3], eachindex(pairs))
		@test sum(!isnothing, split) > 1.15length(found)
		@test maximum(norm(pose_difference(b, end_pose(a, s))) for ((a, b), s) in zip(pairs, split) if s !== nothing) < 1e-6
		@test all(abs(x.curvature) <= 1 / min_turning_radius(bike) + 1e-9 for s in split if s !== nothing for x in s)
		@test biarc(BicycleDynamics(0.7f0, 0.6f0), SVector(0.0f0, 0.0f0, 0.0f0), SVector(3.0f0, 1.0f0, 0.2f0)) isa Vector{ArcSegment{Float32}}
	end

	@testset "the risk of a gentle turn: chains of biarcs find it, chains of Dubins paths do not" begin
		κmax = 1 / min_turning_radius(bike)
		noisy = BicycleError(bike; speed_std = 0.1, steer_std = 0.06)
		turn = [ArcSegment(κmax / 2, 4.0)]
		poses = [end_pose(start, truncate_path(turn, 4.0k / 16)) for k in 0:16]
		chain(connect) = reduce(vcat, [connect(bike, poses[k], poses[k + 1]) for k in 1:16])
		scene = Scene(Robot(body, noisy), (Obstacle(person, SVector(0.2, 3.4), ConstantVelocity(position_std = 0.1)),))
		count(arcs) = pose_entry_count(ContactLines(), scene, ArcPath(start, 1.0, arcs), initial_moments(noisy; position_std = 0.05, heading_std = 0.03))[1]
		@test count(chain(biarc)) ≈ count(turn) rtol = 0.01
		@test count(chain(steer)) > 1.2count(turn)
	end

	error = BicycleError(bike; speed_std = 0.1, steer_std = 0.06)
	still(p; shape = person) = Obstacle(shape, p, ConstantVelocity(position_std = 0.1))
	obstacle = still(SVector(4.3, 1.2))
	path = ArcPath(start, 1.0, [ArcSegment(0.0, 7.0)])
	count(rule, e, h, ob = obstacle; robot = body) =
		pose_entry_count(rule, Scene(Robot(robot, e), (ob,)), path, initial_moments(e; position_std = 0.05, heading_std = h))[1]

	@testset "without heading error every rule gives the count of a polygon that does not turn" begin
		calm = BicycleError(bike; speed_std = 0.1, steer_std = 1e-5)
		near = still(SVector(4.3, 0.8))
		exact = count(FixedHeading(), calm, 1e-5, near)
		@test all(isapprox(count(r, calm, 1e-5, near), exact; rtol = 0.01) for r in (HeadingGrid(41), PeakHeading{1}(), PeakHeading{3}(), FlatFaces(), ContactLines{5}()))
	end

	full = count(HeadingGrid(81), error, 0.03)
	@testset "prepared bicycle contacts and shared path batches" begin
		pc = RiskPlanning.PoseEntryCount
		rule = ContactLines()
		m = initial_moments(error; position_std = 0.05, heading_std = 0.03)
		walker = Obstacle(person, LinearMotion(SVector(4.0, -2.0), SVector(0.0, 0.4)), ConstantVelocity(position_std = 0.1))
		side = still(SVector(2.0, 0.8); shape = box_polygon(0.4, 0.3))
		scene = Scene(Robot(body, error), (walker, side))
		paths = [path, ArcPath(start, 1.2, [ArcSegment(0.2, 4.0)])]
		expected = [pose_entry_count(rule, scene, p, m; t0 = 0.5) for p in paths]
		@test all(pose_entry_counts(rule, scene, paths, m; t0 = 0.5, threaded) == expected for threaded in (false, true))
		far = pc.Encounter(error, start, 1.0, 0.0, m, walker, 0.0)
		g = pc.contact_geometry(rule, body, person)
		@test pc._distant(far, g.reach)
		@test pc._contact_rate(rule, far, g) == pose_entry_rate(rule, far, body, person) == 0.0
		# A complete revolution must preserve the same feasible contacts.
		poses = (SVector(4.0, 0.1, angle) for angle in (-π, -π / 4, 0.0, π / 4, π))
		function rate_at(pose)
			c = pc.Encounter(error, pose, 1.0, 0.0, m, walker, 4.0)
			return pose_entry_rate(rule, c, body, person)
		end
		@test all(isapprox(rate_at(p), rate_at(p + SVector(0, 0, 2π)); atol = 1e-12) for p in poses)
		function covers_contacts(angle, width, i)
			window = (-width, width)
			cone = g.a.cones[i]
			corners = pc._candidate_corners(g.starts, g.b.cones[1][1], cone, angle, window)
			active = mod1.(corners, length(g.b.cones))
			return all(eachindex(g.b.cones)) do j
				j in active && return true
				robot_range = pc._meets(g.b.cones[j], g.a.sides[i].angle + π + angle)
				obstacle_range = pc._against(cone, g.b.sides[j].angle + π - angle)
				return all((robot_range, obstacle_range)) do bounds
					lo, hi = pc._common(bounds, window)
					hi <= lo
				end
			end
		end
		@test all(covers_contacts(k * π / 16, w, i) for k in -48:48, w in (0.01, π / 4, 2.9), i in 1:4)
		# A strongly correlated, positive definite covariance still has a finite density.
		C = @SMatrix [1.0 0.99999999; 0.99999999 1.0]
		W, determinant = pc._precision((; Cρ = C, ww = 0.0), 1.0, 0.0)
		@test W * C ≈ I atol = 1e-7
		@test determinant ≈ inv(det(C)) rtol = 1e-7
	end

	@testset "rules against the full integral" begin
		@test count(HeadingGrid(81; side = UpperBound()), error, 0.03) >= full
		@test all(isapprox(count(r, error, 0.03), full; rtol = 0.1) for r in (PeakHeading{1}(), PeakHeading{3}(), FlatFaces()))
		@test count(ContactLines{5}(), error, 0.03) ≈ full rtol = 0.01
	end

	@testset "the bound over all headings is above, and shrinks towards the count" begin
		coarse, fine = (count(HeadingBound(; Δθ, Δs = 3Δθ), error, 0.03) for Δθ in (0.1, 0.05))
		@test 0.98full < fine < coarse < 1.3full
	end

	@testset "sliding past an obstacle: the likeliest contact is in the middle of a side" begin
		tracked = BicycleError(bike; speed_std = 0.15, steer_std = 0.12, along = 0.8, lateral = 0.6, heading = 1.2)
		scene = Scene(Robot(body, tracked), (Obstacle(person, SVector(4.0, 0.75), ConstantVelocity(position_std = 0.05)),))
		moments = initial_moments(tracked; position_std = 0.05, heading_std = 0.03)
		late = propagate_moments(tracked, moments, 1.0, 0.0, 4.2)
		c = RiskPlanning.PoseEntryCount.Encounter(tracked, SVector(4.2, 0.0, 0.0), 1.0, 0.0, late, scene.obstacles[1], 4.2)
		rates = [pose_entry_rate(r, c, body, person) for r in (HeadingGrid(161), ContactLines(), HeadingBound(; Δθ = 0.02, Δs = 0.05))]
		@test rates[2] ≈ rates[1] rtol = 0.05
		@test 0.95rates[1] < rates[3] < 1.2rates[1]
	end

	@testset "an obstacle far behind a robot with a large heading error" begin # the exponent is no bowl there
		drifting = BicycleError(bike; speed_std = 0.1, steer_std = 0.06)
		moments = propagate_moments(drifting, initial_moments(drifting; position_std = 0.05, heading_std = 0.03), 1.0, 0.0, 8.0)
		for x in -6.0:0.25:-3.0, y in -1.0:0.25:1.0
			c = RiskPlanning.PoseEntryCount.Encounter(drifting, SVector(0.0, 0.0, 0.65), 1.0, 0.2, moments, Obstacle(person, SVector(x, y), ConstantVelocity(position_std = 0.1)), 8.0)
			@test pose_entry_rate(ContactLines(), c, body, person) <= 1e-3 + 2pose_entry_rate(HeadingGrid(161), c, body, person)
		end
	end

	@testset "the mass of a triangle" begin
		mass, rng = RiskPlanning.PoseEntryCount._triangle_mass, Xoshiro(4)
		for size in (0.5, 1.5, 3.5), _ in 1:500
			P = 5rand(rng) * normalize(randn(rng, SVector{3}))
			Q, S = (P + size * rand(rng) * normalize(randn(rng, SVector{3})) for _ in 1:2)
			@test mass(0.0, P, Q, S) ≈ mass(0.0, P, Q, S, Val(40)) rtol = 1e-7
		end
	end

	@testset "a round obstacle" begin
		round, corners = still(SVector(4.3, 1.2); shape = disk(0.25)), still(SVector(4.3, 1.2); shape = outer_polygon(disk(0.25); corner_sides = 6))
		@test count(ContactLines{5}(), error, 0.03, round) ≈ count(HeadingGrid(81), error, 0.03, corners) rtol = 0.015
		@test count(HeadingGrid(81), error, 0.03, round) ≈ count(HeadingGrid(81), error, 0.03, corners) rtol = 0.02
		@test count(ContactLines{5}(), error, 0.03, round) > full # the octagon lies inside the disk
	end

	@testset "against the simulated bicycle" begin
		scene = Scene(Robot(body, error), (obstacle,))
		first_error = initial_moments(error; position_std = 0.05, heading_std = 0.03)
		sim = simulate(scene, path, first_error; runs = 60_000)
		@test sim.start == 0
		@test abs(sim.entries - full) < 4 * sqrt(full / sim.runs) + 0.08full
		@test sim.collision <= sim.entries
		whole, halves = box_polygon(0.6, 0.4), CompoundShape((translate(box_polygon(0.3, 0.4), SVector(-0.15, 0.0)), translate(box_polygon(0.3, 0.4), SVector(0.15, 0.0))))
		starts(S) = start_bound(HeadingBound(), Scene(scene.robot, (Obstacle(S, SVector(1.2, 0.6), ConstantVelocity(position_std = 0.1)),)), path, first_error)
		@test starts(whole) <= starts(halves) <= 2.01 * starts(whole)
		@test sim.collision <= start_bound(HeadingBound(), scene, path, first_error) + count(HeadingBound(), error, 0.03)
	end
end
