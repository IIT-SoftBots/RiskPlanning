using LinearAlgebra
using Random
using RiskPlanning
using StaticArrays

const MC = RiskPlanning.MonteCarlo

@testset "Importance sampling of collisions" begin
	agree(rare, plain) = abs(rare.collision - plain.collision) < 4hypot(rare.collision_error, sqrt(plain.collision / plain.runs))
	person = regular_polygon(Val(8), 0.25)
	walker = Obstacle(person, LinearMotion(SVector(3.0, -3.0), SVector(0.0, 1.0)), ConstantVelocity(position_std = 0.05, velocity_std = 0.05, noise = 0.08))
	box = Obstacle(box_polygon(0.8, 0.6), SVector(4.5, 1.3), ConstantVelocity(position_std = 0.1))
	scene = Scene(Robot(box_polygon(1.2, 0.5), TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2)), (walker, box))
	path = space_time_path([SVector(0.0, 0.0, 0.0), SVector(2.0, 0.6, 2.0), SVector(6.0, 0.0, 5.0)])

	bike = BicycleDynamics(0.7, 0.6)
	tracked = BicycleError(bike; speed_std = 0.15, steer_std = 0.12, along = 0.8, lateral = 0.6, heading = 1.2)
	street = Scene(Robot(translate(box_polygon(1.2, 0.5), SVector(0.3, 0.0)), tracked), (Obstacle(person, SVector(3.0, 0.8), ConstantVelocity(position_std = 0.05)),))
	drive = ArcPath(SVector(0.0, 0.0, 0.0), 1.0, [ArcSegment(0.2, 2.0), ArcSegment(-0.2, 3.0)])
	first_error = initial_moments(tracked; position_std = 0.05, heading_std = 0.03)

	@testset "against plain simulation" begin
		for (arguments, plain_runs) in (((scene, path), 200_000), ((street, drive, first_error), 100_000))
			rare, plain = simulate_rare(arguments...; runs = 10_000), simulate(arguments...; runs = plain_runs)
			@test agree(rare, plain)
			@test rare.weight ≈ 1 atol = 0.06
			@test rare.collision_error < sqrt(rare.collision / rare.runs) # better than as many plain runs
			unguided = simulate_rare(arguments...; runs = 10_000, plain = 1.0)
			@test unguided.weight == 1
			@test agree(unguided, plain)
		end
	end

	@testset "a very rare collision, for two margins" begin
		far = Scene(scene.robot, (Obstacle(person, SVector(3.0, 1.95), ConstantVelocity(position_std = 0.05)),))
		a, b = (simulate_rare(far, path; runs = 20_000, margin = m, seed) for (m, seed) in ((0.1, 1), (0.2, 2)))
		@test 0 < a.collision < 1e-3
		@test abs(a.collision - b.collision) < 4hypot(a.collision_error, b.collision_error)
		corners = [SVector(x..., t) for (x, t) in zip(path.points, path.times)]
		short_edges = [corners[i] + (corners[i + 1] - corners[i]) * s for i in 1:2 for s in 0:0.05:1] # for the integral over time
		N = entry_count(EntryCountCost(far), unique(short_edges))
		@test a.entries ≈ N atol = 4a.entries_error + 0.03N
	end

	@testset "the guide meets the contact that it was given" begin
		rng = Xoshiro(1)
		block = MC.GuideBlock(SMatrix{2, 2}(1.0, 0.2, 0.0, 0.5), fill(SMatrix{2, 2}(1.0, 0.0, 0.1, 0.9), 5), fill(SMatrix{2, 1}(0.0, 0.3), 5), fill(SMatrix{2, 2}(1.0, 0.0, 0.0, 1.0), 6))
		v = randn(rng, 7)
		seen(v) = MC._observe!(zeros(SVector{2, Float64}, 6), block, v, 0, 2, 1)
		P = block.start * block.start'
		for _ in 1:3
			P = block.F[1] * P * block.F[1]' + block.L[1] * block.L[1]'
		end
		target = SVector(0.7, -0.4)
		MC._condition!(v, block, 4, P \ (target - seen(v)[4]), 0, 2, 1)
		@test seen(v)[4] ≈ target
	end
	@test_throws ArgumentError simulate_rare(Scene(Robot(person, FrozenError(SMatrix{2, 2}(0.1, 0.0, 0.0, 0.1))), (box,)), path)
end
