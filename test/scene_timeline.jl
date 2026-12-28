using LinearAlgebra
using Random
using RiskPlanning
using RiskPlanning.MonteCarlo: MonteCarlo
using StaticArrays
using Statistics

@testset "One run and the predictions along a plan" begin
	walker = Obstacle(regular_polygon(Val(8), 0.25), LinearMotion(SVector(3.0, -2.0), SVector(0.0, 0.8)), ConstantVelocity(position_std = 0.1, velocity_std = 0.05, noise = 0.08))
	box = Obstacle(box_polygon(0.8, 0.8), SVector(2.0, 1.1), NoError())

	@testset "a robot that does not turn" begin
		scene = RiskPlanning.Scene(Robot(box_polygon(1.2, 0.5), TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2)), (walker, box))
		path = TimedPath([0.0, 2.0, 5.0], [SVector(0.0, 0.0), SVector(2.5, -0.3), SVector(6.0, 0.0)])
		runs = [simulate_run(scene, path; seed) for seed in 1:4000]
		sim = simulate(scene, path; runs = 100_000)
		p = mean(collided, runs)
		@test p ≈ sim.collision atol = 4sqrt(p * (1 - p) / length(runs)) + 0.005
		line = scene_timeline(scene, path)
		@test runs[1].times == line.times
		i = length(line.times) ÷ 2
		@test cov([r.robot[i][SVector(1, 2)] for r in runs]) ≈ line.cov[i][SVector(1, 2), SVector(1, 2)] rtol = 0.1
		states = [SVector(x[1], x[2], t) for (x, t) in zip(path.points, path.times)]
		@test sum(expected_entries(line)[end, :]) ≈ entry_count(EntryCountCost(scene; nodes = Val(12)), states) rtol = 0.02
		@test_throws ArgumentError simulate_run(RiskPlanning.Scene(scene.robot, (Obstacle(box.shape, box.motion, RedrawnError(SMatrix{2, 2}(0.1, 0.0, 0.0, 0.1))),)), path)
	end

	@testset "a bicycle" begin
		error = BicycleError(BicycleDynamics(0.7, 0.6); speed_std = 0.15, steer_std = 0.12, along = 0.8, lateral = 0.6, heading = 1.2)
		scene = RiskPlanning.Scene(Robot(translate(box_polygon(1.2, 0.5), SVector(0.3, 0.0)), error), (walker, box))
		path = ArcPath(SVector(0.0, 0.0, 0.0), 1.2, [ArcSegment(-0.2, 2.0), ArcSegment(0.2, 3.0)])
		start = initial_moments(error; position_std = 0.05, heading_std = 0.03)
		runs = [simulate_run(scene, path, start; seed) for seed in 1:4000]
		sim = simulate(scene, path, start; runs = 100_000)
		p = mean(collided, runs)
		@test p ≈ sim.collision atol = 4sqrt(p * (1 - p) / length(runs)) + 0.005
		line = scene_timeline(scene, path, start)
		errors = [pose_difference(line.nominal[end], r.robot[end]) for r in runs]
		@test cov(errors) ≈ line.cov[end] rtol = 0.12
		count, final = pose_entry_count(ContactLines(), scene, path, start)
		@test sum(expected_entries(line)[end, :]) ≈ count rtol = 0.02
		@test line.cov[end] ≈ final.cov[SVector(1, 2, 3), SVector(1, 2, 3)] rtol = 0.02
	end
end
