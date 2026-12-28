using LinearAlgebra
using Random
using RiskPlanning
using RiskPlanning.EntryCount: GaussPoints, UpperBound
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

	error = BicycleError(bike; speed_std = 0.1, steer_std = 0.06)
	obstacle = PoseObstacle(SVector(4.3, 1.2), SVector(0.0, 0.0), person, ConstantVelocity(position_std = 0.1))
	path = [ArcSegment(0.0, 7.0)]
	count(rule, e, h, ob = obstacle, p = path) = pose_entry_count(rule, e, body, (ob,), start, 1.0, p, initial_moments(e; position_std = 0.05, heading_std = h))[1]

	@testset "without heading error every rule gives the count of a polygon that does not turn" begin
		calm = BicycleError(bike; speed_std = 0.1, steer_std = 1e-5)
		near = PoseObstacle(SVector(4.3, 0.8), SVector(0.0, 0.0), person, ConstantVelocity(position_std = 0.1))
		exact = count(FixedHeading(), calm, 1e-5, near)
		@test all(isapprox(count(r, calm, 1e-5, near), exact; rtol = 0.01) for r in (HeadingGrid(41), PeakHeading{1}(), PeakHeading{3}(), FlatFaces()))
	end

	@testset "rules against the full integral and the simulated bicycle" begin
		full = count(HeadingGrid(81), error, 0.03)
		@test count(HeadingGrid(81; side = UpperBound()), error, 0.03) >= full
		@test all(isapprox(count(r, error, 0.03), full; rtol = 0.1) for r in (PeakHeading{1}(), PeakHeading{3}(), FlatFaces()))
		sim = simulate_bicycle(error, body, (obstacle,), start, 1.0, path; position_std = 0.05, heading_std = 0.03, runs = 60_000)
		@test sim.start == 0
		@test abs(sim.entries - full) < 4 * sqrt(full / sim.runs) + 0.08full
		@test sim.collision <= sim.entries
	end
end
