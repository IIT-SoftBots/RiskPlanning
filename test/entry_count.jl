using LinearAlgebra
using Random
using RiskPlanning
using RiskPlanning.EntryCount: JointCovariance
using StaticArrays

_random_law(rng) = begin
	L = randn(rng, 4, 4)
	S = SMatrix{4, 4}(L * L' / 4 + 0.05I)
	i, j = SVector(1, 2), SVector(3, 4)
	JointCovariance(S[i, i], S[j, i], S[j, j])
end

"Scene of the paper: a robot of 1.2 m x 0.5 m crosses the way of a pedestrian."
function _pedestrian_scene()
	robot = TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2)
	S = minkowski_difference(box_polygon(1.2, 0.5), regular_polygon(Val(8), 0.25))
	prediction = ConstantVelocity(position_std = 0.05, velocity_std = 0.05, noise = 0.08)
	return robot, MovingObstacle(SVector(5.5, -4.4), SVector(0.0, 1.0), S, PredictionError(robot, prediction))
end

@testset "Entry count" begin
	@testset "collision set" begin
		S = minkowski_difference(box_polygon(1.2, 0.5), regular_polygon(Val(8), 0.25))
		@test length(S.vertices) == 8
		@test maximum(v -> v[1], S.vertices) ≈ 0.6 + 0.25cospi(1 / 8)
	end

	@testset "bounds hold for random inertial laws" begin
		# one test per rule: the list holds the laws that break it, so a failure prints them
		rng = Xoshiro(3)
		laws = [(_random_law(rng), box_polygon(0.2 + rand(rng), 0.2 + rand(rng), 2π * rand(rng)), 3 * randn(rng, SVector{2}), 1.5 * randn(rng, SVector{2})) for _ in 1:2000]
		filter!(l -> entry_rate(GaussPoints{40}(), l...) > 1e-40, laws)
		@test length(laws) > 1900
		broken(rule, holds) = filter(l -> !holds(entry_rate(rule, l...), entry_rate(GaussPoints{40}(), l...)), laws)
		@test isempty(broken(UpperBound(), (x, exact) -> x >= exact * (1 - 1e-8)))
		@test isempty(broken(OnePointTilted(), (x, exact) -> x >= exact * (1 - 1e-8)))
		@test isempty(broken(LowerBound(), (x, exact) -> x <= exact * (1 + 1e-8)))
		@test isempty(broken(LogQuadratic(), (x, exact) -> isapprox(x, exact; rtol = 0.1)))
	end

	@testset "small disk and frozen error give the old Risk Density" begin
		Σ = SMatrix{2, 2}(0.25, 0.05, 0.05, 0.16)
		r = 0.01
		disk = regular_polygon(Val(64), r)
		old = RDProb(SVector(UncertainObstacle(SVector(2.0, 0.4), Σ, r, 1.0)))
		new = EntryCountCost([MovingObstacle(SVector(2.0, 0.4), SVector(0.0, 0.0), disk, FrozenError(Σ))]; nodes = Val(20))
		a, b = SVector(0.0, 0.0), SVector(4.0, 0.5)
		@test new(SVector(a..., 0.0), SVector(b..., 3.0)) ≈ old(a, b) rtol = 5e-3
	end

	@testset "count against the simulated dynamics" begin
		robot, pedestrian = _pedestrian_scene()
		path = [SVector(10.0k / 20, 0.2sinpi(k / 20), 7.1k / 20) for k in 0:20]
		N = entry_count(EntryCountCost([pedestrian]; rule = GaussPoints{6}()), path)
		sim = simulate_dynamics(robot, (pedestrian,), path; runs = 60_000)
		@test sim.start < 1e-3
		@test abs(sim.entries - N) < 5 * sqrt(N / sim.runs) + 0.02N
		@test sim.collision <= N + 4 * sqrt(N / sim.runs)
	end

	@testset "planning in space-time" begin
		_, pedestrian = _pedestrian_scene()
		cost = EntryCountCost([pedestrian], 0.01)
		problem = PlanningProblem(
			SVector(0.0, 0.0, 0.0), GoalState(SVector(10.0, 0.0, 0.0), 1e-9),
			AxisAlignedBox(SVector(-0.5, -3.0, 0.0), SVector(10.5, 3.0, 12.0)),
			CollisionChecker(AxisAlignedBox{3, Float64}[]), SpaceTimeSteering(cost, 1.5, 2.0),
		)
		solution = plan!(SpaceTimeGraph(n_samples = 2500, seed = 1), problem)
		@test is_successful(solution)
		@test all(diff([x[3] for x in solution.path]) .> 0)
		@test solution.cost ≈ sum(cost(solution.path[i], solution.path[i + 1]) for i in 1:(length(solution.path) - 1))
		path, value = refine_path(cost, solution.path, 1.5)
		@test value < solution.cost
		@test value < 0.0800 # the plan of the paper: 0.040 % risk, 7.93 s
	end
end
