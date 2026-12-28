using RiskPlanning
using RiskPlanning.PathObjectives: slopes
using RiskPlanning.SpaceTimePlanner: _incoming_edges, _sample_states
using StaticArrays

@testset "Soft limit on the risk of a path" begin
	error = TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2)
	walker = Obstacle(regular_polygon(Val(8), 0.25), LinearMotion(SVector(3.0, -2.5), SVector(0.0, 0.8)), ConstantVelocity(position_std = 0.1, noise = 0.08))
	box = Obstacle(box_polygon(0.8, 0.8), SVector(2.0, 0.3), ConstantVelocity(position_std = 0.1))
	scene = RiskPlanning.Scene(Robot(box_polygon(1.2, 0.5), error), (walker, box))
	problem(cost) = PlanningProblem(SVector(0.0, 0.0, 0.0), GoalState(SVector(5.0, 0.0, 0.0), 1e-9), AxisAlignedBox(SVector(-0.5, -3.0, 0.0), SVector(5.5, 3.0, 9.0)),
		CollisionChecker(AxisAlignedBox{3, Float64}[]), SpaceTimeSteering(cost, 1.5, 3.0))
	entries, λ = EntryCountCost(scene), 0.01

	@testset "slopes are the derivatives of the value" begin
		for o in (SoftRiskLimit(0.02), SoftRiskLimit(0.02; steepness = 3.0, time_weight = 0.1), SoftRiskLimit(Inf)), N in (1e-4, 0.0199, 0.021, 0.3)
			h = 1e-7
			dN, dT = slopes(o, () -> N, 8.0)
			@test dN ≈ (path_value(o, N + h, 8.0) - path_value(o, N - h, 8.0)) / 2h rtol = 1e-5
			@test dT ≈ (path_value(o, N, 8.0 + h) - path_value(o, N, 8.0 - h)) / 2h rtol = 1e-5
		end
		@test path_value(SoftRiskLimit(0.02; steepness = 10.0), 0.04, 8.0) ≈ 0.04 + 0.01 * (8 + 10) rtol = 1e-6
		@test path_value(SoftRiskLimit(0.02; steepness = 10.0), 0.01, 8.0) ≈ 0.01 + 0.08 rtol = 1e-4
	end

	@testset "the best of all paths in the graph" begin
		for seed in 1:12, objective in (SoftRiskLimit(0.05; steepness = 3.0), SoftRiskLimit(0.01; steepness = 50.0))
			planner = SpaceTimeGraph(; n_samples = 45, goal_fraction = 0.2, seed, objective)
			p = problem(entries)
			states = _sample_states(planner, p)
			parents = _incoming_edges(states, p, 1.5, 3.0)
			# every path backwards from the goal, one by one
			best = Inf
			function follow(j, N, T)
				j == 1 && return best = min(best, path_value(objective, N, T))
				foreach(((i, c),) -> follow(i, N + c, T), parents[j])
			end
			for j in eachindex(states)
				states[j][1] == 5.0 && states[j][2] == 0.0 && follow(j, 0.0, states[j][3])
			end
			solution = plan!(planner, p)
			@test solution.cost ≈ best rtol = 1e-12
		end
	end

	@testset "without a limit it is the usual cost" begin
		usual = plan!(SpaceTimeGraph(n_samples = 1500, seed = 3), problem(EntryCountCost(scene, λ)))
		soft = plan!(SpaceTimeGraph(n_samples = 1500, seed = 3, objective = SoftRiskLimit(Inf; time_weight = λ)), problem(entries))
		@test soft.path == usual.path
		@test soft.cost ≈ usual.cost
		a, va = refine_path(EntryCountCost(scene, λ), usual.path, 1.5)
		b, vb = refine_path(entries, usual.path, 1.5; objective = SoftRiskLimit(Inf; time_weight = λ))
		@test va ≈ vb rtol = 1e-3
	end

	@testset "a lower limit gives a safer and slower plan" begin
		plans = map((0.1, 0.01, 0.001)) do limit
			objective = SoftRiskLimit(limit; steepness = 30.0, time_weight = 0.1) # time is dear: without a limit the plan takes risks
			solution = plan!(SpaceTimeGraph(; n_samples = 1500, seed = 3, objective), problem(entries))
			path, value = refine_path(entries, solution.path, 1.5; objective)
			@test value <= solution.cost + 1e-3
			(entry_count(entries, path), path[end][3])
		end
		@test issorted(first.(plans); rev = true)
		@test issorted(last.(plans))
		@test all(first.(plans) .<= 1.1 .* (0.1, 0.01, 0.001))
	end

	@test_throws ArgumentError plan!(SpaceTimeGraph(objective = SoftRiskLimit(0.1)), problem(EntryCountCost(scene, λ)))
	@test_throws ArgumentError SoftRiskLimit(0.0)
end
