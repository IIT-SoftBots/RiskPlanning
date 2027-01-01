using RiskPlanning
using RiskPlanning.PathObjectives: slopes
using RiskPlanning.SpaceTimePlanner: _candidate_parents, _sample_states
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
		for o in (SoftRiskLimit(0.02), SoftRiskLimit(0.02; steepness = 3.0), SoftRiskLimit(Inf), WeightedTime(0.1)), N in (1e-4, 0.0199, 0.021, 0.3)
			h = 1e-7
			dN, dT = slopes(o, () -> N, 8.0)
			δ = N / 1e4
			@test dN ≈ (path_value(o, N + δ, 8.0) - path_value(o, N - δ, 8.0)) / 2δ rtol = 1e-3 atol = 1e-6
			@test dT ≈ (path_value(o, N, 8.0 + h) - path_value(o, N, 8.0 - h)) / 2h rtol = 1e-5
		end
		@test path_value(SoftRiskLimit(0.02; steepness = 10.0), 0.04, 8.0) ≈ 8 + 10 rtol = 1e-6
		@test path_value(SoftRiskLimit(0.02; steepness = 10.0), 0.01, 8.0) ≈ 8 rtol = 1e-4
	end

	@testset "the best of all paths in the graph" begin
		for seed in 1:12, objective in (SoftRiskLimit(0.05; steepness = 3.0), SoftRiskLimit(0.01; steepness = 50.0))
			planner = SpaceTimeGraph(; n_samples = 45, sampler = SpaceTimeSampler(goal_bias = 0.2), seed)
			p = problem(entries)
			states = _sample_states(planner, p)
			parents = [[(i, entries(states[i], states[j])) for i in candidates] for (j, candidates) in enumerate(_candidate_parents(states, p, 1.5, 3.0))]
			# every path backwards from the goal, one by one
			best = Inf
			function follow(j, N, T)
				j == 1 && return best = min(best, path_value(objective, N, T))
				foreach(((i, c),) -> follow(i, N + c, T), parents[j])
			end
			for j in eachindex(states)
				states[j][1] == 5.0 && states[j][2] == 0.0 && follow(j, 0.0, states[j][3])
			end
			for lazy in (true, false), prune in (true, false)
				solution = plan!(SpaceTimeGraph(; n_samples = 45, sampler = SpaceTimeSampler(goal_bias = 0.2), seed, lazy, prune), p; objective)
				@test solution.cost ≈ best rtol = 1e-12
			end
		end
	end

	@testset "weighted time is the count with its own time term" begin
		usual = plan!(SpaceTimeGraph(n_samples = 1500, seed = 3), problem(EntryCountCost(scene, λ)))
		same = plan!(SpaceTimeGraph(n_samples = 1500, seed = 3), problem(entries); objective = WeightedTime(λ))
		@test same.path == usual.path
		@test same.cost ≈ usual.cost
		_, a = refine_path(EntryCountCost(scene, λ), usual.path, 1.5)
		_, b = refine_path(entries, usual.path, 1.5; objective = WeightedTime(λ))
		@test a ≈ b rtol = 1e-3
	end

	@testset "without a limit it is the fastest path" begin
		p = problem(entries)
		solution = plan!(SpaceTimeGraph(n_samples = 1500, seed = 3), p; objective = SoftRiskLimit(Inf))
		arrivals = [x[3] for x in plan!(SpaceTimeGraph(n_samples = 1500, seed = 3, prune = false), p).states if x[1] == 5.0 && x[2] == 0.0]
		@test solution.cost ≈ solution.path[end][3] ≈ minimum(arrivals)
		path, value = refine_path(entries, solution.path, 1.5; objective = SoftRiskLimit(Inf))
		@test value ≈ 5 / 1.5 rtol = 0.01 # a straight line at full speed
	end

	@testset "a lower limit gives a safer and slower plan" begin
		limits = (0.1, 0.01, 0.001)
		plans = map(limits) do limit
			objective = SoftRiskLimit(limit)
			solution = plan!(SpaceTimeGraph(n_samples = 1500, seed = 3), problem(entries); objective)
			path, value = refine_path(entries, solution.path, 1.5; objective)
			@test value <= solution.cost + 1e-3
			@test maximum(hypot((b - a)[1], (b - a)[2]) / (b - a)[3] for (a, b) in zip(path, path[2:end])) < 1.01 * 1.5
			(entry_count(entries, path), path[end][3])
		end
		@test issorted(first.(plans); rev = true)
		@test issorted(last.(plans))
		@test all(first.(plans) .<= 1.1 .* limits)
	end

	@test_throws ArgumentError plan!(SpaceTimeGraph(), problem(EntryCountCost(scene, λ)); objective = SoftRiskLimit(0.1))
	@test_throws ArgumentError SoftRiskLimit(0.0)
end
