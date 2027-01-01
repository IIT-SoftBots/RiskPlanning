using LinearAlgebra
using Random
using RiskPlanning
using RiskPlanning.Dynamics: edge_lower_bound
using RiskPlanning.SceneProblems: body_fits, search_problem
using StaticArrays

const SpaceTime = RiskPlanning.SpaceTimePlanner

"Least cost to the goal position for every way and arrival, by trying all paths through the states."
function _all_ways(states, parents, cost, goal)
	best = Dict{Any, Float64}()
	edges = Dict((i, j) => (cost(states[i], states[j]), SpaceTime._crossings(cost, states[i], states[j])) for j in eachindex(states) for i in parents[j] if isfinite(cost(states[i], states[j])))
	after = [[j for j in eachindex(states) if haskey(edges, (i, j))] for i in eachindex(states)]
	function follow(i, total, way)
		if hypot(states[i][1] - goal[1], states[i][2] - goal[2]) < 1e-9
			best[(i, way)] = min(total, get(best, (i, way), Inf))
		end
		for j in after[i]
			price, step = edges[i, j]
			follow(j, total + price, way .+ step)
		end
	end
	follow(1, 0.0, ntuple(_ -> Int8(0), length(first(values(edges))[2])))
	return best
end

@testset "Several ways around the obstacles" begin
	@testset "crossings" begin
		crossing(a, b; v = (0.0, 0.0)) = SpaceTime._crossing(LinearMotion(SVector(2.0, 1.0), SVector(v...)), SVector(a...), SVector(b...))
		@test crossing((0.0, 0.0, 0.0), (4.0, 0.0, 4.0)) == 1 # below, to the right
		@test crossing((4.0, 0.0, 0.0), (0.0, 0.0, 4.0)) == -1
		@test crossing((0.0, 2.0, 0.0), (4.0, 2.0, 4.0)) == 0 # above
		@test crossing((0.0, 0.0, 0.0), (4.0, 0.0, 4.0); v = (0.0, -1.0)) == 0 # the obstacle has gone below by then
		# a detour that can be pulled straight has the same numbers
		rng = Xoshiro(1)
		for _ in 1:200
			p = [SVector(4rand(rng), rand(rng), t) for t in 0.0:4.0] # all below the obstacle
			@test sum(crossing(p[k], p[k + 1]) for k in 1:4) == crossing(p[1], p[5])
		end
	end

	@testset "labels" begin
		L(cost, way) = SpaceTime.Label{1, Float64, Nothing}(cost, (Int8(way),), 0, 0, nothing)
		labels = typeof(L(0.0, 0))[]
		for (cost, way) in ((3.0, 0), (2.0, 1), (4.0, 0), (1.0, 0), (5.0, 2), (0.5, 3))
			SpaceTime._enter!(labels, L(cost, way), 3)
		end
		@test [(l.cost, l.crossings[1]) for l in labels] == [(0.5, 3), (1.0, 0), (2.0, 1)]
	end

	box(y) = Obstacle(box_polygon(0.8, 0.8), SVector(5.0, y), ConstantVelocity(position_std = 0.1))
	walker = Obstacle(regular_polygon(Val(8), 0.25), LinearMotion(SVector(6.5, -3.0), SVector(0.0, 0.6)), ConstantVelocity(position_std = 0.1, velocity_std = 0.05, noise = 0.08))
	sliding, driving = (SceneProblem(Scene(robot, (box(0.0), box(2.2), walker)); objective = WeightedTime(0.01)) for robot in (sliding_robot(), bicycle_robot()))

	# few random poses connect, so the small graph of a bicycle needs a small room to reach the goal at all
	close = SceneProblem(Scene(bicycle_robot(), (Obstacle(box_polygon(0.3, 0.3), SVector(3.0, 0.0), ConstantVelocity(position_std = 0.05)),)); goal = (6.0, 0.0), horizon = 10.0,
		objective = WeightedTime(0.01), workspace = AxisAlignedBox(SVector(-1.0, -2.5), SVector(7.5, 2.5)))
	@testset "every way of a small graph, by trying all paths" begin
		most = Dict(sliding => 0, close => 0)
		for (problem, n, reach) in ((sliding, 40, 4.0), (close, 110, 6.0)), seed in 1:5
			planner = SpaceTimeGraph(; n_samples = n, seed, reach, sampler = SpaceTimeSampler(goal_bias = 0.25), prune = false)
			search = problem === sliding ? search_problem(problem, reach) : SpaceTime._bicycle_search(planner, problem)
			states = SpaceTime._sample_states(planner, search)
			parents = SpaceTime._candidate_parents(states, search, 1.5, reach)
			any(j -> SpaceTime._at_goal(search, states[j]), eachindex(states)) || continue
			expected = _all_ways(states, parents, search.bvp.cost, problem.goal)
			all_labels = SpaceTime._ways_sweep(states, parents, search.bvp.cost, nothing, typemax(Int))
			found = Dict((j, l.crossings) => l.cost for j in eachindex(states) for l in all_labels[j] if SpaceTime._at_goal(search, states[j]))
			@test keys(found) == keys(expected)
			@test all(k -> found[k] ≈ expected[k], keys(expected))
			most[problem] = max(most[problem], length(unique(last.(keys(expected)))))
			# with room for few ways the best ones are never better than they can be, and the best of all is found
			few = SpaceTime._ways_sweep(states, parents, search.bvp.cost, nothing, 2)
			single, _ = SpaceTime._lazy_sweep(states, parents, search.bvp.cost)
			for j in 2:length(states)
				@test length(few[j]) <= 2 && issorted(few[j]; by = l -> l.cost)
				@test isempty(few[j]) ? isinf(single[j]) : few[j][1].cost ≈ single[j]
			end
		end
		@test all(>(1), values(most)) # otherwise this tests little
	end

	@testset "plans" begin
		for problem in (sliding, driving), uncertainty in (:settled, :carried)
			problem === sliding && uncertainty == :carried && continue
			settings = (; n_samples = problem === sliding ? 1500 : 3000, seed = 2, reach = problem === sliding ? 2.0 : 3.0, sampler = SpaceTimeSampler(goal_bias = 0.03), uncertainty)
			one, several = plan!(SpaceTimeGraph(; settings...), problem), plan!(SpaceTimeGraph(; settings..., ways = 4), problem)
			@test is_successful(several)
			@test length(one.ways) == 1 && 1 < length(several.ways) <= 4
			@test issorted(several.ways; by = last) && several.ways[1][1] === several.path
			@test several.value <= one.value + 0.1one.entries + 1e-3 # the single way is among them, up to the noise of the bands
			problem === sliding && @test all(((path, _),) -> path.points[end] ≈ problem.goal && all(x -> body_fits(problem, SVector(x[1], x[2], 0.0)), path.points), several.ways)
			problem === driving && @test all(((path, _),) -> end_pose(path.start, path.arcs)[SVector(1, 2)] ≈ problem.goal && body_fits(problem, path), several.ways)
			again = plan!(SpaceTimeGraph(; settings..., ways = 4), problem)
			@test again.value ≈ several.value # the order of the threads does not matter
		end
		plain = PlanningProblem(SVector(0.0, 0.0, 0.0), GoalState(SVector(4.0, 0.0, 0.0), 1e-9), AxisAlignedBox(SVector(-1.0, -2.0, 0.0), SVector(5.0, 2.0, 8.0)),
			CollisionChecker(AxisAlignedBox{3, Float64}[]), SteeringBVP(SingleIntegratorDynamics{2}(), EntryCountCost(sliding.scene), BoundedSpeed(1.5, 3.0)))
		@test is_successful(plan!(SpaceTimeGraph(n_samples = 500, seed = 1, ways = 3), plain)) # also without a SceneProblem
	end
end
