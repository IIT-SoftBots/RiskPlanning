using LinearAlgebra
using Random
using RiskPlanning
using RiskPlanning.BicycleEdges: BicycleEdge, SettledLaw, settled_moments, drive, carried_price
using RiskPlanning.ErrorModels: drift_matrix
using RiskPlanning.SceneProblems: body_fits, search_problem, travel_time
using StaticArrays

"The search that `plan!` sets up, to draw the same states."
_search(problem, edge, reach) = PlanningProblem(push(problem.start, 0.0), GoalState(SVector(problem.goal..., 0.0, 0.0), 1e-9),
	AxisAlignedBox(SVector(problem.workspace.lo..., -Float64(π), 0.0), SVector(problem.workspace.hi..., Float64(π), problem.horizon)),
	CollisionChecker(AxisAlignedBox{4, Float64}[]), SteeringBVP(bicycle_robot().error.dynamics, edge, BoundedSpeed(problem.scene.robot.speeds[2], reach)))
"Least value of all paths to the goal, by recursion over every edge that goes forward in time."
function _try_all(states, edge, problem, reach)
	prices = Dict((i, j) => edge(states[i], states[j]) for i in eachindex(states) for j in eachindex(states) if 0 < states[j][4] - states[i][4] <= reach)
	function best_from(i, risk)
		x = states[i]
		here = hypot(x[1] - problem.goal[1], x[2] - problem.goal[2]) < 1e-9 ? path_value(problem.objective, risk, x[4]) : Inf
		return minimum((best_from(j, risk + prices[i, j]) for j in (i + 1):length(states) if get(prices, (i, j), Inf) < Inf); init = here)
	end
	return best_from(1, 0.0)
end

const ST = RiskPlanning.SpaceTimePlanner
"""
An edge cost that depends on the path before it. Coming through a state with `y > 0` is cheap, and makes all that follows
expensive: the sweep sees the first and not the second.
"""
struct Moody <: RiskPlanning.Dynamics.CostFunctional
	factor::Vector{Float64}
end
RiskPlanning.Dynamics.edge_lower_bound(::Moody, a, b) = 0.0
ST.start_sweep!(c::Moody, n) = (resize!(c.factor, n); c.factor[1] = 1.0; nothing)
ST.price(c::Moody, states, i, j) = c.factor[i] * norm(states[j] - states[i])
ST.settle!(c::Moody, states, i, j) = (c.factor[j] = states[j][2] > 0 ? 0.01 : states[i][2] > 0 ? 100.0 : 1.0; nothing)
ST.independent_edges(::Moody) = false

@testset "A bicycle in the space-time graph" begin
	robot = bicycle_robot()
	error = robot.error
	problem = SceneProblem(pedestrian_scene(1; robot, pedestrians = 2, uncertain = 2); objective = WeightedTime(0.01))
	spread(m) = sqrt(m.cov[1, 1] + m.cov[2, 2])

	@testset "a speed for each arc" begin
		start, arcs = SVector(0.0, 0.0, 0.2), [ArcSegment(0.3, 2.0), ArcSegment(0.0, 1.0), ArcSegment(-0.4, 1.5)]
		one, cut = ArcPath(start, 1.2, arcs), ArcPath(start, fill(1.2, 4), [ArcSegment(0.3, 0.8); ArcSegment(0.3, 1.2); arcs[2:3]])
		count(p; kw...) = first(pose_entry_count(ContactLines(), problem.scene, p, problem.first_error; kw...))
		@test duration(one) ≈ duration(cut) ≈ 4.5 / 1.2
		@test count(one) ≈ count(cut) rtol = 1e-3
		mixed = ArcPath(start, [1.4, 0.5, 1.0], arcs)
		@test duration(mixed) ≈ 2 / 1.4 + 2 + 1.5
		@test state_at(mixed, duration(mixed))[1] ≈ end_pose(start, arcs)
		grid, nominal = RiskPlanning.MonteCarlo.sample_path(mixed, 0.01)
		@test all(k -> nominal[k][1] ≈ state_at(mixed, grid[k])[1], eachindex(grid))
		@test_throws ArgumentError ArcPath(start, [1.0, 1.0], arcs)
		@test_throws ArgumentError ArcPath(start, 0.0, arcs)
		# the count of a path with three speeds, against simulated bicycles
		middle = state_at(mixed, 2.2)[1]
		beside = SVector(middle[1], middle[2]) + rotation(middle[3]) * SVector(0.3, 0.75)
		near = Scene(robot, (Obstacle(regular_polygon(Val(8), 0.25), beside, ConstantVelocity(position_std = 0.1)),))
		N = first(pose_entry_count(ContactLines(), near, mixed, problem.first_error))
		sim = simulate(near, mixed, problem.first_error; runs = 60_000)
		@test 0.002 < N < 0.3
		@test abs(N - sim.entries) < 4sqrt(N / sim.runs) + 0.12N
	end

	@testset "the settled uncertainty" begin
		for v in (0.5, 1.5), κ in (-0.8, 0.0, 0.4)
			settled = settled_moments(error, v, κ)
			later = propagate_moments(error, settled, v, κ, 2.0)
			@test later.cov ≈ settled.cov rtol = 1e-4
			@test later.mean ≈ settled.mean atol = 1e-5
			@test propagate_moments(error, problem.first_error, v, κ, 15.0).cov ≈ settled.cov rtol = 1e-2
		end
		law = SettledLaw(error, problem.first_error, 0.3, 1.5)
		@test law(1.0, 0.0, 0.0).cov ≈ problem.first_error.cov
		@test law(1.0, 0.0, 20.0).cov ≈ settled_moments(error, 1.0, 0.0).cov rtol = 0.02
		@test issorted([spread(law(1.0, 0.0, t)) for t in 0:0.1:5])
		lost = BicycleError(error.dynamics; speed_std = 0.1, steer_std = 0.06)
		@test_throws ArgumentError settled_moments(lost, 1.0, 0.0)
	end

	@testset "edges" begin
		edge = BicycleEdge(problem; uncertainty = :settled)
		a = SVector(0.0, 0.0, 0.0, 1.0)
		path = drive(edge, a, SVector(2.0, 0.5, 0.3, 3.5))
		@test end_pose(path.start, path.arcs) ≈ SVector(2.0, 0.5, 0.3)
		@test duration(path) ≈ 2.5
		@test drive(edge, a, SVector(2.0, 0.5, 0.3, 2.0)) === nothing # too fast
		@test drive(edge, a, SVector(2.0, 0.5, 0.3, 12.0)) === nothing # too slow
		@test drive(edge, a, SVector(-2.0, 0.0, 0.0, 3.5)) === nothing # behind
		@test edge(a, SVector(0.0, 4.7, 1.57, 5.0)) == Inf # the body would leave the room
		@test edge(a, SVector(2.0, 0.5, 0.3, 3.5)) >= RiskPlanning.Dynamics.edge_lower_bound(edge, a, SVector(2.0, 0.5, 0.3, 3.5))
	end

	@testset "straight pieces" begin
		bike, rng = error.dynamics, Xoshiro(3)
		joined = 0
		for _ in 1:3000
			a, b = SVector(0.0, 0.0, 2π * rand(rng)), SVector(6rand(rng) - 3, 6rand(rng) - 3, 2π * rand(rng))
			arcs = arc_line_arc(bike, a, b)
			arcs === nothing && continue
			joined += 1
			miss = end_pose(a, arcs) - b
			@test hypot(miss[1], miss[2]) < 1e-6 && abs(rem2pi(miss[3], RoundNearest)) < 1e-6
			@test path_length(arcs) <= 1.5hypot(b[1], b[2]) + 1e-9 && all(x -> abs(x.curvature) <= 1 / min_turning_radius(bike) + 1e-9, arcs)
		end
		@test joined > 100
		lane(straight) = drive(bike, SVector(0.0, 0.0, 0.0, 0.0), SVector(5.0, 1.0, 0.0, 5.0), 0.3, 1.5; straight).arcs
		@test any(x -> iszero(x.curvature) && x.length > 0.5, lane(true)) && maximum(x -> abs(x.curvature), lane(true)) <= 1 / 2.5min_turning_radius(bike) + 1e-9
		@test all(x -> !iszero(x.curvature), lane(false))
		ahead = drive(bike, SVector(0.0, 0.0, 0.5, 0.0), SVector(2cos(0.5), 2sin(0.5), 0.5, 2.0), 0.3, 1.5)
		@test path_length(ahead.arcs) ≈ 2 && all(x -> abs(x.curvature) < 1e-6, ahead.arcs)
	end

	@testset "obstacles whose place is certain" begin
		box = Obstacle(box_polygon(1.0, 1.0), SVector(3.0, 0.0))
		cart = Obstacle(box_polygon(1.0, 1.0), LinearMotion(SVector(3.0, 3.0), SVector(0.0, -1.0)))
		for body in (robot, sliding_robot())
			turns = body === robot
			state(x, y, t) = turns ? SVector(x, y, 0.0, t) : SVector(x, y, t)
			cost(o) = (p = SceneProblem(Scene(body, (o,))); turns ? BicycleEdge(p; uncertainty = :settled) : search_problem(p, 3.0).bvp.cost)
			@test cost(box)(state(0.0, 0.0, 0.0), state(4.5, 0.0, 3.5)) == Inf
			@test isfinite(cost(box)(state(0.0, 1.2, 0.0), state(4.5, 1.2, 3.5))) # passes beside it
			@test cost(cart)(state(1.0, 0.0, 2.0), state(4.0, 0.0, 4.5)) == Inf # it is there at that time
			@test isfinite(cost(cart)(state(1.0, 0.0, 8.0), state(4.0, 0.0, 10.5))) # and gone later
		end
		blocked = SceneProblem(Scene(robot, (Obstacle(box_polygon(0.4, 9.4), SVector(5.0, 0.0)),)))
		@test !is_successful(plan!(SpaceTimeGraph(n_samples = 2000, seed = 1, reach = 3.0), blocked)) # a wall across the room
	end

	@testset "the best path of a small graph, by trying all" begin
		for seed in 1:4
			planner = SpaceTimeGraph(; n_samples = 60, seed, reach = 7.0, sampler = SpaceTimeSampler(goal_bias = 0.15), prune = false)
			found = @test_logs (:warn,) match_mode = :any plan!(planner, problem; refine = false)
			edge = BicycleEdge(problem; uncertainty = :settled)
			states = RiskPlanning.SpaceTimePlanner._sample_states(planner, _search(problem, edge, 7.0))
			best = _try_all(states, edge, problem, 7.0)
			if isfinite(best)
				@test is_successful(found)
				@test found.graph.cost ≈ best rtol = 1e-9
			else
				@test !is_successful(found)
			end
			for (lazy, prune) in ((true, true), (false, true), (false, false))
				other = @test_logs (:warn,) match_mode = :any plan!(SpaceTimeGraph(; n_samples = 60, seed, reach = 7.0, sampler = SpaceTimeSampler(goal_bias = 0.15), lazy, prune), problem; refine = false)
				@test isfinite(best) ? other.graph.cost ≈ best : !is_successful(other)
			end
		end
	end

	@testset "a plan" begin
		for uncertainty in (:settled, :carried)
			planner = SpaceTimeGraph(; n_samples = 4000, seed = 1, reach = 3.0, sampler = SpaceTimeSampler(goal_bias = 0.03), uncertainty)
			solution, better = plan!(planner, problem; refine = false), plan!(planner, problem)
			@test better.value <= solution.value + 0.1solution.entries + 2e-4 # counted again with the real uncertainty
			@test body_fits(problem, better.path)
			@test end_pose(better.path.start, better.path.arcs)[SVector(1, 2)] ≈ problem.goal atol = 1e-6
			@test is_successful(solution)
			path = solution.path
			@test path.start == problem.start
			@test end_pose(path.start, path.arcs)[SVector(1, 2)] ≈ problem.goal atol = 1e-6
			@test all(v -> 0.3 - 1e-9 <= v <= problem.scene.robot.speeds[2] + 1e-9, path.speeds)
			@test all(a -> abs(a.curvature) <= 1 / min_turning_radius(error.dynamics) + 1e-9, path.arcs)
			@test body_fits(problem, path)
			@test travel_time(path) ≈ solution.graph.path[end][4]
			# the search and the answer agree: the same path, with the law of the graph and with the real one
			@test solution.graph.cost - 0.01travel_time(path) ≈ solution.entries atol = 0.1solution.entries + 2e-4
		end
		@test_throws ArgumentError plan!(SpaceTimeGraph(lazy = false, uncertainty = :carried, n_samples = 4000, seed = 1), problem)
		@test_throws ArgumentError plan!(SpaceTimeGraph(uncertainty = :none), problem)
	end

	@testset "the settings of the robot" begin
		own = bicycle_robot(; body = (2.0, 0.8), centre = 0.5, wheelbase = 1.0, max_steer = 0.5, speeds = (0.5, 2.0), delay = 0.1, speed_noise = 0.1, steer_noise = 0.05)
		@test extrema(v -> v[1], own.shape.vertices) == (-0.5, 1.5) && extrema(v -> v[2], own.shape.vertices) == (-0.4, 0.4)
		@test own.error.memory == 0.1 && own.error.speed_std == 0.1 && own.error.steer_std == 0.05 && min_turning_radius(own.error.dynamics) ≈ 1 / tan(0.5)
		lost = bicycle_robot(; feedback = nothing)
		@test_throws ArgumentError settled_moments(lost.error, 1.0, 0.0)
		@test_throws ArgumentError bicycle_robot(; speeds = (0.0, 1.5))
		@test_throws ArgumentError bicycle_robot(; delay = 0.0)
		@test_throws ArgumentError SceneProblem(Scene(Robot(box_polygon(1.2, 0.5), robot.error), problem.scene.obstacles))
		slow = SceneProblem(pedestrian_scene(1; robot = bicycle_robot(; speeds = (0.4, 1.0)), pedestrians = 1, uncertain = 2); horizon = 20.0)
		plan = plan!(SpaceTimeGraph(; n_samples = 4000, seed = 1, reach = 4.0), slow)
		@test is_successful(plan) && all(v -> 0.4 - 1e-9 <= v <= 1 + 1e-9, plan.path.speeds)
	end

	@testset "the first plan is kept if the whole graph misses it" begin
		# the first plan sees every fourth state: start, middle and goal. The whole graph also sees the trap above
		states = [SVector(0.0, 0.0, 0.0), SVector(0.0, 0.0, 0.1), SVector(0.0, 0.0, 0.2), SVector(1.0, 0.2, 1.0), SVector(2.0, 0.0, 2.0),
			SVector(2.0, 0.0, 2.1), SVector(2.0, 0.0, 2.2), SVector(2.0, 0.0, 2.3), SVector(4.0, 0.0, 4.0)]
		cost = Moody(Float64[])
		search = PlanningProblem(states[1], GoalState(states[end], 1e-9), AxisAlignedBox(SVector(-1.0, -2.0, 0.0), SVector(5.0, 2.0, 8.0)),
			CollisionChecker(AxisAlignedBox{3, Float64}[]), SteeringBVP(SingleIntegratorDynamics{2}(), cost, BoundedSpeed(1.5, 2.1)))
		with, without = (first(ST._plan_on(SpaceTimeGraph(; prune), search, EdgeCosts(), states, time())) for prune in (true, false))
		good = norm(states[5] - states[1]) + norm(states[9] - states[5])
		@test is_successful(with)
		@test with.cost ≈ good && with.path == states[[1, 5, 9]]
		@test !(without.cost <= good * (1 + 1e-9)) # the sweep alone walks into the trap
	end
end
