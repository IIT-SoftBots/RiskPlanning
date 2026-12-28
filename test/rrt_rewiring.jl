using RiskPlanning
using StaticArrays

struct ForwardOnlyChecker end
RiskPlanning.CollisionChecking.is_free_motion(::ForwardOnlyChecker, from, to) = from[1] < to[1]

@testset "RRT* rewires with directed checks and costs" begin
	states = [SVector(Float64(i), 0.0) for i in 1:6]
	workspace = AxisAlignedBox(SVector(0.0, -1.0), SVector(7.0, 1.0))
	finder = make_brute_tree_finder(states, workspace)
	tree = PlanningTree(length(states))
	for parent in (1, 1, 1, 1, 3)
		tree_add_node!(tree, parent)
	end

	state = RiskPlanning.RRTPlanner.RRTStarState(tree, states, [0.0, 10.0, 11.0, 12.0, 1.0, 14.0], finder, 6)
	new_idx = 5
	# Node 2 rejects the reverse direction, node 4 has an expensive reverse edge,
	# and node 3 has an eligible reverse edge and a descendant.
	cache = EdgeCostCache{Float64}(6)
	for idx in (2, 3, 4)
		setcost!(cache, idx, 1.0)
	end
	rewire! = RiskPlanning.RRTPlanner.rewire_neighbors!
	planner = RRTStar()
	qbuf = Int[]
	edge_cost(from, to) = to == states[4] ? 20.0 : 2.0

	edges(checker) = RiskPlanning.RRTPlanner.EdgeEvaluator(edge_cost, checker, cache)
	budget = RiskPlanning.SearchRuns.SearchBudget(30.0)
	@test rewire!(state, planner, new_idx, [2], 1, edges(ForwardOnlyChecker()), budget, qbuf) == :ok
	@test tree_get_parent(tree, 2) == 1

	checker = CollisionChecker(Ball{2,Float64}[])
	@test rewire!(state, planner, new_idx, [4, 3], 1, edges(checker), budget, qbuf) == :ok
	@test tree_get_parent(tree, 4) == 1
	@test tree_get_parent(tree, 3) == new_idx
	@test state.costs[[3, 6]] == [3.0, 6.0]
	@test qbuf == [3, 6]
end
