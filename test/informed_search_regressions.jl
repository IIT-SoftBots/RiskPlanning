using StaticArrays
using LinearAlgebra
using RiskPlanning

const ISU = RiskPlanning.InformedSearchUtils
const AITP = RiskPlanning.AITPlanner

@testset "Informed-search objective capabilities" begin
	euclidean_problem = get_paper_scenario(mode = EuclideanMode(0.3, 1.05))
	rd_problem = get_paper_scenario(mode = RDMode(0.3))
	hybrid_problem = get_paper_scenario(mode = HybridMode(0.3, 1.0e-8))
	x_from = hybrid_problem.start
	x_to = hybrid_problem.goal.region.c

	@test ISU.edge_cost_lower_bound(rd_problem, x_from, x_to, true) == 0.0
	@test ISU.cost_to_come_lower_bound(rd_problem, x_to, true) == 0.0
	@test ISU.cost_to_go_lower_bound(rd_problem, x_from, true) == 0.0

	hybrid_edge = ISU.edge_cost_lower_bound(hybrid_problem, x_from, x_to, true)
	@test hybrid_edge ≈ hybrid_problem.bvp(x_from, x_to)
	@test ISU.cost_to_come_lower_bound(hybrid_problem, x_to, true) ≈ 1.0e-8 * norm(x_to - x_from)
	@test ISU.cost_to_go_lower_bound(hybrid_problem, x_to, true) == 0.0
	@test !ISU.supports_informed_sampling(hybrid_problem, true)
	@test ISU.supports_informed_sampling(euclidean_problem, true)

	obstacles = rd_problem.bvp.cost.obstacles
	@test_throws ArgumentError RDProbHybrid(obstacles, -1.0e-8)
end

@testset "One explicit goal sample per batch" begin
	problem = get_paper_scenario(mode = EuclideanMode(0.3, 1.05))
	state, _ = ISU.make_batch_state(problem, 9, make_ntree_finder)
	sampler = UniformSampler(goal_bias = 0.0)

	first_batch = ISU.sample_batch!(state, sampler, problem, 4; include_goal_sample = true)
	second_batch = ISU.sample_batch!(state, sampler, problem, 4; include_goal_sample = true)

	@test length(first_batch) == 4
	@test length(second_batch) == 4
	@test state.samples[first(first_batch)] in problem.goal
	@test state.samples[first(second_batch)] in problem.goal
	@test length(state.samples) == 8
end

@testset "AIT reverse structure is cycle-safe" begin
	problem = get_paper_scenario(mode = EuclideanMode(0.3, 1.05))
	state, _ = ISU.make_batch_state(problem, 4, make_ntree_finder)
	x_mid = (problem.start + problem.goal.region.c) / 2
	node_2 = ISU.add_batch_node!(state, x_mid, 1, 1.0)
	node_3 = ISU.add_batch_node!(state, problem.goal.region.c, node_2, 2.0)
	rs = AITP.AITReverseState(Float64, 4)
	buffers = AITP.AITReverseBuffers()
	key_1 = (true, 1)
	key_2 = (true, node_2)
	key_3 = (true, node_3)

	AITP.set_reverse_parent!(rs, key_2, key_1)
	AITP.set_reverse_parent!(rs, key_3, key_2)
	@test AITP.reverse_would_create_cycle(rs, state, key_2, key_3, buffers)
	@test !AITP.set_reverse_parent_checked!(rs, state, key_2, key_3, buffers)
	@test AITP.reverse_parent(rs, key_2) == key_1

	# Inject a pre-existing cycle to verify defensive invalidation terminates.
	AITP.set_reverse_parent!(rs, key_2, key_3)
	AITP.invalidate_reverse_branch!(rs, key_2, state, problem, true, buffers)
	@test sort(buffers.branch_vertices) == sort([key_2, key_3])
	@test AITP.reverse_parent(rs, key_2) === nothing
	@test AITP.reverse_parent(rs, key_3) === nothing
	@test count(buffers.tree_visited) == 2
end

@testset "Informed planner configuration and edge statuses" begin
	@test BITStar(max_neighbors = -1).max_neighbors == -1
	@test AITStar(max_neighbors = -1).max_neighbors == -1
	@test_throws ArgumentError BITStar(max_neighbors = 0)
	@test_throws ArgumentError AITStar(batch_size = 0)

	edge = ISU.BatchEdge(1, 1, false)
	cache = Dict{ISU.BatchEdge,ISU.CachedEdge{Float64}}()
	ISU.cache_invalid_edge!(cache, edge, ISU.EDGE_COST_REJECTED)
	@test cache[edge].status == ISU.EDGE_COST_REJECTED
	@test ISU.edge_is_invalid(cache, edge)
	ISU.cache_invalid_edge!(cache, edge, ISU.EDGE_COLLISION_INVALID)
	@test cache[edge].status == ISU.EDGE_COLLISION_INVALID
end
