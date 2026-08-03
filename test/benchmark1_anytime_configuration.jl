include(joinpath(@__DIR__, "..", "scripts", "benchmarks", "benchmark1_anytime_5000.jl"))

@testset "Benchmark 1 anytime configuration" begin
	@test length(B1_ANYTIME_CONFIGURATIONS) == 9
	@test all(config.goal_bias == 0.01 for config in B1_ANYTIME_CONFIGURATIONS[1:5])
	@test all(config.goal_bias == 0.0 for config in B1_ANYTIME_CONFIGURATIONS[6:9])

	planner_kwargs = (
		n_samples = 100,
		cost_steer_threshold = 0.2,
		search_radius_factor = 0.5,
		bit_batch_size = 1000,
		ait_batch_size = 500,
		max_time = 1.0,
		reverse_search_expansions = 32,
		convergence_log_frequency = -1,
	)
	rrt = make_anytime_planner(:RDProb; planner_kwargs..., goal_bias = 0.01)
	bit = make_anytime_planner(:BIT_RDProb; planner_kwargs..., goal_bias = 0.0)
	ait = make_anytime_planner(:AIT_Inflated; planner_kwargs..., goal_bias = 0.0)
	ait_rd = make_anytime_planner(:AIT_RDProb; planner_kwargs..., goal_bias = 0.0)
	@test rrt.sampler.goal_bias == 0.01
	@test bit.sampler.goal_bias == 0.0
	@test ait.sampler.goal_bias == 0.0
	@test ait_rd.sampler.goal_bias == 0.0
	@test bit.include_goal_sample && ait.include_goal_sample && ait_rd.include_goal_sample
	@test bit.batch_size == 1000 && ait.batch_size == 500 && ait_rd.batch_size == 500
	@test benchmark1_finder_factory(:BIT_RDProb) === make_bucket_ntree_finder
	@test benchmark1_finder_factory(:AIT_Inflated) === make_bucket_ntree_finder
	@test benchmark1_finder_factory(:AIT_RDProb) === make_bucket_ntree_finder
	@test benchmark1_finder_factory(:RDProb) === make_ntree_finder

	base_rd_problem, problems = benchmark1_anytime_problems(
		max_step = 0.3,
		chi = 1.05,
		delta = 0.2,
		risk_case = 1,
		lambda = 1.0e-4,
		rd_hybrid_lambda = 1.0e-8,
	)
	@test base_rd_problem.bvp.cost isa RDProb
	@test problems[:RDProb].bvp.cost isa RDProb
	@test problems[:BIT_RDProb].bvp.cost isa RDProbHybrid
	@test problems[:BIT_RDProb].bvp.cost.λ == 1.0e-8
	@test problems[:AIT_RDProb].bvp.cost isa RDProbHybrid
	@test problems[:AIT_RDProb].bvp.cost.λ == 1.0e-8
end
