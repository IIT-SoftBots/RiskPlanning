using Random
using RiskPlanning

@testset "Planner convergence history" begin
	problem = get_paper_scenario(mode = EuclideanMode(0.3, 1.05))
	planners = (
		RRTStar(
			n_samples = 2000,
			sampler = UniformSampler(goal_bias = 0.1),
			search_radius_factor = 0.4,
			cost_steer_threshold = 0.3,
			convergence_log_frequency = 1,
		),
		BITStar(
			n_samples = 2000,
			batch_size = 100,
			search_radius_factor = 1.1,
			cost_steer_threshold = 0.3,
			convergence_log_frequency = 1,
		),
		AITStar(
			n_samples = 2000,
			batch_size = 100,
			search_radius_factor = 1.1,
			cost_steer_threshold = 0.3,
			reverse_search_expansions = 1,
			convergence_log_frequency = 1,
		),
	)

	for (index, planner) in enumerate(planners)
		Random.seed!(8_100 + index)
		solution = plan!(planner, problem, make_ntree_finder)
		@test is_successful(solution)
		if is_successful(solution)
			@test !isempty(solution.convergence_history)
			@test issorted(first.(solution.convergence_history))
			@test issorted(getindex.(solution.convergence_history, 2))
			@test issorted(getindex.(solution.convergence_history, 3); rev = true)
			@test solution.convergence_history[1][3] ≈ solution.first_solution_info.cost
			@test solution.convergence_history[end][3] ≈ solution.cost
			@test solution.convergence_history[end][1] == planner.n_samples
		end
	end
end
