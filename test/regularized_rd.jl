using Random
using RiskPlanning

@testset "Regularized RD-RRT* smoke test" begin
	# A small length penalty keeps rewiring robust in flat Gaussian tails (paper §6.5).
	problem = get_paper_scenario(mode = HybridMode(0.3, 1e-8), dist_type = :gaussian)
	planner = RRTStar(
		n_samples = 5000,
		search_radius_factor = 0.3,
		cost_steer_threshold = 0.1,
		sampler = UniformSampler(goal_bias = 0.05),
	)

	Random.seed!(42)
	solution = plan!(planner, problem, make_ntree_finder)
	@test is_successful(solution)
	if is_successful(solution)
		path = get_path(solution)
		@test first(path) == problem.start
		@test last(path) in problem.goal
		@test all(is_free_motion(problem.checker, path[i - 1], path[i]) for i in 2:length(path))
		@test solution.cost ≈ sum(problem.bvp(path[i - 1], path[i]) for i in 2:length(path))
	end
end
