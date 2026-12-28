using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using CairoMakie

function run_chance_constrained_demo(; safety_threshold=0.2, n_samples=5000, mc_samples=5000)
	base_problem = get_paper_scenario(mode=RDMode(0.3))
	problem = make_cc_problem(base_problem, safety_threshold)
	planner = RRTStar(
		n_samples=n_samples,
		search_radius_factor=0.4,
		sampler=UniformSampler(goal_bias=0.1),
		max_time=20.0,
	)
	solution = plan!(planner, problem)
	is_successful(solution) || return (; solution, figure=nothing)

	validation_cost = base_problem.bvp.cost
	probabilities = run_monte_carlo_validation(solution, validation_cost; n_samples=mc_samples)
	rd_estimate = evaluate_path_cost(solution.path, validation_cost)
	@info "Chance-constrained solution" status=solution.status length=solution.cost rd_estimate probabilities
	return (; solution, figure=plot_solution(problem, solution))
end

if abspath(PROGRAM_FILE) == @__FILE__
	result = run_chance_constrained_demo()
	if result.figure !== nothing
		path = plotsdir("chance_constrained_solution.png")
		mkpath(dirname(path))
		save(path, result.figure)
	end
end
