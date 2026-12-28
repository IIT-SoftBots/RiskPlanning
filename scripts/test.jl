using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using GLMakie
using Random

seed=422
instrument=false
n_samples=10000

Random.seed!(seed)
problem = get_paper_scenario(mode=HybridMode(0.3, 1e-8))
planner = RRTStar(
	n_samples=n_samples,
	search_radius_factor=0.3,
	cost_steer_threshold=0.1,
	sampler=UniformSampler(goal_bias=0.05),
)

##
@profview solution = plan!(planner, problem; instrument);

##
summarize_solution(solution, problem, planner)

plot_solution(problem, solution)
##
if instrument
	print_rollup(rollup_level(exclusive_map(solution.time_sections), 2); top=20)
	per_kernel, _ = kernel_rollup(solution.time_sections)
	print_kernel(per_kernel; top=15)
end

if abspath(PROGRAM_FILE) == @__FILE__
	run_planner_demo(instrument="--instrument" in ARGS)
end
