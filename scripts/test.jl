using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using GLMakie
using CairoMakie
using TimerOutputs
using StaticArrays
using Profile

# --- 1. Define the Planning Problem ---
#problem = generate_local_minimum_scenario(mode = HybridMode(0.3, 1e-2), dist_type=:cauchy)
#problem = generate_funnel_trap_scenario(mode=HybridMode(0.4, 1e-7))
#problem = generate_complex_scenario(workspace = AxisAlignedBox(SVector(0.0, 0.0, 0.0), SVector(10.0, 10.0, 10.0)), mode = HybridMode(0.4, 0.000001), n_unc=20, n_boxes = 28, n_balls = 15)
problem = get_paper_scenario(mode = RDMode(0.3))#, dist_type = :cauchy)
#problem = get_paper_scenario(mode = HybridMode(0.3,1e-8))#, dist_type = :cauchy)
#problem = get_paper_scenario(mode = EuclideanMode(0.3))#, dist_type = :cauchy)
#problem = decorate_borders(get_paper_scenario(mode = RDMode(0.3)))#, dist_type = :cauchy)
#problem = get_simple_3d_scenario(mode = HybridMode(1.0, 0.00000001))#, dist_type=:cauchy)
#problem, decomposed = get_lshape_decomposition_scenario(mode = HybridMode(0.3, 0.0000000001), ball_radius = 0.02)

saveplot = false

@info "Planning problem ready. Using cost function: $(typeof(problem.bvp.cost))"

# --- 2. Define the Planner ---
#=
planner = RRTStar(
    n_samples = 20000,
    search_radius_factor = 0.5,
    cost_steer_threshold = 0.2,
    sampler = UniformSampler(goal_bias=0.01),
    #sampler = DispersedSampler(k=3, goal_bias=0.01),
    propagate_cost = true,
    #radius_computer = RiskPlanning.linear_decay_fn,
    max_neighbors = -1,
    convergence_log_frequency = -1,
    max_time = 10.0
)
=#
planner = RRTStar(
    n_samples = 10000,
    #batch_size = 250,
    search_radius_factor = 0.5,
    cost_steer_threshold = 0.2,
    sampler = UniformSampler(goal_bias = 0.000),
    max_neighbors = -1,
    max_time = 10.0,
    #include_goal_sample = false,
    convergence_log_frequency = -1,
)

#problem_cc = make_cc_problem(problem, 0.1)
##
# --- 3. Run the Planner ---
solution = plan!(planner, problem, instrument=false);
#, RiskPlanning.make_brute_tree_finder)
##
# --- 4 & 5. Process, Save, and Visualize ---
validation_cost_func = problem.bvp.cost
@info "Flag: $(solution.status). Cost: $(solution.cost). Planning time: $(solution.planning_time)s"
@info "First Time Solution. Cost: $(solution.first_solution_info.cost). Planning time: $(solution.first_solution_info.time_found)s"

##
summarize_solution(solution, problem, planner)
##

#mc_probs = run_monte_carlo_validation(solution, validation_cost_func; n_samples=5000)
##
# Just for decomposition scenario
#mc_L_probs = run_composite_mc_validation(solution, decomposed, n_samples = 10000)

# 
##
@info "Generating plot..."
fig = plot_solution(problem, solution, graph_edge_alpha=1.0, fontsize=45, show_graph=true)

if false
    CairoMakie.activate!()
    save(plotsdir("lshape_example.pdf"), fig)
else
    GLMakie.activate!()
    display(GLMakie.Screen(),fig)
end


## Profiling stuff (only if instrumentation is on)
# Can also use show(solution.time_sections) to get a nice breakdown of where time is spent
# and show(TimerOutputs.complement!(solution.time_sections))

save(plotsdir("3dcomplex.png"), fig)
##
ex=exclusive_map(solution.time_sections)

rollup = rollup_level(ex,2)
# print_rollup gives a nice hierarchical view of where time is spent, with indentation representing call hierarchy

print_rollup(rollup; top=20)

per_kernel, per_parent = kernel_rollup(solution.time_sections)

print_kernel(per_kernel; top=15)

show(solution.time_sections)
