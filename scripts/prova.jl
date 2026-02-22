using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using GLMakie
using TimerOutputs
using StaticArrays
using Profile

# --- 1. Define the Planning Problem ---
#problem = generate_local_minimum_scenario(cost_type = :RDProbHybrid, lambda=0.0000001)#, dist_type = :cauchy)
#problem = generate_local_minimum_scenario()
#problem = generate_funnel_trap_scenario(cost_type=:RDProbHybrid, lambda=0.0000001)
#problem = generate_complex_scenario(workspace = AxisAlignedBox(SVector(0.0, 0.0, 0.0), SVector(10.0, 10.0, 10.0)), cost_type = :RDProbHybrid, lambda=0.000001, n_unc=35, n_boxes = 35, n_balls = 18)
#problem = get_paper_scenario(cost_type = :RDProb)#, dist_type = :cauchy)
#problem = decorate_borders(get_paper_scenario(cost_type = :RDProb))#, dist_type = :cauchy)    
#problem = get_simple_3d_scenario(cost_type = :RDProbHybrid, lambda=0.00000001)
problem, decomposed = get_lshape_decomposition_scenario(cost_type = :RDProbHybrid, lambda=0.0000000001)

saveplot = false

@info "Planning problem ready. Using cost function: $(typeof(problem.bvp.cost))"

# --- 2. Define the Planner ---
planner = RRTStar(
    n_samples = 10000,
    search_radius_factor = 0.5,
    cost_steer_threshold = 0.2,
    sampler = UniformSampler(goal_bias=0.01),
    #sampler = MahalanobisFrontierSampler(λ_dist=0.05, λ_risk=100.0,goal_bias=0.05),
    #sampler = DispersedSampler(k=3, goal_bias=0.01),
    propagate_cost = true,
    #radius_computer = RiskPlanning.linear_decay_fn,
    #radius_computer = RiskPlanning.linear_decay_fn,
    max_neighbors = -1,
    convergence_log_frequency = -1,
    max_time = 15.0
)
##
# --- 3. Run the Planner ---
solution = plan!(planner, problem, instrument=false);
#, RiskPlanning.make_brute_tree_finder)
##
# --- 4 & 5. Process, Save, and Visualize ---
validation_cost_func = problem.bvp.cost
@info "Flag: $(solution.status). Cost: $(solution.cost). Planning time: $(solution.planning_time)s"

summarize_solution(solution, problem, planner)
##

mc_probs = run_monte_carlo_validation(solution, validation_cost_func; n_samples=5000)
##
# Just for L scenario
mc_L_probs = run_composite_mc_validation(solution, decomposed, n_samples = 10000)

# 
##
@info "Generating plot..."
fig = plot_solution(problem, solution, graph_edge_alpha=1.0)

#save(plotsdir("default_Risk.pdf"), fig)
if saveplot
    using CairoMakie
    save_planning_result(
        plotsdir(), planner, fig, 
        scenario_name="complex1", filetype=".png"
    )
end
#save(plotsdir("complex2.png"), fig)

display(GLMakie.Screen(),fig)


## Profiling stuff (only if instrumentation is on)
# Can also use show(solution.time_sections) to get a nice breakdown of where time is spent
# and show(TimerOutputs.complement!(solution.time_sections))

ex=exclusive_map(solution.time_sections)

rollup = rollup_level(ex,2)
# print_rollup gives a nice hierarchical view of where time is spent, with indentation representing call hierarchy

print_rollup(rollup; top=20)

per_kernel, per_parent = kernel_rollup(solution.time_sections)

print_kernel(per_kernel; top=15)

show(solution.time_sections)