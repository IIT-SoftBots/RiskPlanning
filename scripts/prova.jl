using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using GLMakie
using TimerOutputs
using StaticArrays
using Profile

# --- 1. Define the Planning Problem ---
#problem = generate_local_minimum_scenario(cost_type = :RDProbHybrid, lambda=0.000000001)
#problem = generate_local_minimum_scenario()
#problem = generate_cluttered_passage_scenario()
#problem = generate_funnel_trap_scenario(cost_type=:RDProbHybrid, lambda=0.0000001)
#problem = generate_complex_scenario(workspace = AxisAlignedBox(SVector(0.0, 0.0, 0.0), SVector(10.0, 10.0, 10.0)), cost_type = :RDProbHybrid, lambda=0.00001, n_unc=35, n_boxes = 35, n_balls = 18)

problem = get_paper_scenario(cost_type = :RDProb)#, dist_type = :cauchy)
     
#problem = get_simple_3d_scenario(cost_type = :RDProbHybrid, lambda=0.0001)

saveplot = false

@info "Planning problem ready. Using cost function: $(typeof(problem.bvp.cost))"

# --- 2. Define the Planner ---
planner = RRTStar(
    n_samples = 10000,
    search_radius_factor = 0.5,
    cost_steer_threshold = 0.1,
    sampler = UniformSampler(goal_bias=0.05),
    #sampler = MahalanobisFrontierSampler(λ_dist=0.05, λ_risk=100.0,goal_bias=0.05),
    #sampler = DispersedSampler(k=3, goal_bias=0.01),
    propagate_cost = true,
    #radius_computer = RiskPlanning.linear_decay_fn,
    max_neighbors = -1,
    convergence_log_frequency = -1,
    max_time = 15.0
)
##
# --- 3. Run the Planner ---
solution = plan!(planner, problem, instrument=true);
#, RiskPlanning.make_brute_tree_finder)
##
# --- 4 & 5. Process, Save, and Visualize ---
    validation_cost_func = problem.bvp.cost
    @info "Flag: $(solution.status). Cost: $(solution.cost). Planning time: $(solution.planning_time)s"

    summarize_solution(solution, problem, planner)
##

    mc_probs = run_monte_carlo_validation(solution, validation_cost_func; n_samples=5000)
##
    @info "Generating plot..."
    fig = plot_solution(problem, solution)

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


## Profiling 

ex=exclusive_map(solution.time_sections)

rollup = rollup_level(ex,2)
# print_rollup(rollup)

per_kernel, per_parent = kernel_rollup(solution.time_sections)