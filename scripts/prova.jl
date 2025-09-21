using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using GLMakie
using JET
using StaticArrays

# --- 1. Define the Planning Problem ---
problem = generate_local_minimum_scenario(cost_type = :RDProbHybrid, lambda=0.00000001)
#problem = generate_cluttered_passage_scenario()
#problem = generate_funnel_trap_scenario(cost_type=:RDProbHybrid, lambda=0.01)
#problem = generate_complex_scenario()
#problem = get_paper_scenario()
#problem = generate_complex_scenario(cost_type = :RDProbHybrid)

#problem = get_paper_scenario(cost_type=:RDProb, max_step=0.3)

saveplot = false

@info "Planning problem ready. Using cost function: $(typeof(problem.bvp.cost))"

# --- 2. Define the Planner ---
planner = RRTStar(
    n_samples = 5000,
    search_radius_factor = 0.5,
    cost_steer_threshold = 0.5,
    sampler = UniformSampler(goal_bias=0.05),
    #sampler = MahalanobisFrontierSampler(goal_bias=0.05),
    propagate_cost = true,
    #radius_computer = RiskPlanning.shrinking_radius_fn,
    max_neighbors = 50,
    convergence_log_frequency = -1,
    max_time = 10.0
)
##
# --- 3. Run the Planner ---
solution = plan!(planner, problem)#, RiskPlanning.make_brute_tree_finder)
##
# --- 4 & 5. Process, Save, and Visualize ---

    @info "Flag: %(solution.status). Cost: $(solution.cost). Planning time: $(solution.planning_time)s"

    summarize_solution(solution, problem, planner)

    @info "Generating plot..."
    fig = plot_solution(problem, solution)

    if saveplot
        using CairoMakie
        save_planning_result(
            plotsdir(), planner, fig, 
            scenario_name="paper_scenario", filetype=".svg"
        )
    end
    

    display(fig)


