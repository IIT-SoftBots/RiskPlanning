using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using GLMakie
using StaticArrays




base_problem = get_paper_scenario(cost_type=:RDProb) # cost_type doesn't matter here
validation_cost_func = base_problem.bvp.cost


safety_threshold = 0.2 # Prune if P(collision) > safety_threshold%
cc_problem = make_cc_problem(base_problem, safety_threshold)



@info "CC-RRT* problem ready. Safety threshold δ = $safety_threshold"

# --- 3. Define the Planner ---
planner = RRTStar(
    n_samples = 5000,
    search_radius_factor = 0.4,
    sampler = UniformSampler(goal_bias=0.1),
    #sampler = DispersedSampler(k=3, goal_bias=0.1),
    # sampler = FrontierSampler(goal_bias=0.1, p_global=0.2), # Frontier might struggle
    max_time = 20.0,
    propagate_cost = true
)
##
# --- 4. Run the Planner ---
solution = plan!(planner, cc_problem)
mc_probs = run_monte_carlo_validation(solution, validation_cost_func; n_samples=5000)
rd_prob_estimation = evaluate_path_cost(solution.path, validation_cost_func)

# --- 5. Process and Visualize ---
@info "Flag: $(solution.status). Cost (Length): $(solution.cost). Planning time: $(solution.planning_time)s"

fig = plot_solution(cc_problem, solution)

display(fig)

save(plotsdir("ccrrt_star_funnel_10.pdf"), fig)
