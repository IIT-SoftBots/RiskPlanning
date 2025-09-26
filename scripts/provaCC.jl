using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using GLMakie
using StaticArrays


scenario_generator = RiskPlanning.generate_funnel_trap_scenario
# scenario_generator = RiskPlanning.generate_local_minimum_scenario
# scenario_generator = RiskPlanning.get_paper_scenario
# scenario_generator = () -> RiskPlanning.generate_complex_scenario(n_unc=10)

base_problem = scenario_generator(cost_type=:RDProb) # cost_type doesn't matter here
validation_cost_func = base_problem.bvp.cost
# Step B: Define the safety threshold for the chance constraint
safety_threshold = 0.1 # Prune if P(collision) > 5%

# Step C: Create the specialized ChanceConstraintChecker
# This checker will handle both deterministic and probabilistic collision checks.
cc_checker = ChanceConstraintChecker(
    base_problem.checker, # The deterministic obstacles
    base_problem.bvp.cost.obstacles, # The uncertain obstacles
    safety_threshold      # The hard constraint δ
)

# Step D: Create a BVP that uses EuclideanLength for cost, as required by CC-RRT*
euclidean_bvp = SteeringBVP(
    base_problem.bvp.dynamics,
    EuclideanLength(),
    base_problem.bvp.constraints
)

# Step E: Assemble the final PlanningProblem for CCRRT*
problem = PlanningProblem(
    base_problem.start, base_problem.goal, base_problem.workspace,
    cc_checker, euclidean_bvp
)

@info "CC-RRT* problem ready. Safety threshold δ = $safety_threshold"

# --- 3. Define the Planner ---
planner = CCRRTStar(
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
solution = plan!(planner, problem)
mc_probs = run_monte_carlo_validation(solution, validation_cost_func; n_samples=5000)
rd_prob_estimation = evaluate_path_cost(solution.path, validation_cost_func)

# --- 5. Process and Visualize ---
@info "Flag: $(solution.status). Cost (Length): $(solution.cost). Planning time: $(solution.planning_time)s"

fig = plot_solution(problem, solution)

display(fig)

save(plotsdir("ccrrt_star_funnel_10.pdf"), fig)
