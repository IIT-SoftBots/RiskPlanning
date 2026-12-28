using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using CairoMakie
using Random

"""
    run_funnel_trap_comparison()

Runs a targeted comparison on the 'Funnel Trap' scenario to generate a key 
qualitative figure for the paper.

It compares the paths found by three planners, highlighting how the proposed 
RD-RRT* can escape a local minimum that traps common baseline methods.
"""
function run_funnel_trap_comparison()
    # --- 1. General Configuration ---
    set_theme!(theme_latexfonts(), fontsize=22)
    @info "--- Running Funnel Trap Scenario Comparison ---"

    # Planner settings
    n_samples = 7000 # Increased samples to give baselines a better chance
    max_step = 0.4
    base_seed = 5678
    
    # Parameters for baseline planners, chosen to be representative.
    # These values are typically found from a broader benchmark (like benchmark1).
    best_inflated_χ = 2.0 
    ccrrt_δ_value = 0.1  # A relatively high δ is needed for CC-RRT* to find any path here.

    # --- 2. Define Planners and Problems to Run ---
    
    # The base problem provides the ground-truth environment for validation and setup.
    # A very small lambda makes the Hybrid planner prioritize safety above all else.
    base_problem = generate_funnel_trap_scenario(mode=HybridMode(max_step, 1e-8))
    validation_cost_func = base_problem.bvp.cost
    
    planners_to_run = [
        (
            name = "RD-RRT* (Proposed)",
            planner = RRTStar(n_samples=n_samples, sampler=DispersedSampler(k=3, goal_bias=0.1)),
            problem = base_problem,
            plot_style = (color=:crimson, linewidth=4.5)
        ),
        (
            name = "Inflated RRT* (Trapped)",
            planner = RRTStar(n_samples=n_samples, sampler=UniformSampler(goal_bias=0.1)),
            problem = let
                inflated_obstacles = [Ball(obs.mean, obs.radius * best_inflated_χ) for obs in validation_cost_func.obstacles]
                geom_checker = CollisionChecker([base_problem.checker.boxes; inflated_obstacles])
                geom_bvp = SteeringBVP(base_problem.bvp.dynamics, EuclideanLength(), base_problem.bvp.constraints)
                PlanningProblem(base_problem.start, base_problem.goal, base_problem.workspace, geom_checker, geom_bvp)
            end,
            plot_style = (color=:dodgerblue, linewidth=3, linestyle=:dash)
        ),
        (
            name = "CC-RRT* (Trapped)",
            planner = CCRRTStar(n_samples=n_samples, sampler=UniformSampler(goal_bias=0.1)),
            problem = let
                cc_checker = ChanceConstraintChecker(base_problem.checker, validation_cost_func.obstacles, ccrrt_δ_value)
                euclidean_bvp = SteeringBVP(base_problem.bvp.dynamics, EuclideanLength(), base_problem.bvp.constraints)
                PlanningProblem(base_problem.start, base_problem.goal, base_problem.workspace, cc_checker, euclidean_bvp)
            end,
            plot_style = (color=:mediumpurple, linewidth=3, linestyle=:dot)
        )
    ]

    # --- 3. Execute Planners ---
    results = Dict()
    for config in planners_to_run
        @info "Running planner: $(config.name)..."
        Random.seed!(base_seed) # Reset seed for fair comparison
        solution = plan!(config.planner, config.problem)
        results[config.name] = solution
        @info "> Status: $(solution.status), Cost/Length: $(round(solution.cost, digits=2))"
    end

    # --- 4. Generate Plot ---
    fig = Figure(size=calculate_figure_size(base_problem, base_res=700))
    ax = Axis(fig[1, 1], aspect=DataAspect(), title="Planner Behavior in the 'Funnel Trap' Scenario")
    
    # Use the dedicated function to plot the scenario background cleanly.
    plot_scenario!(ax, base_problem)

    # Overlay the paths from the results dictionary.
    for config in planners_to_run
        solution = results[config.name]
        if is_successful(solution)
            lines!(ax, solution.path; label=config.name, config.plot_style...)
        else
            @warn "$(config.name) failed to find a solution."
        end
    end

    #axislegend(ax, position=:ct) # Center-top position
    
    # --- 5. Save and Display ---
    save(plotsdir("publication_fig_funnel_trap.pdf"), fig)
    display(fig)
end

# --- Execution ---
if abspath(PROGRAM_FILE) == @__FILE__
	run_funnel_trap_comparison()
end
