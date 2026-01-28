using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using CairoMakie
using Random
using ColorSchemes # Import for color gradients

function generate_publication_plots_final()
    set_theme!(theme_latexfonts(), fontsize=22)

    # --- Configuration ---
    n_samples = 5000
    max_step = 0.3
    base_seed = 12134
    
    inflated_χ_values = range(1.05, 2.86, length = 4)
    hybrid_λ_values = 10. .^ range(-4, 0, length=9)

    base_problem = get_paper_scenario(cost_type=:RDProb, max_step=max_step)
    validation_cost_func = base_problem.bvp.cost

    # --- FIGURE 1: Baseline Comparisons ---
    @info "--- Generating Final Figure 1: Baseline Comparisons ---"
    
    fig1 = Figure(size=calculate_figure_size(base_problem, base_res=700))
    ax1 = Axis(fig1[1, 1],
        aspect=DataAspect(),
        xgridvisible=false, ygridvisible=false
    )
    
    # Define the colormap and the range for normalization
    χ_cmap = cgrad([:green, :blue], length(inflated_χ_values), categorical = true)
    χ_range = (minimum(inflated_χ_values), maximum(inflated_χ_values))

    # 1. Run and plot the main RD-RRT* solution first.
    # This call will also render the base scenario because show_scenario defaults to true.
    Random.seed!(base_seed)
    planner_rd = RRTStar(n_samples=n_samples, sampler=UniformSampler(goal_bias=0.1))
    sol_rd = plan!(planner_rd, base_problem)
    plot_solution(base_problem, sol_rd, figure=fig1, axis=ax1,
        solution_color=:crimson, show_graph=false)


    @info "Running and plotting CC-RRT* baseline..."
    Random.seed!(base_seed) # Reset seed for a comparable run
    ccrrt_δ_value = 0.2

    # A. Set up the specific problem for CC-RRT*
    cc_checker = ChanceConstraintChecker(base_problem.checker, validation_cost_func.obstacles, ccrrt_δ_value)
    euclidean_bvp = SteeringBVP(base_problem.bvp.dynamics, EuclideanLength(), base_problem.bvp.constraints)
    problem_cc = PlanningProblem(base_problem.start, base_problem.goal, base_problem.workspace, cc_checker, euclidean_bvp)

    # B. Run the planner
    planner_cc = CCRRTStar(n_samples=n_samples, sampler=UniformSampler(goal_bias=0.1))
    sol_cc = plan!(planner_cc, problem_cc)


    # Plot inflated first or its ugly 

    for χ in inflated_χ_values
        norm_χ = (χ - χ_range[1]) / (χ_range[2] - χ_range[1])
        path_color = get(χ_cmap, norm_χ)
        inflated_obstacles = [Ball(obs.mean, obs.radius * χ) for obs in validation_cost_func.obstacles]
        for obs in inflated_obstacles
            poly!(ax1, obs, color=:transparent, strokecolor=path_color, strokewidth=2.5)
        end
    end

    # 2. Loop through inflated RRT* runs
    for χ in inflated_χ_values
        # Normalize χ to the [0, 1] range to query the colormap
        norm_χ = (χ - χ_range[1]) / (χ_range[2] - χ_range[1])
        path_color = get(χ_cmap, norm_χ)
        
        Random.seed!(base_seed)
        
        inflated_obstacles = [Ball(obs.mean, obs.radius * χ) for obs in validation_cost_func.obstacles]
        
        # B. Run the planner
        geom_checker = CollisionChecker([base_problem.checker.boxes; inflated_obstacles])
        geom_bvp = SteeringBVP(base_problem.bvp.dynamics, EuclideanLength(), base_problem.bvp.constraints)
        geom_problem = PlanningProblem(base_problem.start, base_problem.goal, base_problem.workspace, geom_checker, geom_bvp)
        planner_geom = RRTStar(n_samples=n_samples, sampler=UniformSampler(goal_bias=0.1))
        sol_geom = plan!(planner_geom, geom_problem)
        
        # C. Plot the resulting path using plot_solution, but without redrawing the scenario
        if is_successful(sol_geom)
            lines!(ax1, sol_geom.path, color=path_color, linewidth=3.5)
        end
    end

    if is_successful(sol_cc)
        lines!(ax1, sol_cc.path, color=:purple, linewidth=4)
    end

    Colorbar(fig1[1, 2], limits=χ_range, colormap=χ_cmap, label="Inflation Factor χ",
             ticks=inflated_χ_values, tickformat = values -> ["$(round(v, digits=2))" for v in values], width=30, tellheight=false)
    
    save(plotsdir("publication_fig_baselines_final.pdf"), fig1)
    display(fig1)

    # --- FIGURE 2: Hybrid Variant Comparison ---
    @info "--- Generating Final Figure 2: Hybrid Variant Comparison ---"
    
    fig2 = Figure(size=calculate_figure_size(base_problem, base_res=700))
    ax2 = Axis(fig2[1, 1],
        aspect=DataAspect(),
        xgridvisible=false, ygridvisible=false
    )
    
    # Plot the full scenario with uncertain obstacles ONCE
    plot_scenario!(ax2, base_problem)
    
    # Define colormap and normalization range for λ (on a log scale)
    λ_cmap = cgrad(:cool)
    log_λ_range = (log10(minimum(hybrid_λ_values)), log10(maximum(hybrid_λ_values)))

    for λ in hybrid_λ_values
        # Normalize log(λ) to the [0, 1] range
        norm_λ = (log10(λ) - log_λ_range[1]) / (log_λ_range[2] - log_λ_range[1])
        path_color = get(λ_cmap, norm_λ)
        
        Random.seed!(base_seed)
        problem_hybrid = get_paper_scenario(cost_type=:RDProbHybrid, lambda=λ, max_step=max_step)
        planner_hybrid = RRTStar(n_samples=n_samples, sampler=UniformSampler(goal_bias=0.1))
        sol_hybrid = plan!(planner_hybrid, problem_hybrid)
        
        if is_successful(sol_hybrid)
            # Just draw the line; no need for the full plot_solution here
            lines!(ax2, sol_hybrid.path, color=path_color, linewidth=3.5)
        end
    end
    
    Colorbar(fig2[1, 2], limits=(minimum(hybrid_λ_values), maximum(hybrid_λ_values)),
        colormap=λ_cmap, scale=log10, label="Length Weight λ",
        width=30, tellheight=false)

    save(plotsdir("publication_fig_hybrid_final.pdf"), fig2)
    display(fig2)
end

# --- Execution ---
generate_publication_plots_final()