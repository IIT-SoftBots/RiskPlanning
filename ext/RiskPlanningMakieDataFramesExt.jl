module RiskPlanningMakieDataFramesExt

# This is for benchmarks plots

using RiskPlanning
using RiskPlanning.PlanningCore
using DataFrames, Statistics
using Makie, ColorSchemes
using LinearAlgebra: eigen
using StaticArrays: SMatrix

import RiskPlanning.PlottingUtils: plot_benchmark_inflated, plot_benchmark_hybrid,
	plot_paper_comparison_hybrid, plot_paper_comparison_inflated

"""
    plot_benchmark_inflated(df::DataFrame; mc_type=:H2)

Generates a plot reproducing Figure 2a from the paper. It compares the collision
probability of paths found by RRT* with inflated obstacles (varying safety factor χ)
against the path found by RD-RRT*-Prob.
"""
function plot_benchmark_inflated(df::DataFrame; mc_type::Symbol=:H2)
    mc_col = Symbol("MC_Prob_", mc_type)

    # --- 1. Process Data ---
    # Filter for successful runs for a fair comparison
    successful_df = filter(row -> row.Status == :success, df)

    inflated_df = filter(row -> row.PlannerVariant == :Inflated, successful_df)
    rd_rrt_df = filter(row -> row.PlannerVariant == :RDProb, successful_df)

    # Aggregate inflated results
    grouped_inflated = groupby(inflated_df, :ParameterValue) # Group by χ

    # --- FIX: Explicitly name the new columns ---
    agg_inflated = combine(grouped_inflated,
                           mc_col => mean => :mc_mean,
                           mc_col => std => :mc_std)
    sort!(agg_inflated, :ParameterValue)

    # Aggregate RD-RRT* result
    rd_rrt_prob_mean = isempty(rd_rrt_df) ? NaN : mean(rd_rrt_df[!, mc_col])
    rd_rrt_prob_std = isempty(rd_rrt_df) ? NaN : std(rd_rrt_df[!, mc_col])

    # --- 2. Create Plot ---
    fig = Figure(size=(800, 600), fontsize=18)
    ax = Axis(fig[1, 1],
        xlabel="Safety Factor (χ)",
        ylabel="Collision Probability P(C)",
        title="RD-RRT* vs. RRT* with Inflated Obstacles ($(string(mc_type)))",
        xtickformat = "{:.2f}"
    )

    # --- FIX: Use the new column names for plotting ---
    band!(ax, agg_inflated.ParameterValue, agg_inflated.mc_mean .- agg_inflated.mc_std, agg_inflated.mc_mean .+ agg_inflated.mc_std,
        color=(:dodgerblue, 0.2))
    lines!(ax, agg_inflated.ParameterValue, agg_inflated.mc_mean,
        color=:dodgerblue, linewidth=3, label="RRT* with Inflated Obstacles")

    # Plot RD-RRT* result as a horizontal line with an error band
    hspan!(ax, rd_rrt_prob_mean - rd_rrt_prob_std, rd_rrt_prob_mean + rd_rrt_prob_std, color=(:crimson, 0.2))
    hlines!(ax, rd_rrt_prob_mean, color=:crimson, linewidth=3, linestyle=:dash, label="RD-RRT* (Proposed)")

    axislegend(ax, position=:rt)
    ylims!(ax, low=0)

    return fig
end


"""
    plot_benchmark_hybrid(df::DataFrame; mc_type=:H2)

Generates a plot reproducing Figure 2b from the paper. It shows how the collision
probability and path length of solutions from the Hybrid RD-RRT* variant change
as a function of the weighting parameter λ.
"""
function plot_benchmark_hybrid(df::DataFrame; mc_type::Symbol=:H2)
    mc_col = Symbol("MC_Prob_", mc_type)

    # --- 1. Process Data ---
    successful_df = filter(row -> row.Status == :success, df)
    hybrid_df = filter(row -> row.PlannerVariant == :Hybrid, successful_df)

    # Aggregate hybrid results
    grouped_hybrid = groupby(hybrid_df, :ParameterValue) # Group by λ

    # --- FIX: Use explicit renaming for clarity and consistency ---
    agg_hybrid = combine(grouped_hybrid,
        mc_col => mean => :mc_mean,
        :FinalLength => mean => :length_mean
    )
    sort!(agg_hybrid, :ParameterValue)
    # --- 2. Create Plot with Two Y-Axes ---
    fig = Figure(size=(900, 600), fontsize=18)

    # Left Axis for Probability
    ax_prob = Axis(fig[1, 1],
        ylabel="Collision Probability P(C)",
        # yscale=log10, # Log scale can sometimes hide important variations near zero
        xscale=log10, # Lambda is swept logarithmically
        xlabel="Length Weight (λ)"
    )

    # Right Axis for Path Length
    ax_len = Axis(fig[1, 1],
        ylabel="Path Length",
        yaxisposition=:right
    )

    # Hide unnecessary decorations on the second axis
    hidespines!(ax_len)
    hidexdecorations!(ax_len)

    linkxaxes!(ax_prob, ax_len)

    # --- 3. Plot Data (using new column names) ---
    lines!(ax_prob, agg_hybrid.ParameterValue, agg_hybrid.mc_mean,
        color=:coral, linewidth=3, label="Collision Probability")

    lines!(ax_len, agg_hybrid.ParameterValue, agg_hybrid.length_mean,
        color=:teal, linewidth=3, label="Path Length")

    # --- 4. Final Touches ---
    fig[0, :] = Label(fig, "Hybrid Planner Performance vs. λ ($(string(mc_type)))", fontsize=22)
    axislegend(ax_prob, position=:lb)
    axislegend(ax_len, position=:rb)

    return fig
end

"""
    plot_paper_comparison_inflated(df::DataFrame, base_problem::PlanningProblem, all_solutions::Dict)

Generates a plot reproducing the benchmark against RRT* with inflated obstacles.
It overlays the paths and inflated radii for different safety factors (χ) on top of
the base scenario and the RD-RRT* solution.

# Arguments
- `df::DataFrame`: The results DataFrame from the benchmark.
- `base_problem::PlanningProblem`: The original RD-RRT* problem definition.
- `all_solutions::Dict`: A dictionary mapping (Variant, Param, RunID) to the full PlannerSolution object.
                         This is needed to retrieve the full path data.
"""
function plot_paper_comparison_inflated(df::DataFrame, base_problem::PlanningProblem, all_solutions::Dict)
    # --- Setup ---
    fig = Figure(size=(1200, 900), fontsize=16, font="Computer Modern")
    ax = Axis(fig[1, 2], aspect=DataAspect(), title="RD-RRT* vs. RRT* with Inflated Obstacles", xlabel="x", ylabel="y")

    # Plot the base scenario (deterministic obstacles, start, goal)
    plot_base_scenario!(ax, base_problem)

    # --- Plot RD-RRT* solution ---
    rd_sol_key = first(filter(k -> k[1] == "RD-RRT*-Prob", keys(all_solutions)))
    rd_solution = all_solutions[rd_sol_key]
    lines!(ax, rd_solution.path, color=:crimson, linewidth=4)

    # --- Plot Inflated RRT* solutions ---
    inflated_df = filter(row -> row.PlannerVariant == "RRT*-Inflated" && row.Status == :success, df)
    χ_values = sort(unique(inflated_df.ParameterValue))
    cmap = cgrad(:viridis, length(χ_values), categorical=true)

    for (i, χ) in enumerate(χ_values)
        # Find a representative successful run for this χ
        sol_key = first(filter(k -> k[1] == "RRT*-Inflated" && k[2] == χ, keys(all_solutions)))
        geom_solution = all_solutions[sol_key]

        # Plot the path
        lines!(ax, geom_solution.path, color=cmap[i], linewidth=3, linestyle=:dash)

        # Plot the inflated obstacle boundaries
        for obs in base_problem.bvp.cost.obstacles
            poly!(ax, Ball(obs.mean, obs.radius * χ), color=(cmap[i], 0.15), strokecolor=cmap[i], strokewidth=2)
        end
    end

    # --- Colorbar ---
    Colorbar(fig[1, 3], limits=(minimum(χ_values), maximum(χ_values)), colormap=:viridis, label="Safety Factor (χ)", width=25)

    return fig
end


"""
    plot_paper_comparison_hybrid(df::DataFrame, base_problem::PlanningProblem, all_solutions::Dict)

Generates a plot reproducing the benchmark of the Hybrid planner variant.
It overlays the paths for different length-weighting factors (λ).
"""
function plot_paper_comparison_hybrid(df::DataFrame, base_problem::PlanningProblem, all_solutions::Dict)
    # --- Setup ---
    fig = Figure(size=(1200, 900), fontsize=16, font="Computer Modern")
    ax = Axis(fig[1, 2], aspect=DataAspect(), title="Hybrid Planner Performance vs. λ", xlabel="x", ylabel="y")

    # Plot base scenario, including UNCERTAIN obstacles this time
    plot_base_scenario!(ax, base_problem; plot_uncertain=true)

    # --- Plot Hybrid solutions ---
    hybrid_df = filter(row -> row.PlannerVariant == "RD-RRT*-Hybrid" && row.Status == :success, df)
    λ_values = sort(unique(hybrid_df.ParameterValue))
    cmap = cgrad(:magma, length(λ_values))

    for (i, λ) in enumerate(λ_values)
        sol_key = first(filter(k -> k[1] == "RD-RRT*-Hybrid" && k[2] == λ, keys(all_solutions)))
        hybrid_solution = all_solutions[sol_key]
        lines!(ax, hybrid_solution.path, color=cmap[i], linewidth=3)
    end

    # --- Colorbar ---
    Colorbar(fig[1, 3], limits=(minimum(λ_values), maximum(λ_values)), colormap=:magma, label="Length Weight (λ)", scale=log10, width=25)

    return fig
end


"""
Internal helper to plot the static parts of a scenario.
"""
function plot_base_scenario!(ax, problem; plot_uncertain=false)
    # Plot workspace and deterministic obstacles
    lines!(ax, problem.workspace, color=:black, linewidth=3)
    for obs in problem.checker.boxes
        poly!(ax, obs, color=:black)
    end
     for obs in problem.checker.balls
        poly!(ax, obs, color=:black)
    end

    # Plot start and goal
    scatter!(ax, problem.start, marker=:diamond, color=:dodgerblue, markersize=20, strokecolor=:white, strokewidth=2)
    poly!(ax, problem.goal.region, color=(:green, 0.3))
    scatter!(ax, problem.goal.region.c, marker=:star5, color=:green, markersize=25, strokecolor=:white, strokewidth=2)

    if plot_uncertain
        for obs in problem.bvp.cost.obstacles
            # Plot only the ellipse and mean, not the nominal ball, to avoid clutter
            vals, vecs = eigen(get_shape_matrix(obs))
            vals = max.(vals, 0.0)
            theta = atan(vecs[2, 1], vecs[1, 1])
            radii = 2 .* sqrt.(vals)
            el_points = [Point2f(radii[1]*cos(t), radii[2]*sin(t)) for t in range(0, 2pi, length=100)]
            rot = SMatrix{2,2}(cos(theta), -sin(theta), sin(theta), cos(theta))
            rotated_points = [rot * p for p in el_points]
            poly!(ax, [p + obs.mean for p in rotated_points], color=(:lightsalmon, 0.3))
            scatter!(ax, obs.mean, color=:darkorange, marker=:circle, markersize=8)
        end
    end
end



end
