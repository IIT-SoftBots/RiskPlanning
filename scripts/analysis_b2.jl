using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using JLD2
using CairoMakie
using DataFramesMeta
using Statistics
using RiskPlanning.ReportingUtils # For processing and LaTeX functions

"""
    _interpolate_cost(history::Vector, time_points::Vector) -> Vector

Interpolates a single run's convergence history onto a common set of time points.

Uses "last value held" (step-wise) interpolation. For each `t` in `time_points`,
it finds the best cost recorded in `history` at or before `t`.
"""
function _interpolate_cost(history::Vector, time_points::Vector{Float64})
    interpolated_costs = similar(time_points, Float64)
    
    # Start with infinite cost until the first solution is found
    current_cost = Inf
    history_idx = 1
    
    for (i, t) in enumerate(time_points)
        # Advance through the history until we find a timestamp >= t
        while history_idx <= length(history) && history[history_idx][1] <= t
            current_cost = history[history_idx][2]
            history_idx += 1
        end
        interpolated_costs[i] = current_cost
    end
    return interpolated_costs
end


"""
    plot_convergence_curves(df_raw::DataFrame, scenario_name::String, max_time::Float64)

Generates and saves a plot of convergence curves for all samplers in a given scenario.

It averages the "best cost vs. time" curves across multiple runs for each sampler,
displaying the mean curve and a shaded region representing the standard deviation.
"""
function plot_convergence_curves(df_raw::DataFrame, scenario_name::String, max_time::Float64)
    @info "Generating convergence plot for scenario: $scenario_name"
    
    df_scenario = @rsubset(df_raw, :Scenario == scenario_name)
    samplers = sort(unique(df_scenario.Sampler))
    
    fig = Figure(size=(1000, 700))
    ax = Axis(fig[1, 1],
        title="Convergence in Scenario: $scenario_name",
        xlabel="Planning Time (s)",
        ylabel="Best Solution Cost Found",
        # yscale=log10 # Optional: use log scale if costs vary widely
    )
    
    # Define a common grid of time points for interpolation
    time_points = range(0, max_time, length=150)

    for sampler in samplers
        df_sampler = @rsubset(df_scenario, :Sampler == sampler)
        
        # --- Interpolate all runs for this sampler ---
        all_curves = Vector{Float64}[]
        for row in eachrow(df_sampler)
            # Skip runs that never found a solution (empty history)
            !isempty(row.ConvergenceHistory) || continue
            push!(all_curves, _interpolate_cost(row.ConvergenceHistory, time_points))
        end
        
        if isempty(all_curves)
            @warn "No successful runs with convergence data for sampler '$sampler' in scenario '$scenario_name'. Skipping plot."
            continue
        end

        # --- Calculate Mean and Std Deviation of curves ---
        curves_matrix = hcat(all_curves...)
        mean_curve = mean(curves_matrix, dims=2)[:]
        std_curve = std(curves_matrix, dims=2)[:]
        
        # Plotting
        band!(ax, time_points, mean_curve .- std_curve, mean_curve .+ std_curve, alpha=0.2)
        lines!(ax, time_points, mean_curve, label=sampler, linewidth=3)
    end
    
    axislegend(ax, position=:rt)
    ylims!(ax, low=0) # Ensure y-axis starts at 0 unless log scale
    
    # --- Save the figure ---
    filename = "analysis_02_convergence_$(lowercase(replace(scenario_name, " " => "-"))).svg"
    save(plotsdir(filename), fig)
    println("Saved convergence plot to plots/$filename")
    
    return fig
end


function main_analysis()
    # --- 1. Load Data ---
    # Find the latest benchmark file matching the prefix
    benchmark_files = filter(x -> startswith(x, "benchmark_02_samplers"), readdir(datadir("benchmarks")))
    if isempty(benchmark_files)
        @error "No benchmark results file found. Please run `benchmark_02_samplers.jl` first."
        return
    end
    latest_file = sort(benchmark_files, rev=true)[1]
    
    @info "Loading data from: $latest_file"
    data = wload(datadir("benchmarks", latest_file))
    df_raw = data["results_df"]
    max_time = data["params"][:max_time]

    # --- 2. Generate and Print Summary Tables & LaTeX ---
    @info "Processing raw data into summary table..."
    summary_df = process_sampler_results_to_summary(df_raw)
    
    println("\n" * "="^120)
    println("SAMPLER PERFORMANCE SUMMARY")
    println("="^120)
    pretty_table(summary_df; highlighters=(Highlighter((data, i, j) -> (j == 3) && data[i, j] < 1.0, bold=true, foreground=:red),))

    scenarios = unique(summary_df.Scenario)
    for scenario in scenarios
        println("\n--- LaTeX Table for Scenario: '$scenario' ---")
        latex_string = sampler_summary_to_latex(summary_df, scenario)
        println(latex_string)
    end

    # --- 3. Generate and Save Convergence Plots ---
    for scenario in scenarios
        plot_convergence_curves(df_raw, scenario, max_time)
    end
    
    @info "Analysis complete."
end

# --- Execution ---
main_analysis()