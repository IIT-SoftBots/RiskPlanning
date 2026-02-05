using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using JLD2
using CairoMakie
using DataFramesMeta
using PrettyTables
using Statistics
using RiskPlanning.ReportingUtils # For processing and LaTeX functions

# --- Interpolation Helpers ---

"""
    _interpolate_cost_by_samples(history, sample_points) -> Vector

Interpolates a run's convergence history onto a common grid of sample counts.
"""
function _interpolate_cost_by_samples(history::Vector, sample_points::Vector{Int})
    interpolated_costs = fill(Inf, length(sample_points))
    isempty(history) && return interpolated_costs
    
    current_cost = Inf
    history_idx = 1
    
    for (i, s) in enumerate(sample_points)
        while history_idx <= length(history) && history[history_idx][1] <= s
            current_cost = history[history_idx][3] # Index [3] is the cost
            history_idx += 1
        end
        interpolated_costs[i] = current_cost
    end
    return interpolated_costs
end

"""
    _interpolate_cost_by_time(history, time_points) -> Vector

Interpolates a run's convergence history onto a common grid of time points.
"""
function _interpolate_cost_by_time(history::Vector, time_points::Vector{Float64})
    interpolated_costs = fill(Inf, length(time_points))
    isempty(history) && return interpolated_costs

    current_cost = Inf
    history_idx = 1
    
    for (i, t) in enumerate(time_points)
        while history_idx <= length(history) && history[history_idx][2] <= t # Index [2] is time
            current_cost = history[history_idx][3] # Index [3] is cost
            history_idx += 1
        end
        interpolated_costs[i] = current_cost
    end
    return interpolated_costs
end


# --- Plotting Functions ---

"""
    plot_convergence_curves_by_samples(df_raw, scenario_name, max_samples)

Generates and saves a plot of Best Cost vs. Number of Samples.
"""
function plot_convergence_curves_by_samples(df_raw::DataFrame, scenario_name::String, max_samples::Int)
    @info "--- Plotting convergence by SAMPLES for scenario: $scenario_name ---"
    
    df_scenario = @rsubset(df_raw, :Scenario == scenario_name)
    samplers = sort(unique(df_scenario.Sampler))
    
    fig = Figure(size=(1000, 700))
    ax = Axis(fig[1, 1],
        title="Convergence vs. Samples in Scenario: '$scenario_name'",
        xlabel="Number of Samples", 
        ylabel="Best Solution Cost Found",
        xscale=log10
    )
    xlims!(ax,10^3,16000)
    
    sample_points = collect(round.(Int, 10 .^ range(log10(10), log10(max_samples), length=200)))

    for sampler in samplers
        df_sampler = @rsubset(df_scenario, :Sampler == sampler)
        all_curves = [
            _interpolate_cost_by_samples(row.ConvergenceHistory, sample_points) 
            for row in eachrow(df_sampler) if !isempty(row.ConvergenceHistory)
        ]
        
        if isempty(all_curves); @warn "No data for sampler '$sampler'"; continue; end

        curves_matrix = hcat(all_curves...)
        mean_curve = mean(curves_matrix, dims=2)[:]
        std_curve = std(curves_matrix, dims=2)[:]
        
        band!(ax, sample_points, mean_curve .- std_curve, mean_curve .+ std_curve, alpha=0.2)
        lines!(ax, sample_points, mean_curve, label=sampler, linewidth=3)
    end
    
    axislegend(ax, position=:lb)
    ylims!(ax, low=0)
    
    filename = "analysis_02_convergence-by-samples_$(lowercase(replace(scenario_name, " " => "-"))).pdf"
    save(plotsdir(filename), fig)
    println("Saved sample-based convergence plot to plots/$filename")
end

# TODO maybe dont do normalized
"""
    plot_convergence_curves_by_time(df_raw, scenario_name)

Generates and saves a plot of Best Cost vs. Normalized Planning Time.
"""
function plot_convergence_curves_by_time(df_raw::DataFrame, scenario_name::String)
    @info "--- Plotting convergence by TIME for scenario: $scenario_name ---"
    
    df_scenario = @rsubset(df_raw, :Scenario == scenario_name)
    samplers = sort(unique(df_scenario.Sampler))
    
    fig = Figure(size=(1000, 700))
    ax = Axis(fig[1, 1],
        title="Convergence vs. Time in Scenario: '$scenario_name'",
        xlabel="Normalized Planning Time", 
        ylabel="Best Solution Cost Found"
    )

    for sampler in samplers
        df_sampler = @rsubset(df_scenario, :Sampler == sampler)
        
        # Find the max planning time for THIS specific sampler to use for normalization
        max_time_for_sampler = maximum(df_sampler.PlanningTime)
        println("Normalization time for '$sampler' in '$scenario_name': $(round(max_time_for_sampler, digits=2))s")

        # Define a common grid of absolute time points for this sampler
        time_points = collect(range(0, max_time_for_sampler, length=200))

        all_curves = [
            _interpolate_cost_by_time(row.ConvergenceHistory, time_points) 
            for row in eachrow(df_sampler) if !isempty(row.ConvergenceHistory)
        ]

        if isempty(all_curves); @warn "No data for sampler '$sampler'"; continue; end

        curves_matrix = hcat(all_curves...)
        mean_curve = mean(curves_matrix, dims=2)[:]
        std_curve = std(curves_matrix, dims=2)[:]
        
        # Plot against the NORMALIZED time axis
        normalized_time_points = time_points ./ max_time_for_sampler
        band!(ax, normalized_time_points, mean_curve .- std_curve, mean_curve .+ std_curve, alpha=0.2)
        lines!(ax, normalized_time_points, mean_curve, label="$sampler, max t: $(round(max_time_for_sampler, digits=2))s", linewidth=3)
    end
    
    axislegend(ax, position=:rt)
    ylims!(ax, low=0)
    xlims!(ax, 0, 1) # Ensure x-axis is exactly [0, 1]
    
    filename = "analysis_02_convergence-by-time_$(lowercase(replace(scenario_name, " " => "-"))).pdf"
    save(plotsdir(filename), fig)
    println("Saved time-based convergence plot to plots/$filename")
end


# --- Main Analysis Function ---

function main_analysis()

    # --- Set the publication theme ---
    # This ensures all plots generated use consistent, high-quality LaTeX fonts.
    base_theme = theme_latexfonts()
    publication_theme = Theme(fontsize = 22) # Consistent with your other scripts
    merged_theme = merge(base_theme, publication_theme)
    set_theme!(merged_theme)
    # 1. Load Data
    benchmark_files = filter(x -> startswith(x, "benchmark2_samplers"), readdir(datadir("benchmarks")))
    if isempty(benchmark_files)
        @error "No benchmark results file found. Run `benchmark_02_samplers.jl` first."
        return
    end
    latest_file = sort(benchmark_files, rev=true)[1]
    
    @info "Loading data from: $latest_file"
    data = wload(datadir("benchmarks", latest_file))
    df_raw = data["results_df"]
    max_samples = data["params"][:n_samples_limit]

    # 2. Generate Summary Tables & LaTeX
    @info "Processing raw data into summary table..."
    summary_df = process_sampler_results_to_summary(df_raw)
    
    println("\n" * "="^120)
    println("SAMPLER PERFORMANCE SUMMARY")
    println("="^120)
    pretty_table(summary_df; highlighters=[TextHighlighter((data, i, j) -> (j == 3) && data[i, j] < 1.0, bold=true, foreground=:red)])

    scenarios = unique(summary_df.Scenario)
    for scenario in scenarios
        println("\n--- LaTeX Table for Scenario: '$scenario' ---")
        latex_string = sampler_summary_to_latex(summary_df, scenario)
        println(latex_string)
    end

    # 3. Generate Convergence Plots
    for scenario in scenarios
        plot_convergence_curves_by_samples(df_raw, scenario, max_samples)
        plot_convergence_curves_by_time(df_raw, scenario) # Call the new function
    end
    
    @info "Analysis complete."
end

# --- Execution ---
main_analysis()