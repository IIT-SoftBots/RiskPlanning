using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames, DataFramesMeta
using JLD2
using CairoMakie
using Statistics
using PrettyTables

"""
    analyze_scalability_results()

Loads and analyzes the data from the scalability benchmark.

It generates a two-panel figure showing:
1. Mean Planning Time vs. Number of Uncertain Obstacles.
2. Success Rate vs. Number of Uncertain Obstacles.

This visualization clearly demonstrates how the algorithm's performance and
reliability degrade (or hold up) as the problem complexity increases.
"""
function analyze_scalability_results()
    # --- 1. Load Data ---
    results_path = datadir("benchmarks", "benchmark4_scalability.jld2")
    if !isfile(results_path)
        @error "Results file not found. Please run `benchmark4_scalability.jl` first."
        return
    end
    data = wload(results_path)
    df_raw = data["results_df"]

    base_theme = theme_latexfonts()

    publication_theme = Theme(fontsize = 30) 
    merged_theme = merge(base_theme, publication_theme)
    set_theme!(merged_theme)

    # --- 2. Aggregate Data ---
    df_agg = @chain df_raw begin
        @groupby(:NumUncertainObstacles)
        @combine(
            SuccessRate = mean(:Success),
            MeanTime = mean(:PlanningTime), # Include all runs in time average
            StdTime = std(:PlanningTime),
            MeanTimeSuccess = mean(:PlanningTime[.&(:Success)]), # Time for successful runs only
            StdTimeSuccess = std(:PlanningTime[.&(:Success)])
        )
        @orderby(:NumUncertainObstacles)
    end

    println("--- Aggregated Scalability Results ---")
    pretty_table(df_agg)

    # --- 3. Generate Plots ---
    fig = Figure(size=(1400, 700))
    ga = fig[1, 1] = GridLayout()
    ax_time = Axis(ga[1, 1],  xlabel="Number of Uncertain Obstacles", ylabel="Mean Planning Time (s)")
    ax_rate = Axis(ga[1, 2],  xlabel="Number of Uncertain Obstacles", ylabel="Success Rate")

    # Plot for Planning Time
    errorbars!(ax_time, df_agg.NumUncertainObstacles, df_agg.MeanTimeSuccess, df_agg.StdTimeSuccess, color=:dodgerblue)
    scatter!(ax_time, df_agg.NumUncertainObstacles, df_agg.MeanTimeSuccess, color=:dodgerblue, markersize=15, label="Successful Runs")
    
    # Plot for Success Rate
    lines!(ax_rate, df_agg.NumUncertainObstacles, df_agg.SuccessRate, color=:crimson, linewidth=3)
    scatter!(ax_rate, df_agg.NumUncertainObstacles, df_agg.SuccessRate, color=:crimson, markersize=15)
    ylims!(ax_rate, 0, 1.05)

    # Save the figure
    savename = "analysis_04_scalability.pdf"
    save(plotsdir(savename), fig)
    @info "Saved scalability plot to plots/$savename"
end

# --- Execution ---
if abspath(PROGRAM_FILE) == @__FILE__
	analyze_scalability_results()
end
