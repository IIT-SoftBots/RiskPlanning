using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames, DataFramesMeta
using JLD2
using CairoMakie
using Statistics
using PrettyTables

"""
    analyze_sensitivity_results()

Loads and analyzes data from the parameter sensitivity benchmark.

For each scenario, it calculates normalization factors based on the maximum observed
mean cost and time. It then generates two sets of figures plotting the NORMALIZED
performance against the key parameters to facilitate a relative comparison of trade-offs.
"""
function analyze_sensitivity_results()
    # --- 1. Load Data ---
    results_path = datadir("benchmarks", "benchmark3_sensitivity.jld2")
    if !isfile(results_path)
        @error "Results file not found. Please run `benchmark_03_sensitivity.jl` first."
        return
    end
    data = wload(results_path)
    df_raw = data["results_df"]

    set_theme!(theme_latexfonts(), fontsize=30)

    # --- 2. Aggregate Data ---
    # We only need one aggregation, grouping by all factors.
    df_agg = @chain df_raw begin
        @groupby(:Scenario, :RadiusComputer, :RadiusFactor, :SteerFactor)
        @combine(
            SuccessRate = mean(:Success),
            MeanCost = mean(:FinalCost[.&(:Success)]),
            StdCost = std(:FinalCost[.&(:Success)]),
            MeanTime = mean(:PlanningTime[.&(:Success)]),
            StdTime = std(:PlanningTime[.&(:Success)])
        )
        @orderby(:Scenario, :RadiusComputer, :RadiusFactor, :SteerFactor)
    end
    println("--- Aggregated Sensitivity Results ---")
    pretty_table(df_agg)

    # --- 3. Generate Plots per Scenario ---
    scenarios = unique(df_agg.Scenario)
    radius_computers = unique(df_agg.RadiusComputer)
    median_steer_factor = sort(unique(df_raw.SteerFactor))[cld(end, 2)]
    median_radius_factor = sort(unique(df_raw.RadiusFactor))[cld(end, 2)]

    for scenario in scenarios
        # --- CALCULATE NORMALIZATION FACTORS FOR THIS SCENARIO ---
        scenario_agg_df = @rsubset(df_agg, :Scenario == scenario)
        # Find the max mean values across all runs in this scenario to use as a benchmark (1.0)
        max_mean_cost = maximum(skipmissing(scenario_agg_df.MeanCost))
        max_mean_time = maximum(skipmissing(scenario_agg_df.MeanTime))
        @info "Normalization factors for '$scenario': MaxMeanCost=$(round(max_mean_cost, digits=2)), MaxMeanTime=$(round(max_mean_time, digits=2))s"

        # --- PLOT 1: Sensitivity to Search Radius Factor (NORMALIZED) ---
        fig_radius = Figure(size=(1400, 700))
        ga_radius = fig_radius[1, 1] = GridLayout()
        ax_cost_r = Axis(ga_radius[1, 1], xlabel="Search Radius Factor", ylabel="Normalized Mean Cost")
        ax_time_r = Axis(ga_radius[1, 2], xlabel="Search Radius Factor", ylabel="Normalized Mean Time")
        #fig_radius[0, :] = Label(fig_radius, "Sensitivity to Search Radius in '$scenario' (Steer Threshold = $median_steer_factor)", fontsize=24, tellwidth=false)

        df_radius_subset = @rsubset(scenario_agg_df, :SteerFactor == median_steer_factor)
        local_max_cost_r = maximum(skipmissing(df_radius_subset.MeanCost))
        local_max_time_r = maximum(skipmissing(df_radius_subset.MeanTime))

        for rc_name in radius_computers
            df_plot = @rsubset(df_radius_subset, :RadiusComputer == rc_name)
            
            # Normalize using local peaks
            norm_mean_cost = df_plot.MeanCost ./ local_max_cost_r
            norm_std_cost = df_plot.StdCost ./ local_max_cost_r
            norm_mean_time = df_plot.MeanTime ./ local_max_time_r
            norm_std_time = df_plot.StdTime ./ local_max_time_r

            band!(ax_cost_r, df_plot.RadiusFactor, norm_mean_cost .- norm_std_cost, norm_mean_cost .+ norm_std_cost, alpha=0.2)
            lines!(ax_cost_r, df_plot.RadiusFactor, norm_mean_cost, label=rc_name, linewidth=3)
            
            band!(ax_time_r, df_plot.RadiusFactor, norm_mean_time .- norm_std_time, norm_mean_time .+ norm_std_time, alpha=0.2)
            lines!(ax_time_r, df_plot.RadiusFactor, norm_mean_time, label=rc_name, linewidth=3)
        end
        ylims!(ax_cost_r, low=0)
        ylims!(ax_time_r, low=0)
        Legend(ga_radius[1, 3], ax_cost_r, "Radius Schedule")
        savename_r = "analysis_03_sensitivity_search-radius_$(lowercase(replace(scenario, " " => "-"))).pdf"
        save(plotsdir(savename_r), fig_radius)
        @info "Saved search radius sensitivity plot to plots/$savename_r"

        # --- PLOT 2: Sensitivity to Steer Threshold (NORMALIZED) ---
        fig_steer = Figure(size=(1400, 700))
        ga_steer = fig_steer[1, 1] = GridLayout()
        ax_cost_s = Axis(ga_steer[1, 1], xlabel="Cost Steer Threshold", ylabel="Normalized Mean Cost")
        ax_time_s = Axis(ga_steer[1, 2], xlabel="Cost Steer Threshold", ylabel="Normalized Mean Time")
        #fig_steer[0, :] = Label(fig_steer, "Sensitivity to Steer Threshold in '$scenario' (Search Radius Factor = $median_radius_factor)", fontsize=24, tellwidth=false)

        for rc_name in radius_computers
            df_plot = @rsubset(scenario_agg_df, :RadiusComputer == rc_name, :RadiusFactor == median_radius_factor)

            # Normalize the data for plotting
            norm_mean_cost = df_plot.MeanCost ./ max_mean_cost
            norm_std_cost = df_plot.StdCost ./ max_mean_cost
            norm_mean_time = df_plot.MeanTime ./ max_mean_time
            norm_std_time = df_plot.StdTime ./ max_mean_time

            band!(ax_cost_s, df_plot.SteerFactor, norm_mean_cost .- norm_std_cost, norm_mean_cost .+ norm_std_cost, alpha=0.2)
            lines!(ax_cost_s, df_plot.SteerFactor, norm_mean_cost, label=rc_name, linewidth=3)
            
            band!(ax_time_s, df_plot.SteerFactor, norm_mean_time .- norm_std_time, norm_mean_time .+ norm_std_time, alpha=0.2)
            lines!(ax_time_s, df_plot.SteerFactor, norm_mean_time, label=rc_name, linewidth=3)
        end
        ylims!(ax_cost_s, low=0)
        ylims!(ax_time_s, low=0)
        Legend(ga_steer[1, 3], ax_cost_s, "Radius Schedule")
        savename_s = "analysis_03_sensitivity_steer-threshold_$(lowercase(replace(scenario, " " => "-"))).pdf"
        save(plotsdir(savename_s), fig_steer)
        @info "Saved steer threshold sensitivity plot to plots/$savename_s"
    end
end

# --- Execution ---
if abspath(PROGRAM_FILE) == @__FILE__
	analyze_sensitivity_results()
end
