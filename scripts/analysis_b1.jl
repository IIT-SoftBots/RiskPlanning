using DrWatson
@quickactivate "RiskPlanning"

using DataFrames
using JLD2
using CairoMakie
using DataFramesMeta
using Statistics
using Printf


if !isdefined(@__MODULE__, :BenchmarkRegression)
	include(joinpath(@__DIR__, "common", "regression.jl"))
end
using .BenchmarkRegression: fit_line_with_confband

if !isdefined(@__MODULE__, :ScriptDisplay)
	include(joinpath(@__DIR__, "common", "display.jl"))
end
using .ScriptDisplay: display_interactive

function analyze_benchmark1(;
	should_save_plots = get(ENV, "B1_SAVE_PLOTS", "true") == "true",
	data_filename = get(ENV, "B1_DATA_FILENAME", "benchmark1_baseline_redoCCRRT_informed.jld2"),
	timing_filename = get(ENV, "B1_TIMING_FILENAME", "benchmark1_isolated_timings.jld2"),
	output_dir = plotsdir(),
)
	results_path = datadir("benchmarks", data_filename)
	isfile(results_path) || error("Benchmark results not found at $results_path. Run benchmark1_informed_extension.jl first or set B1_DATA_FILENAME.")
	data = wload(results_path)

	if should_save_plots
		CairoMakie.activate!()
		mkpath(output_dir)
	end
	function output_figure(figure, filename)
		if should_save_plots
			save(joinpath(output_dir, filename), figure)
		else
			display_interactive(figure)
		end
	end

    df = data["results"]
    timing_path = datadir("benchmarks", timing_filename)
    if isfile(timing_path)
        runtime_df = wload(timing_path)["results"]
        runtime_source_label = "warmed sequential artifact: $timing_filename"
    else
        @warn "Isolated timing artifact not found; using contention-biased planning times from the collision benchmark" timing_path
        runtime_df = df
        runtime_source_label = "collision benchmark fallback: $data_filename"
    end
    base_theme = theme_latexfonts()

    publication_theme = Theme(fontsize = 50)
    merged_theme = merge(base_theme, publication_theme)
    set_theme!(merged_theme)

    df_success = @rsubset(df, :Status == ^(:success) || :Status == ^(:success_recovered))

    ##
    # --- 1. Paper Figure Reproduction: Collision Probability Distributions ---
    println("--- Analysis 1: Comparing Collision Probability Distributions ---")

    # Find the best inflation factor (χ) for the baseline RRT*
    inflated_agg = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:Inflated))
        @groupby(:ParameterValue)
        @combine(:mean_prob = mean(:MC_Prob_H3))
    end
    best_chi = inflated_agg[argmin(inflated_agg.mean_prob), :ParameterValue]
    println("Optimal inflation factor (χ) found: $(round(best_chi, digits=3))")
    best_inflated_data_h3 = @rsubset(df_success, :PlannerVariant == ^(:Inflated), :ParameterValue == best_chi).MC_Prob_H3

    # Find the best safety threshold (δ) for CC-RRT*
    ccrrt_agg = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:CCRRT))
        @groupby(:ParameterValue)
        @combine(:mean_prob = mean(:MC_Prob_H3))
    end
    best_delta = ccrrt_agg[argmin(ccrrt_agg.mean_prob), :ParameterValue]
    println("Optimal CC-RRT* threshold (δ) found: $(round(best_delta, digits=3))")
    best_ccrrt_data_h3 = @rsubset(df_success, :PlannerVariant == ^(:CCRRT), :ParameterValue == best_delta).MC_Prob_H3

    ##
    # Create the plot. Collision distributions remain conditional on finding a path;
    # failures are reported separately in the summary below.
    collision_specs = [
        (:RDProb, nothing, "Proposed", :crimson),
        (:BIT_RDProb, nothing, "BIT*-RD", :firebrick3),
        (:Inflated, best_chi, "Inflated RRT*\nχ=$(round(best_chi, digits=2))", :dodgerblue),
        (:BIT_Inflated, best_chi, "BIT*-Euclidean", :deepskyblue3),
        (:AIT_Inflated, best_chi, "AIT*-Euclidean", :seagreen3),
        (:CCRRT, best_delta, "CC-RRT*\nδ=$(round(best_delta, digits=3))", :mediumpurple),
    ]

    fig_prob_dist = Figure(size=(2100, 700))
    ax_prob_dist = Axis(fig_prob_dist[1, 1],
        xticks=(1:length(collision_specs), getindex.(collision_specs, 3)),
        ylabel="P(Collision)",
        xticklabelsize=34,
    )

    for (position, (variant, parameter, _, color)) in enumerate(collision_specs)
        rows = parameter === nothing ?
            filter(row -> row.PlannerVariant == variant, df_success) :
            filter(row -> row.PlannerVariant == variant && row.ParameterValue == parameter, df_success)
        values = filter(isfinite, rows.MC_Prob_H3)
        if isempty(values)
            text!(ax_prob_dist, position, 0.05; text="No successful\npaths", align=(:center, :bottom), fontsize=25)
        else
            violin!(ax_prob_dist, fill(position, length(values)), values, color=(color, 0.5))
        end
    end

    output_figure(fig_prob_dist, "analysis1_prob_violin_with_ccrrt.pdf")
    ##
    #
    # --- 2. Approximation Quality ---
    println("--- Analysis 2: Evaluating Approximation Quality ---")

    df_prob_approx = @rsubset(df_success, :PlannerVariant in [^(:RDProb), ^(:Hybrid), ^(:RDRisk), ^(:Inflated), ^(:CCRRT)])

    fig_approx = Figure(size=(1200, 1200))
    ax_approx = Axis(fig_approx[1, 1],
        xlabel="RD-Approx P(C)",
        ylabel="Simulated P(C)",
        aspect=DataAspect()
    )

    # Use ONLY RD-RRT* (Prob) points for the calibration fit
    df_rd = @rsubset(df_prob_approx, :PlannerVariant == ^(:RDProb))

    x_rd = df_rd.RD_Approx_Prob
    y_h2 = df_rd.MC_Prob_H2
    y_h3 = df_rd.MC_Prob_H3

    # Scatter points (keep)
    scatter!(ax_approx, x_rd, y_h3, label="RD-RRT* (H3)", color=(:green, 0.8), marker=:star4)
    scatter!(ax_approx, x_rd, y_h2, label="RD-RRT* (H2)", color=(:blue, 0.8), marker=:star4)

    # Fit + confidence bands
    fit_h2 = fit_line_with_confband(x_rd, y_h2; level=0.95)
    fit_h3 = fit_line_with_confband(x_rd, y_h3; level=0.95)

    δα_h2 = fit_h2.tcrit * fit_h2.seα
    δβ_h2 = fit_h2.tcrit * fit_h2.seβ
    δα_h3 = fit_h3.tcrit * fit_h3.seα
    δβ_h3 = fit_h3.tcrit * fit_h3.seβ

    band!(ax_approx, fit_h2.x_grid, fit_h2.y_lo, fit_h2.y_hi, color=(:blue, 0.15))
    lines!(ax_approx, fit_h2.x_grid, fit_h2.y_pred,
        color=:blue, linewidth=3,
        label=@sprintf("H2 fit: y = %.3f ± %.3f + (%.2f ± %.2f)x",
                       fit_h2.α, δα_h2, fit_h2.β, δβ_h2)
    )

    band!(ax_approx, fit_h3.x_grid, fit_h3.y_lo, fit_h3.y_hi, color=(:green, 0.15))
    lines!(ax_approx, fit_h3.x_grid, fit_h3.y_pred,
        color=:green, linewidth=3,
        label=@sprintf("H3 fit: y = %.3f ± %.3f + (%.2f ± %.2f)x",
                       fit_h3.α, δα_h3, fit_h3.β, δβ_h3)
    )

    # Reference line
    ablines!(ax_approx, 0, 1, color=:red, linestyle=:dash, label="Perfect fit")

    #=
    # Baselines scatter (keep as you had)
    scatter!(ax_approx,
        @rsubset(df_prob_approx, :PlannerVariant in [^(:Inflated), ^(:CCRRT)]).RD_Approx_Prob,
        @rsubset(df_prob_approx, :PlannerVariant in [^(:Inflated), ^(:CCRRT)]).MC_Prob_H3,
        label="Baselines H3", color=(:green, 0.35), marker=:circle
    )

    scatter!(ax_approx,
        @rsubset(df_prob_approx, :PlannerVariant in [^(:Inflated), ^(:CCRRT)]).RD_Approx_Prob,
        @rsubset(df_prob_approx, :PlannerVariant in [^(:Inflated), ^(:CCRRT)]).MC_Prob_H2,
        label="Baselines H2", color=(:blue, 0.35), marker=:circle
    )
    =#
    axislegend(ax_approx, position=:rb)
    output_figure(fig_approx, "analysis1_approxquality.pdf")


    println("Displayed Figure 2: Approximation Quality Scatter Plot.")
    #
    ##
    # --- 3. Runtime Comparison ---
    println("--- Analysis 3: Comparing Runtimes of Planner Variants ---")
    println("Runtime source: $runtime_source_label")
    hybrid_params = sort(unique(@rsubset(df, :PlannerVariant == ^(:Hybrid)).ParameterValue))
    rep_lambda = hybrid_params[cld(length(hybrid_params), 2)]

    runtime_specs = [
        (:Inflated, best_chi, "Inflated\nRRT*", :dodgerblue),
        (:BIT_Inflated, best_chi, "BIT*-\nEuclidean", :deepskyblue3),
        (:AIT_Inflated, best_chi, "AIT*-\nEuclidean", :seagreen3),
        (:CCRRT, best_delta, "CC-RRT*", :mediumpurple),
        (:RDProb, nothing, "Prob", :crimson),
        (:BIT_RDProb, nothing, "BIT*-RD", :firebrick3),
        (:RDRisk, nothing, "Risk", :orange),
        (:Hybrid, rep_lambda, "Hybrid", :green),
    ]

    fig_runtime = Figure(size=(2200, 700))
    ax_runtime = Axis(fig_runtime[1, 1],
        xticks=(1:length(runtime_specs), getindex.(runtime_specs, 3)),
        ylabel="Planning Time (s)",
        xticklabelsize=32,
    )

    all_log_data = Float64[]
    for (position, (variant, parameter, _, color)) in enumerate(runtime_specs)
        # Runtime includes successful and failed timing runs so failure costs remain visible.
        rows = parameter === nothing ?
            filter(row -> row.PlannerVariant == variant, runtime_df) :
            filter(row -> row.PlannerVariant == variant && row.ParameterValue == parameter, runtime_df)
        values = log10.(filter(t -> isfinite(t) && t > 0, rows.PlanningTime))
        append!(all_log_data, values)
        if isempty(values)
            text!(ax_runtime, position, 0.0; text="No runs", align=(:center, :bottom), fontsize=25)
        else
            violin!(ax_runtime, fill(position, length(values)), values, color=(color, 0.5))
        end
    end

    min_log_val = floor(minimum(all_log_data))
    max_log_val = ceil(maximum(all_log_data))

    tick_values = min_log_val:0.5:max_log_val
    tick_labels = [L"10^{%$val}" for val in tick_values]
    ax_runtime.yticks = (tick_values, tick_labels)

    output_figure(fig_runtime, "analysis1_violintime_with_ccrrt.pdf")

    #
    println("Displayed Figure 3: Runtime Comparison Violin Plot.\n")
    ##
    #
    # --- Planner Success and Runtime Summary ---
    println("--- Planner Summary (plotted settings; runtimes include failures) ---")
    summary_rows = NamedTuple[]
    for (variant, parameter, label, _) in runtime_specs
        collision_rows = parameter === nothing ?
            filter(row -> row.PlannerVariant == variant, df) :
            filter(row -> row.PlannerVariant == variant && row.ParameterValue == parameter, df)
        timing_rows = parameter === nothing ?
            filter(row -> row.PlannerVariant == variant, runtime_df) :
            filter(row -> row.PlannerVariant == variant && row.ParameterValue == parameter, runtime_df)
        successful = filter(row -> row.Status in (:success, :success_recovered), collision_rows)
        finite_times = filter(isfinite, timing_rows.PlanningTime)
        finite_h3 = filter(isfinite, successful.MC_Prob_H3)
        push!(summary_rows, (
            Planner=label,
            Parameter=parameter === nothing ? NaN : parameter,
            TotalRuns=nrow(collision_rows),
            Successes=nrow(successful),
            SuccessRate=nrow(collision_rows) == 0 ? NaN : nrow(successful) / nrow(collision_rows),
            TimingRuns=nrow(timing_rows),
            MedianRuntime=isempty(finite_times) ? NaN : median(finite_times),
            MeanH3Success=isempty(finite_h3) ? NaN : mean(finite_h3),
        ))
    end
    planner_summary = DataFrame(summary_rows)
    println(planner_summary)

    #
    # --- 4. Data Preparation for Paper Tables ---
    println("--- Analysis 4: Preparing DataFrames for Paper Tables ---")

    # Table for Inflated RRT*
    table_inflated = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:Inflated))
        @groupby(:ParameterValue)
        @combine(
            :RD_Approx = mean(:RD_Approx_Prob),
            :MC_H2 = mean(:MC_Prob_H2), :MC_H3 = mean(:MC_Prob_H3), :Length = mean(:FinalLength)
        )
        rename!(:ParameterValue => "χ")
    end
    println("RRT* (Inflated) Data:")
    println(table_inflated)

    # NEW: Table for CC-RRT*
    table_ccrrt = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:CCRRT))
        @groupby(:ParameterValue)
        @combine(
            :RD_Approx = mean(:RD_Approx_Prob),
            :MC_H2 = mean(:MC_Prob_H2), :MC_H3 = mean(:MC_Prob_H3), :Length = mean(:FinalLength)
        )
        rename!(:ParameterValue => "δ")
    end
    println("\nCC-RRT* Data:")
    println(table_ccrrt)


    # Table for Hybrid RRT*
    table_hybrid = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:Hybrid))
        @groupby(:ParameterValue)
        @combine(
            :RD_Approx = mean(:RD_Approx_Prob),
            :MC_H2 = mean(:MC_Prob_H2), :MC_H3 = mean(:MC_Prob_H3), :Length = mean(:FinalLength)
        )
        rename!(:ParameterValue => "λ")
    end
    println("\nHybrid Variant Data:")
    println(table_hybrid)


    # For Table 4 (Comparison of Variants)
    println("\n--> Generating data for Table 4 (Variants)")
    # We need RDProb (c), Hybrid (ch), and RDRisk (cr) for two cases
    df_c = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:RDProb))
        @combine(
            :CostType = "c (Prob)",
            :Estimation = mean(:FinalCost),
            :MC_H2 = mean(:MC_Prob_H2),
            :MC_H3 = mean(:MC_Prob_H3)
        )
    end

    df_ch = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:Hybrid) && :ParameterValue == rep_lambda) # Using the same representative lambda
        @combine(
            :CostType = "ch (Hybrid, λ=$(round(rep_lambda, sigdigits=3)))",
            :Estimation = mean(:FinalCost),
            :MC_H2 = mean(:MC_Prob_H2),
            :MC_H3 = mean(:MC_Prob_H3)
        )
    end

    # RDRisk has two severity cases, stored in ParameterValue
    df_cr = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:RDRisk))
        @groupby(:ParameterValue)
        @combine(
            :Estimation = mean(:FinalCost),
            :MC_H2 = mean(:MC_Prob_H2),
            :MC_H3 = mean(:MC_Prob_H3)
        )
        @transform!(:CostType = "cr (Risk, Case " .* string.(Int.(:ParameterValue)) .* ")")
        @select(:CostType, :Estimation, :MC_H2, :MC_H3)
    end

    table4 = vcat(df_c, df_ch, df_cr)
    println("\nVariants Comparison Data (Table 4):")
    println(table4)
end

if abspath(PROGRAM_FILE) == @__FILE__
	analyze_benchmark1()
end
