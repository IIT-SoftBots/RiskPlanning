using DrWatson
@quickactivate "RiskPlanning"

using DataFrames, DataFramesMeta
using JLD2
using CairoMakie
using Statistics
using Printf

if !isdefined(@__MODULE__, :BenchmarkRegression)
	include(joinpath(@__DIR__, "common", "regression.jl"))
end
using .BenchmarkRegression: fit_line_with_confband

function analyze_3d_results()
    set_theme!(theme_latexfonts(), fontsize=35)

    results_path = datadir("benchmarks", "benchmark6_3d.jld2")
    if !isfile(results_path)
        @error "Results file not found. Run scripts/benchmarks/benchmark6_3D.jl first."
        return
    end

    @info "Loading: $results_path"
    data = wload(results_path)
    if !(haskey(data, "timing_results") && haskey(data, "approx_results"))
        @error "Results file uses an older schema. Re-run scripts/benchmarks/benchmark6_3D.jl to regenerate benchmark6_3d.jld2."
        return
    end

    df_timing = data["timing_results"]
    df_approx = data["approx_results"]

    # --- Plot 1: Mean planning time vs # uncertain obstacles (successful only) ---
    df_timing_success = @rsubset(df_timing, :Success)

    df_timing_agg = @chain df_timing_success begin
        @groupby(:NumUncertainObstacles)
        @combine(
            :MeanTime = mean(:PlanningTime),
            :StdTime = std(:PlanningTime),
            :NumRuns = length(:PlanningTime)
        )
        @orderby(:NumUncertainObstacles)
    end

    fig_time = Figure(size=(800, 800))
    ax_time = Axis(fig_time[1, 1],
        xlabel="Number of Uncertain Obstacles",
        ylabel="Mean Planning Time (s)"
    )

    errorbars!(
        ax_time,
        df_timing_agg.NumUncertainObstacles,
        df_timing_agg.MeanTime,
        df_timing_agg.StdTime,
        color=:dodgerblue
    )
    scatter!(
        ax_time,
        df_timing_agg.NumUncertainObstacles,
        df_timing_agg.MeanTime,
        color=:dodgerblue,
        markersize=14
    )

    save(plotsdir("analysis_b6_time_vs_uncert_obstacles.pdf"), fig_time)

    # --- Plot 2: Approximation quality on random complex 3D scenarios ---
    df_approx_success = @rsubset(df_approx, :Success)
    x = df_approx_success.RD_Approx_Prob
    y_h2 = df_approx_success.MC_Prob_H2
    y_h3 = df_approx_success.MC_Prob_H3

    fit_h2 = fit_line_with_confband(x, y_h2; level=0.95)
    fit_h3 = fit_line_with_confband(x, y_h3; level=0.95)

    δα_h2 = fit_h2.tcrit * fit_h2.seα
    δβ_h2 = fit_h2.tcrit * fit_h2.seβ
    δα_h3 = fit_h3.tcrit * fit_h3.seα
    δβ_h3 = fit_h3.tcrit * fit_h3.seβ

    fig_approx = Figure(size=(1100, 1100))
    ax_approx = Axis(fig_approx[1, 1],
        xlabel="RD-Approx P(C)",
        ylabel="Simulated P(C)",
        aspect=DataAspect(),
        ylabelsize = 42,
        xlabelsize = 42
    )

    scatter!(ax_approx, x, y_h2, color=(:blue, 0.55), label="RD-RRT* (H2)")
    scatter!(ax_approx, x, y_h3, color=(:green, 0.55), label="RD-RRT* (H3)")

    band!(ax_approx, fit_h2.x_grid, fit_h2.y_lo, fit_h2.y_hi, color=(:blue, 0.15))
    lines!(
        ax_approx,
        fit_h2.x_grid,
        fit_h2.y_pred,
        color=:blue,
        linewidth=3,
        label=@sprintf("H2 fit: y = %.3f ± %.3f + (%.2f ± %.2f)x", fit_h2.α, δα_h2, fit_h2.β, δβ_h2)
    )

    band!(ax_approx, fit_h3.x_grid, fit_h3.y_lo, fit_h3.y_hi, color=(:green, 0.15))
    lines!(
        ax_approx,
        fit_h3.x_grid,
        fit_h3.y_pred,
        color=:green,
        linewidth=3,
        label=@sprintf("H3 fit: y = %.3f ± %.3f + (%.2f ± %.2f)x", fit_h3.α, δα_h3, fit_h3.β, δβ_h3)
    )

    ablines!(ax_approx, 0, 1, color=:red, linestyle=:dash, label="Perfect fit")
    axislegend(ax_approx, position=:lt)

    pad = 0.01
    x_min = max(0.0, minimum(x) - pad)
    x_max = min(1.0, maximum(x) + pad)
    y_min = max(0.0, min(minimum(y_h2), minimum(y_h3)) - pad)
    y_max = min(1.0, max(maximum(y_h2), maximum(y_h3)) + pad)
    xlims!(ax_approx, x_min, x_max)
    ylims!(ax_approx, y_min, y_max)

    save(plotsdir("analysis_b6_approxquality_3d.pdf"), fig_approx)

    @info "Saved plots:"
    @info " - plots/analysis_b6_time_vs_uncert_obstacles.pdf"
    @info " - plots/analysis_b6_approxquality_3d.pdf"
end
##
if abspath(PROGRAM_FILE) == @__FILE__
	analyze_3d_results()
end
