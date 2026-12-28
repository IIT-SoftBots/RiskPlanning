using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames, DataFramesMeta
using JLD2
using CairoMakie
using Statistics
using Printf

if !isdefined(@__MODULE__, :BenchmarkRegression)
	include(joinpath(@__DIR__, "common", "regression.jl"))
end
using .BenchmarkRegression: fit_line_with_confband

function analyze_cauchy_results()
    set_theme!(theme_latexfonts(), fontsize=24)

    results_path = datadir("benchmarks", "benchmark5_cauchy.jld2")
    @info "Loading: $results_path"
    data = wload(results_path)
    df = data["results"]

    df_success = @rsubset(df, :Status == ^(:success) || :Status == ^(:success_recovered))

    # --- 1) Planning time comparison ---
    fig_time = Figure(size=(1100, 650))
    ax_time = Axis(fig_time[1,1],
        xlabel="DistType",
        ylabel="log10(Planning Time)"
    )

    # log transform for visibility
    dfp = deepcopy(df_success)
    dfp.PlanningTimeLog = log10.(max.(dfp.PlanningTime, 1e-12))

    # show RDProb only by default (clean)
    dfp_rd = @rsubset(dfp, :PlannerVariant == ^(:RDProb))

    d_cauchy = @rsubset(dfp_rd, :DistType == ^(:cauchy)).PlanningTimeLog

    violin!(ax_time, fill(1, length(d_cauchy)), d_cauchy)

    save(plotsdir("analysis_b5_time_violin.pdf"), fig_time)

    # --- 2) Collision probability comparison (H3) ---
    fig_prob = Figure(size=(1100, 650))
    ax_prob = Axis(fig_prob[1,1],
        title="Monte Carlo Collision Probability (H3) — RDProb",
        ylabel="P(Collision)"
    )

    p_cauchy = @rsubset(dfp_rd, :DistType == ^(:cauchy)).MC_Prob_H3

    violin!(ax_prob, fill(1, length(p_cauchy)), p_cauchy)

    ylims!(ax_prob, 0, 1.0)
    save(plotsdir("analysis_b5_probH3_violin.pdf"), fig_prob)

    # --- 3) Approximation quality with confidence bands (H2 and H3) ---
    fig_approx = Figure(size=(700, 700))
    ax_c = Axis(fig_approx[1,1],
        title="Approx Quality (Cauchy)",
        xlabel="RD-Approx P(C)",
        ylabel="MC P(C)",
        aspect=DataAspect()
    )

        dsub = @rsubset(dfp_rd, :DistType == ^(:cauchy))

        x = dsub.RD_Approx_Prob
        y2 = dsub.MC_Prob_H2
        y3 = dsub.MC_Prob_H3

        scatter!(ax_c, x, y2, color=(:blue, 0.8), label="H2 points")
        scatter!(ax_c, x, y3, color=(:green, 0.8), label="H3 points")

        f2 = fit_line_with_confband(x, y2; level=0.95)
        f3 = fit_line_with_confband(x, y3; level=0.95)

        band!(ax_c, f2.x_grid, f2.y_lo, f2.y_hi, color=(:blue, 0.15))
        lines!(ax_c, f2.x_grid, f2.y_pred, color=:blue, linewidth=3,
            label=@sprintf("H2 fit: y=%.3f+(%.3f)x", f2.α, f2.β))

        band!(ax_c, f3.x_grid, f3.y_lo, f3.y_hi, color=(:green, 0.15))
        lines!(ax_c, f3.x_grid, f3.y_pred, color=:green, linewidth=3,
            label=@sprintf("H3 fit: y=%.3f+(%.3f)x", f3.α, f3.β))

        ablines!(ax_c, 0, 1, color=:red, linestyle=:dash, label="y=x")
        axislegend(ax_c, position=:lt)
        ylims!(ax_c, 0.35, 0.41)
        xlims!(ax_c, 0.37, 0.43)
    

    save(plotsdir("analysis_b5_approxquality.pdf"), fig_approx)

    @info "Saved plots:"
    @info " - plots/analysis_b5_time_violin.pdf"
    @info " - plots/analysis_b5_probH3_violin.pdf"
    @info " - plots/analysis_b5_approxquality.pdf"
end

if abspath(PROGRAM_FILE) == @__FILE__
	analyze_cauchy_results()
end
