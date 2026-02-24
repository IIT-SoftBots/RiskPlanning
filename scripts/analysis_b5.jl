using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames, DataFramesMeta
using JLD2
using CairoMakie
using Statistics
using Distributions
using Printf

# ---------- Regression helper (same as in analysis_b1) ----------
function fit_line_with_confband(x_in, y_in; level=0.95, n_grid=250)
    x = Float64.(x_in)
    y = Float64.(y_in)

    mask = isfinite.(x) .& isfinite.(y)
    x = x[mask]
    y = y[mask]

    n = length(x)
    n < 3 && error("Need at least 3 finite points for regression. Got n=$n")

    x̄ = mean(x)
    ȳ = mean(y)

    Sxx = sum((x .- x̄).^2)
    Sxy = sum((x .- x̄) .* (y .- ȳ))

    β = Sxy / Sxx
    α = ȳ - β * x̄

    ŷ = α .+ β .* x
    SSE = sum((y .- ŷ).^2)
    σ2 = SSE / (n - 2)

    seβ = sqrt(σ2 / Sxx)
    seα = sqrt(σ2 * (1/n + (x̄^2)/Sxx))

    tcrit = quantile(TDist(n - 2), 1 - (1 - level)/2)

    x_grid = collect(range(minimum(x), maximum(x), length=n_grid))
    y_pred = α .+ β .* x_grid
    se_mean = sqrt.(σ2 .* (1/n .+ (x_grid .- x̄).^2 ./ Sxx))
    band = tcrit .* se_mean
    y_lo = y_pred .- band
    y_hi = y_pred .+ band

    SST = sum((y .- ȳ).^2)
    r2 = (SST <= 0) ? NaN : 1 - SSE/SST

    return (α=α, β=β, seα=seα, seβ=seβ, tcrit=tcrit, r2=r2,
            x_grid=x_grid, y_pred=y_pred, y_lo=y_lo, y_hi=y_hi, n=n)
end

function main()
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

main()
