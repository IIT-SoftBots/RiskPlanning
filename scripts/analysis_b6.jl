using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames, DataFramesMeta
using JLD2
using CairoMakie
using Statistics
using Distributions
using Printf
using Infiltrator

# ---------- Regression helper ----------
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
    set_theme!(theme_latexfonts(), fontsize=22)

    results_path = datadir("benchmarks", "benchmark6_3d.jld2")
    @info "Loading: $results_path"
    data = wload(results_path)
    df = data["results"]

    df_success = @rsubset(df, :Status == ^(:success) || :Status == ^(:success_recovered))

    # --- Summary table (success rate, time, probs) ---
    df_summary = @chain df begin
        @groupby(:Scenario, :PlannerVariant, :ParameterValue)
        @combine(
            SuccessRate = mean((:Status .== ^(:success))),
            MeanTime = mean(:PlanningTime[.!(isnan.(:PlanningTime))]),
            MeanH2 = mean(:MC_Prob_H2),
            MeanH3 = mean(:MC_Prob_H3),
            MeanRDApprox = mean(:RD_Approx_Prob)
        )
        @orderby(:Scenario, :PlannerVariant, :ParameterValue)
    end

    @info "3D summary:"
    show(df_summary, allrows=true, allcols=true)

    # --- Plot 1: planning time violin (log10) per variant per scenario ---
    fig_time = Figure(size=(1400, 650))
    scenarios = sort(unique(df_success.Scenario))
    for (j, sc) in enumerate(scenarios)
        ax = Axis(fig_time[1, j],
            title="Planning Time (log10) — $sc",
            xlabel="Variant",
            ylabel="log10(time)"
        )

        sub = @rsubset(df_success, :Scenario == sc)
        sub.PlanningTimeLog = log10.(max.(sub.PlanningTime, 1e-12))

        variants = sort(unique(sub.PlannerVariant))
        for (i, v) in enumerate(variants)
            vals = @rsubset(sub, :PlannerVariant == v).PlanningTimeLog
            violin!(ax, fill(i, length(vals)), vals)
        end
        ax.xticks = (1:length(variants), string.(variants))
    end
    save(plotsdir("analysis_b6_time_violin.pdf"), fig_time)

    @infiltrate

    # --- Plot 2: Approximation quality (only RDProb points for fitting) ---
    fig_approx = Figure(size=(1400, 650))
    for (j, sc) in enumerate(scenarios)
        ax = Axis(fig_approx[1, j],
            title="Approx Quality — $sc",
            xlabel="RD-Approx P(C)",
            ylabel="MC P(C)",
            aspect=DataAspect()
        )

        sub = @rsubset(df_success, :Scenario == sc, :PlannerVariant == ^(:RDProb))
        x = sub.RD_Approx_Prob
        y2 = sub.MC_Prob_H2
        y3 = sub.MC_Prob_H3

        scatter!(ax, x, y2, color=(:blue, 0.4), label="H2 points")
        scatter!(ax, x, y3, color=(:green, 0.4), label="H3 points")

        #f2 = fit_line_with_confband(x, y2; level=0.95)
        #f3 = fit_line_with_confband(x, y3; level=0.95)

        #band!(ax, f2.x_grid, f2.y_lo, f2.y_hi, color=(:blue, 0.15))
        #lines!(ax, f2.x_grid, f2.y_pred, color=:blue, linewidth=3,
         #   label=@sprintf("H2 fit (R²=%.2f)", f2.r2))

        #band!(ax, f3.x_grid, f3.y_lo, f3.y_hi, color=(:green, 0.15))
        #lines!(ax, f3.x_grid, f3.y_pred, color=:green, linewidth=3,
          #  label=@sprintf("H3 fit (R²=%.2f)", f3.r2))

        ablines!(ax, 0, 1, color=:red, linestyle=:dash, label="y=x")

        axislegend(ax, position=:rb)
        xlims!(ax, 0, 1.0)
        ylims!(ax, 0, 1.0)
    end

    save(plotsdir("analysis_b6_approxquality.pdf"), fig_approx)

    @info "Saved plots:"
    @info " - plots/analysis_b6_time_violin.pdf"
    @info " - plots/analysis_b6_approxquality.pdf"
end
##
main()
