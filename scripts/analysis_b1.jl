using DrWatson
@quickactivate "RiskPlanning"

#using RiskPlanning

using DataFrames
using JLD2
using GLMakie
#using CairoMakie 
using DataFramesMeta
using Statistics
using Distributions
using Printf

# --- 0. Load Data ---
# Assumes the benchmark has been run and the results file exists.
try
    global data = wload(datadir("benchmarks", "benchmark1_baseline_redoCCRRT.jld2"))#"benchmark1_baseline_extended.jld2"))
catch e
    @error "Results file not found. Please run the `benchmark1_baseline_extended.jl` benchmark first."
    rethrow(e)
end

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

    # confidence band for mean prediction
    tcrit = quantile(TDist(n - 2), 1 - (1 - level)/2)

    x_grid = collect(range(minimum(x), maximum(x), length=n_grid))
    y_pred = α .+ β .* x_grid
    se_mean = sqrt.(σ2 .* (1/n .+ (x_grid .- x̄).^2 ./ Sxx))
    band = tcrit .* se_mean
    y_lo = y_pred .- band
    y_hi = y_pred .+ band

    return (α=α, β=β, seα=seα, seβ=seβ, tcrit=tcrit,
            x_grid=x_grid, y_pred=y_pred, y_lo=y_lo, y_hi=y_hi, n=n)
end

df = data["results"]
# 1. Get the base theme with LaTeX fonts.
base_theme = theme_latexfonts()

# 2. Create a new theme that only specifies the desired base font size.
publication_theme = Theme(fontsize = 30) 
# 3. Merge them. The attributes from publication_theme will be added to or override the base_theme.
merged_theme = merge(base_theme, publication_theme)

# 4. Set the merged theme as the active one for the session.
set_theme!(merged_theme)
#
# Filter for successful runs only for fair comparison
df_success = @rsubset(df, :Status == ^(:success) || :Status == ^(:success_recovered))

##
# --- 1. Paper Figure Reproduction: Collision Probability Distributions ---
println("--- Analysis 1: Comparing Collision Probability Distributions ---")

# Isolate the RD-RRT* (RDProb) Monte Carlo results
rd_prob_data_h3 = @rsubset(df_success, :PlannerVariant == ^(:RDProb)).MC_Prob_H3

# Find the best inflation factor (χ) for the baseline RRT*
inflated_agg = @chain df_success begin
    @rsubset(:PlannerVariant == ^(:Inflated))
    @groupby(:ParameterValue)
    @combine(:mean_prob = mean(:MC_Prob_H3))
end
best_chi = inflated_agg[argmin(inflated_agg.mean_prob), :ParameterValue]
println("Optimal inflation factor (χ) found: $(round(best_chi, digits=3))")
best_inflated_data_h3 = @rsubset(df_success, :PlannerVariant == ^(:Inflated), :ParameterValue == best_chi).MC_Prob_H3

# NEW: Find the best safety threshold (δ) for CC-RRT*
ccrrt_agg = @chain df_success begin
    @rsubset(:PlannerVariant == ^(:CCRRT))
    @groupby(:ParameterValue)
    @combine(:mean_prob = mean(:MC_Prob_H3))
end
best_delta = ccrrt_agg[argmin(ccrrt_agg.mean_prob), :ParameterValue]
println("Optimal CC-RRT* threshold (δ) found: $(round(best_delta, digits=3))")
best_ccrrt_data_h3 = @rsubset(df_success, :PlannerVariant == ^(:CCRRT), :ParameterValue == best_delta).MC_Prob_H3

##
# Create the plot
fig_prob_dist = Figure(size=(1000, 600))
ax_prob_dist = Axis(fig_prob_dist[1, 1],
    title="Collision Probability Distribution (H3)",
    xticks=(1:3, ["RD-RRT* (Proposed)", "Optimal Inflated RRT*\n(χ=$(round(best_chi, digits=2)))", "Optimal CC-RRT*\n(δ=$(round(best_delta, digits=3)))"]),
    ylabel="P(Collision)"
)

violin!(ax_prob_dist, fill(1, length(rd_prob_data_h3)), rd_prob_data_h3, color=(:crimson, 0.5))
violin!(ax_prob_dist, fill(2, length(best_inflated_data_h3)), best_inflated_data_h3, color=(:dodgerblue, 0.5))
violin!(ax_prob_dist, fill(3, length(best_ccrrt_data_h3)), best_ccrrt_data_h3, color=(:mediumpurple, 0.5)) # NEW

display(fig_prob_dist)
#save(plotsdir("analysis1_prob_violin_with_ccrrt.pdf"), fig_prob_dist)
println("Displayed Figure 1: Collision Probability Distributions.\n")
##
#
# --- 2. Approximation Quality ---
println("--- Analysis 2: Evaluating Approximation Quality ---")

df_prob_approx = @rsubset(df_success, :PlannerVariant in [^(:RDProb), ^(:Hybrid), ^(:RDRisk), ^(:Inflated), ^(:CCRRT)])

fig_approx = Figure(size=(1500, 1500))
ax_approx = Axis(fig_approx[1, 1],
    title="Approximation Quality vs. Simulation",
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
scatter!(ax_approx, x_rd, y_h3, label="RD-RRT* points (H3)", color=(:green, 0.45), marker=:star4)
scatter!(ax_approx, x_rd, y_h2, label="RD-RRT* points (H2)", color=(:blue, 0.45), marker=:star4)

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
    label=@sprintf("H2 fit: y = %.3f ± %.3f + (%.3f ± %.3f)x",
                   fit_h2.α, δα_h2, fit_h2.β, δβ_h2)
)

band!(ax_approx, fit_h3.x_grid, fit_h3.y_lo, fit_h3.y_hi, color=(:green, 0.15))
lines!(ax_approx, fit_h3.x_grid, fit_h3.y_pred,
    color=:green, linewidth=3,
    label=@sprintf("H3 fit: y = %.3f ± %.3f + (%.3f ± %.3f)x",
                   fit_h3.α, δα_h3, fit_h3.β, δβ_h3)
)

# Reference line
ablines!(ax_approx, 0, 1, color=:red, linestyle=:dash, label="Perfect (y=x)")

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
axislegend(ax_approx, position=:lt)
display(GLMakie.Screen(), fig_approx)
#save(plotsdir("analysis1_approxquality.pdf"), fig_approx)
println("Displayed Figure 2: Approximation Quality Scatter Plot.")
#
##
# --- 3. Runtime Comparison ---
println("--- Analysis 3: Comparing Runtimes of Planner Variants ---")
hybrid_params = sort(unique(@rsubset(df, :PlannerVariant == ^(:Hybrid)).ParameterValue))
rep_lambda = hybrid_params[cld(length(hybrid_params), 2)] 

time_rd_prob = @rsubset(df_success, :PlannerVariant == ^(:RDProb)).PlanningTime
time_rd_risk = @rsubset(df_success, :PlannerVariant == ^(:RDRisk)).PlanningTime
time_hybrid = @rsubset(df_success, :PlannerVariant == ^(:Hybrid), :ParameterValue == rep_lambda).PlanningTime
time_inflated = @rsubset(df_success, :PlannerVariant == ^(:Inflated), :ParameterValue == best_chi).PlanningTime
time_ccrrt = @rsubset(df_success, :PlannerVariant == ^(:CCRRT), :ParameterValue == best_delta).PlanningTime # NEW

fig_runtime = Figure(size=(1200, 700))
ax_runtime = Axis(fig_runtime[1, 1],
    title="Planning Time Distribution",
    # The labels for the x-axis remain the same
    xticks=(1:5, ["Inflated RRT*", "CC-RRT*", "RD-RRT* (Prob)", "RD-RRT* (Risk)", "RD-RRT* (Hybrid)"]),
    # The y-axis label is still conceptually "Planning Time"
    ylabel="Planning Time (s)",
    # IMPORTANT: We DO NOT set yscale = log10 here. The axis is linear.
)

# 1. Pre-transform all the data to log10 scale.
#    We filter out non-positive values to avoid log errors.
log_time_inflated = log10.(filter(t -> t > 0, time_inflated))
log_time_ccrrt = log10.(filter(t -> t > 0, time_ccrrt))
log_time_rd_prob = log10.(filter(t -> t > 0, time_rd_prob))
log_time_rd_risk = log10.(filter(t -> t > 0, time_rd_risk))
log_time_hybrid = log10.(filter(t -> t > 0, time_hybrid))

# 2. Plot the LOG-TRANSFORMED data on the LINEAR axis.
violin!(ax_runtime, fill(1, length(log_time_inflated)), log_time_inflated, color=(:dodgerblue, 0.5))
violin!(ax_runtime, fill(2, length(log_time_ccrrt)), log_time_ccrrt, color=(:mediumpurple, 0.5))
violin!(ax_runtime, fill(3, length(log_time_rd_prob)), log_time_rd_prob, color=(:crimson, 0.5))
violin!(ax_runtime, fill(4, length(log_time_rd_risk)), log_time_rd_risk, color=(:orange, 0.5))
violin!(ax_runtime, fill(5, length(log_time_hybrid)), log_time_hybrid, color=(:green, 0.5))
##
# 3. Manually create logarithmic ticks to make the linear axis look logarithmic.
#    First, find the overall range of the log-transformed data.
all_log_data = vcat(log_time_inflated, log_time_ccrrt, log_time_rd_prob, log_time_rd_risk, log_time_hybrid)
min_log_val = floor(minimum(all_log_data))
max_log_val = ceil(maximum(all_log_data))

#    Generate tick positions (e.g., -1, 0, 1) and labels (e.g., "10⁻¹", "10⁰", "10¹")
tick_values = min_log_val:0.5:max_log_val
tick_labels = [L"10^{%$val}" for val in tick_values] # Using LaTeXStrings for nice formatting
ax_runtime.yticks = (tick_values, tick_labels)


display(GLMakie.Screen(), fig_runtime)
#save(plotsdir("analysis1_violintime_with_ccrrt.pdf"), fig_runtime)
println("Displayed Figure 3: Runtime Comparison Violin Plot.\n")
##
#
# --- 4. Data Preparation for Paper Tables ---
println("--- Analysis 4: Preparing DataFrames for Paper Tables ---")

# Table for Inflated RRT*
table_inflated = @chain df_success begin
    @rsubset(:PlannerVariant == ^(:Inflated))
    @groupby(:ParameterValue)
    @combine(
        RD_Approx = mean(:RD_Approx_Prob),
        MC_H2 = mean(:MC_Prob_H2), MC_H3 = mean(:MC_Prob_H3), Length = mean(:FinalLength)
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
        RD_Approx = mean(:RD_Approx_Prob),
        MC_H2 = mean(:MC_Prob_H2), MC_H3 = mean(:MC_Prob_H3), Length = mean(:FinalLength)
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
        RD_Approx = mean(:RD_Approx_Prob),
        MC_H2 = mean(:MC_Prob_H2), MC_H3 = mean(:MC_Prob_H3), Length = mean(:FinalLength)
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
        CostType = "c (Prob)",
        Estimation = mean(:FinalCost),
        MC_H2 = mean(:MC_Prob_H2),
        MC_H3 = mean(:MC_Prob_H3)
    )
end

df_ch = @chain df_success begin
    @rsubset(:PlannerVariant == ^(:Hybrid) && :ParameterValue == rep_lambda) # Using the same representative lambda
    @combine(
        CostType = "ch (Hybrid, λ=$(round(rep_lambda, digits=3)))",
        Estimation = mean(:FinalCost),
        MC_H2 = mean(:MC_Prob_H2),
        MC_H3 = mean(:MC_Prob_H3)
    )
end

# RDRisk has two severity cases, stored in ParameterValue
df_cr = @chain df_success begin
    @rsubset(:PlannerVariant == ^(:RDRisk))
    @groupby(:ParameterValue)
    @combine(
        Estimation = mean(:FinalCost),
        MC_H2 = mean(:MC_Prob_H2),
        MC_H3 = mean(:MC_Prob_H3)
    )
    @transform!(:CostType = "cr (Risk, Case " .* string.(Int.(:ParameterValue)) .* ")")
    @select(:CostType, :Estimation, :MC_H2, :MC_H3)
end

table4 = vcat(df_c, df_ch, df_cr)
println("\nVariants Comparison Data (Table 4):")
println(table4)