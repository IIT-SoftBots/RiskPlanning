using DataFrames
using JLD2
using GLMakie
using DataFramesMeta
using Statistics

# --- 0. Load Data ---
# Assumes the benchmark has been run and the results file exists.
try
    global data = wload(datadir("benchmarks", "benchmark1_baseline.jld2"))
catch e
    @error "Results file not found. Please run the `paper_reproduction.jl` benchmark first."
    rethrow(e)
end

df = data["results"]
theme_latexfonts()
# --- 1. Paper Figure Reproduction: RD-RRT* vs Optimal Inflated RRT* ---
# This section reproduces your existing analysis to generate the first violin plot.

println("--- Analysis 1: Comparing Collision Probability Distributions ---")

# Filter for successful runs only for fair comparison
df_success = @rsubset(df, :Status == ^(:success))

# Isolate the RD-RRT* (RDProb) Monte Carlo results
rd_prob_data = @rsubset(df_success, :PlannerVariant == ^(:RDProb))
rd_prob_data_h2 = rd_prob_data.MC_Prob_H2
rd_prob_data_h3 = rd_prob_data.MC_Prob_H3


# Find the best inflation factor (χ) for the baseline RRT*
inflated_agg = @chain df_success begin
    @rsubset(:PlannerVariant == ^(:Inflated))
    @groupby(:ParameterValue)
    @combine(:mean_prob = mean(:MC_Prob_H3))
end
best_chi = inflated_agg[argmin(inflated_agg.mean_prob), :ParameterValue]
println("Optimal inflation factor (χ) found: $(round(best_chi, digits=3))")

# Isolate the MC results for the baseline using only the best χ
best_inflated_data_h3 = @rsubset(df_success, :PlannerVariant == ^(:Inflated), :ParameterValue == best_chi).MC_Prob_H3

# Create the plot
fig_prob_dist = Figure(size=(800, 600))
ax_prob_dist = Axis(fig_prob_dist[1, 1],
    title="Collision Probability Distribution (H3)",
    xticks=(1:2, ["RD-RRT* (Proposed)", "Optimal Inflated RRT* (χ=$(round(best_chi, digits=2)))"]),
    ylabel="P(Collision)"
)

violin!(ax_prob_dist, fill(1, length(rd_prob_data_h3)), rd_prob_data_h3, color=(:crimson, 0.5))
violin!(ax_prob_dist, fill(2, length(best_inflated_data_h3)), best_inflated_data_h3, color=(:dodgerblue, 0.5))

display(fig_prob_dist)
println("Displayed Figure 1: Collision Probability Distributions.\n")


# --- 2. NEW ANALYSIS: Approximation Quality ---
# This section creates a scatter plot to show how well the planner's internal
# risk approximation correlates with the Monte Carlo simulation results.

println("--- Analysis 2: Evaluating Approximation Quality ---")

df_prob_approx = @rsubset(df_success, :PlannerVariant == ^(:RDProb))

fig_approx = Figure(size=(800, 800))
ax_approx = Axis(fig_approx[1, 1],
    title="Approximation Quality for RD-RRT*",
    xlabel="Approximated P(C) (Planner's FinalCost)",
    ylabel="Simulated P(C)",
    aspect=DataAspect()
)

# Plot each run as a point
scatter!(ax_approx, df_prob_approx.FinalCost, df_prob_approx.MC_Prob_H2,
    label="MC H2", color=(:green, 0.5)
)
scatter!(ax_approx, df_prob_approx.FinalCost, df_prob_approx.MC_Prob_H3,
    label="MC H3", color=(:blue, 0.5)
)

# Plot the y=x line for reference. A perfect approximation would lie on this line.
ablines!(ax_approx, 0, 1, color=:red, linestyle=:dash, label="Perfect Approximation (y=x)")

axislegend(ax_approx, position=:rb)
display(fig_approx)
println("Displayed Figure 2: Approximation Quality Scatter Plot.")
println("Points below the red line indicate the planner's overestimation of risk, which is the expected behavior.\n")


# --- 3. NEW ANALYSIS: Runtime Comparison ---
# This section creates a violin plot comparing the planning time across variants.

println("--- Analysis 3: Comparing Runtimes of Planner Variants ---")

# We need a representative Hybrid run. Let's pick one from the middle of the lambda range.
hybrid_params = sort(unique(@rsubset(df, :PlannerVariant == ^(:Hybrid)).ParameterValue))
rep_lambda = hybrid_params[end] # cld is ceiling division

# Extract planning times for each variant
time_rd_prob = @rsubset(df_success, :PlannerVariant == ^(:RDProb)).PlanningTime
time_rd_risk = @rsubset(df_success, :PlannerVariant == ^(:RDRisk)).PlanningTime # Both cases combined
time_hybrid = @rsubset(df_success, :PlannerVariant == ^(:Hybrid), :ParameterValue == rep_lambda).PlanningTime
time_inflated = @rsubset(df_success, :PlannerVariant == ^(:Inflated), :ParameterValue == best_chi).PlanningTime

fig_runtime = Figure(size=(1000, 700))
ax_runtime = Axis(fig_runtime[1, 1],
    title="Planning Time Distribution",
    xticks=(1:4, ["Inflated RRT*", "RD-RRT* (Prob)", "RD-RRT* (Risk)", "RD-RRT* (Hybrid)"]),
    ylabel="Planning Time (s)" # Runtimes can vary greatly, log scale is better
)

violin!(ax_runtime, fill(1, length(time_inflated)), time_inflated, color=(:dodgerblue, 0.5))
violin!(ax_runtime, fill(2, length(time_rd_prob)), time_rd_prob, color=(:crimson, 0.5))
violin!(ax_runtime, fill(3, length(time_rd_risk)), time_rd_risk, color=(:orange, 0.5))
violin!(ax_runtime, fill(4, length(time_hybrid)), time_hybrid, color=(:green, 0.5))

display(fig_runtime)
println("Displayed Figure 3: Runtime Comparison Violin Plot.\n")


# --- 4. Data Preparation for Paper Tables ---
# This section processes the main DataFrame into smaller, aggregated summary
# DataFrames that match the structure of Tables 2, 3, and 4 from the paper.

println("--- Analysis 4: Preparing DataFrames for Paper Tables ---")

# For Table 2 (Benchsafe)
println("--> Generating data for Table 2 (Benchsafe)")
table2_inflated = @chain df_success begin
    @rsubset(:PlannerVariant == ^(:Inflated))
    @groupby(:ParameterValue)
    @combine(
        Estimation = mean(:FinalCost), # For RRT*, cost is length, so this isn't the risk estimation. Let's name it Length.
        MC_H2 = mean(:MC_Prob_H2),
        MC_H3 = mean(:MC_Prob_H3)
    )
    rename!(:ParameterValue => "χ")
    # Note: The paper's Table 2 has an 'estimation' from (22). We can't compute that for RRT* paths
    # without re-evaluating each path with our cost functional, which is beyond this script.
    # For now, we'll use Length as a placeholder.
    rename!(:Estimation => "Length") 
end

table2_rd_rrt = @chain df_success begin
    @rsubset(:PlannerVariant == ^(:RDProb))
    @combine(
        Estimation = mean(:FinalCost), # Here, FinalCost IS the estimation from (22)
        MC_H2 = mean(:MC_Prob_H2),
        MC_H3 = mean(:MC_Prob_H3)
    )
end
println("RRT* (Inflated) Data (Table 2):")
println(table2_inflated)
println("\nRD-RRT* Data (Table 2):")
println(table2_rd_rrt)


# For Table 3 (Hybrid vs RRT*)
println("\n--> Generating data for Table 3 (Hybrid)")
table3_hybrid = @chain df_success begin
    @rsubset(:PlannerVariant == ^(:Hybrid))
    @groupby(:ParameterValue)
    @combine(
        Estimation = mean(:FinalCost),
        MC_H2 = mean(:MC_Prob_H2),
        MC_H3 = mean(:MC_Prob_H3),
        Length = mean(:FinalLength)
    )
    rename!(:ParameterValue => "λ")
end

# The paper compares against RRT* with χ = 1.1
rrt_for_table3 = @chain df_success begin
    @rsubset(:PlannerVariant == ^(:Inflated) && :ParameterValue ≈ 1.1)
    @combine(
        Estimation = mean(:FinalCost),
        MC_H2 = mean(:MC_Prob_H2),
        MC_H3 = mean(:MC_Prob_H3),
        Length = mean(:FinalLength)
    )
end
println("\nHybrid Variant Data (Table 3):")
println(table3_hybrid)
println("\nBaseline RRT* for Table 3 (χ=1.1):")
println(rrt_for_table3)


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