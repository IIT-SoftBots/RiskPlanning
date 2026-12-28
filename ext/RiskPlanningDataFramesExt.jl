module RiskPlanningDataFramesExt

using DataFrames
using DataFramesMeta
using LaTeXStrings
using Printf
using Statistics

import RiskPlanning.ReportingUtils: process_sampler_results_to_summary, sampler_summary_to_latex

"""
    process_sampler_results_to_summary(df::DataFrame) -> DataFrame

Processes a raw DataFrame from the sampler benchmark into an aggregated summary.

Takes a tidy DataFrame where each row is a single run and computes summary statistics
(mean, std, success rate) for key performance metrics, grouped by scenario and sampler.
"""
function process_sampler_results_to_summary(df::DataFrame)

    # Helper to calculate mean and std, returning NaNs for empty sets
    mean_safe(x) = isempty(x) || all(isnan, x) ? NaN : mean(skipmissing(x))
    std_safe(x) = length(skipmissing(x) |> collect) < 2 ? NaN : std(skipmissing(x))

    # This is the corrected block
    summary = @chain df begin
        @groupby(:Scenario, :Sampler)
        @combine(
            # Use a quoted symbol for the new column name
            :SuccessRate = mean(:Success),

            # Perform filtering and aggregation in one step using boolean indexing.
            # The .&(:Success) creates a boolean mask for the current group.
            :MeanFinalCost = mean_safe(:FinalCost[.&(:Success)]),
            :StdFinalCost  = std_safe(:FinalCost[.&(:Success)]),
            :MeanFinalLength = mean_safe(:FinalLength[.&(:Success)]),
            :StdFinalLength  = std_safe(:FinalLength[.&(:Success)]),
            :MeanPlanningTime = mean_safe(:PlanningTime[.&(:Success)]),

            # Create a different boolean mask for runs that found a first solution
            :MeanTimeToFirst = mean_safe(:TimeToFirst[.!isnan.(:TimeToFirst)]),
            :StdTimeToFirst  = std_safe(:TimeToFirst[.!isnan.(:TimeToFirst)]),
            :MeanCostToFirst = mean_safe(:CostToFirst[.!isnan.(:CostToFirst)]),
            :StdCostToFirst  = std_safe(:CostToFirst[.!isnan.(:CostToFirst)])
        )
    end

    return summary
end


"""
    sampler_summary_to_latex(
        summary_df::DataFrame,
        scenario_name::String;
        caption::String="Performance comparison of sampling strategies.",
        label::String="tab:sampler-comparison"
    ) -> String

Converts a summary DataFrame for a single scenario into a publication-quality LaTeX table string.
"""
function sampler_summary_to_latex(
    summary_df::DataFrame,
    scenario_name::String;
    caption::String="Performance comparison of sampling strategies for the \"$scenario_name\" scenario.",
    label::String="tab:sampler-comparison-$(lowercase(replace(scenario_name, " " => "-")))"
)

    df_scenario = @rsubset(summary_df, :Scenario == scenario_name)

    # Define the order of samplers (columns) and metrics (rows) for the table
    samplers = ["Uniform", "Dispersed", "Frontier (Eucl)", "Frontier (Risk)"]
    metrics = [
        ("Success Rate", (row) -> @sprintf("%.0f\\%%", 100 * row.SuccessRate)),
        ("Planning Time (s)", (row) -> format_stat(row.MeanPlanningTime, NaN)), # Only show mean time
        ("Final Cost", (row) -> format_stat(row.MeanFinalCost, row.StdFinalCost)),
        ("Final Length", (row) -> format_stat(row.MeanFinalLength, row.StdFinalLength)),
        ("Time to First Sol. (s)", (row) -> format_stat(row.MeanTimeToFirst, row.StdTimeToFirst)),
        ("Cost of First Sol.", (row) -> format_stat(row.MeanCostToFirst, row.StdCostToFirst)),
    ]

    # --- Build LaTeX String ---

    # Header
    header = "Metric & " * join(samplers, " & ") * " \\\\"

    # Table body
    body_rows = String[]
    for (metric_name, formatter) in metrics
        row_str = metric_name
        for sampler_name in samplers
            row_data = @rsubset(df_scenario, :Sampler == sampler_name)
            value_str = if nrow(row_data) == 1
                formatter(row_data[1, :])
            else
                "Error" # Should not happen if data is clean
            end
            row_str *= " & " * value_str
        end
        push!(body_rows, row_str * " \\\\")
    end
    body = join(body_rows, "\n        ")

    # Using LatexStrings.jl L"..." macro to avoid escaping backslashes
    return L"""
    \begin{table}[h!]
        \centering
        \caption{%$caption}
        \label{%$label}
        \begin{tabular}{lcccc}
            \toprule
            %$header
            \midrule
            %$body
            \bottomrule
        \end{tabular}
    \end{table}
    """
end

"""
Internal helper to format mean ± std, handling NaNs gracefully.
"""
function format_stat(mean_val, std_val)
    if isnan(mean_val)
        return "N/A"
    elseif isnan(std_val)
        return @sprintf("%.2f", mean_val)
    else
        return @sprintf("%.2f \\pm %.2f", mean_val, std_val)
    end
end



end
