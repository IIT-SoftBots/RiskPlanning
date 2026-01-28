module ReportingUtils

using RiskPlanning
using PrettyTables
using Printf
using Statistics
using DrWatson
using ..PlanningCore
using ..Geometry
using LaTeXStrings
using DataFrames
using DataFramesMeta
using JLD2


export summarize_solution, summarize_benchmark, save_planning_result
export process_sampler_results_to_summary, sampler_summary_to_latex


"""
    summarize_solution(sol::PlannerSolution, prob::PlanningProblem, planner::AbstractPlanner)

Prints a comprehensive, formatted summary of a single planning result.

The function creates a dynamic, multi-section table that includes:
1.  A title and subtitle with high-level algorithm information.
2.  Core numerical results (status, cost, time, etc.).
3.  A section detailing the parameters of the main planner (e.g., RRTStar).
4.  A section detailing the parameters of the sampler used.
"""
function summarize_solution(sol::PlannerSolution, prob::PlanningProblem, planner::AbstractPlanner)
    
    # --- 1. Construct Title and Subtitle from Solution Data ---
    planner_name = string(nameof(typeof(planner)))
    sampler_name = string(nameof(typeof(planner.sampler)))
    
    title_str = "Solution Summary for $(planner_name)"
    subtitle_str = "Sampler: $(sampler_name) | Finder: $(sol.finder_name)"

    status_string = string(sol.status)
    if sol.status == :timed_out_corrupted
        status_string *= " (FINAL STATE IS INVALID)"
    end
    

    # --- 2. Build the Data Matrix for Each Section ---
    
    # Helper to create a formatted section from a dictionary
    function build_param_section(dict::Dict, ignores::Vector{Symbol})
        section_data = Matrix{String}(undef, 0, 2)
        for (key, val) in dict
            if key ∉ ignores
                row_label = "  ├─ " * string(key)
                row_val = string(val)
                section_data = [section_data; [row_label row_val]]
            end
        end
        return section_data
    end

    # Section 1: Core Metrics
    core_data = [
        "Start"                  string(prob.start);
        "Goal"                   string(prob.goal.region.c);
        "Max Euclidean Step"     string(prob.bvp.constraints.b);
        "# Deterministic Obstacles"  string(length(prob.checker.balls) + length(prob.checker.boxes));
        #"# Uncertain Obstacles"  string(length(prob.bvp.cost.obstacles));
        "Status"                 status_string;
        "Final Cost"             @sprintf("%.4f", sol.cost);
        "Final Euclidean Length" @sprintf("%.4f", sol.euclidean_length);
        "Path Nodes"             string(length(sol.path));
        "Total Nodes in Graph"   string(length(sol.states));
        "Total Planning Time"    @sprintf("%.3f s", sol.planning_time);
    ]
    
    # Section 2: Planner Parameters
    planner_params = struct2dict(planner)
    planner_header = ["--- Planner Parameters ---" ""]
    planner_data = build_param_section(planner_params, [:sampler]) # Ignore sampler, we'll detail it next

    # Section 3: Sampler Parameters
    sampler_params = struct2dict(planner.sampler)
    sampler_header = ["--- Sampler Parameters ---" ""]
    sampler_data = build_param_section(sampler_params, [:heuristic, :pq])


    # --- NEW: First Solution Section ---
    first_sol_header = ["--- First Solution Metrics ---" ""]
    first_sol_data = if !isnothing(sol.first_solution_info)
        fsi = sol.first_solution_info
        [
            "  ├─ Time Found" @sprintf("%.3f s", fsi.time_found);
            "  ├─ Cost" @sprintf("%.4f", fsi.cost);
            "  ├─ Euclidean Length" @sprintf("%.4f", fsi.euclidean_length); # NEW
            "  └─ Nodes in Tree" string(fsi.node_count_at_discovery)
        ]
    else
        ["  └─ No solution found" ""]
    end
    
    full_data = [core_data; first_sol_header; first_sol_data; planner_header; planner_data; sampler_header; sampler_data]

    # --- 4. Print the Final Table ---
    println(title_str)
    println(subtitle_str)
    pretty_table(
        full_data,
        column_labels = ["Metric", "Value"],
        alignment = :l,
    )
end

"""
    _prepare_save_params(planner) -> Dict

Internal helper to create a flat dictionary of parameters suitable for `savename`,
handling the nested sampler struct.
"""
function _prepare_save_params(planner)
    planner_dict = struct2dict(planner)
    
    # Extract sampler, convert it to a dict, and clean it up for the filename
    if haskey(planner_dict, :sampler)
        sampler_obj = pop!(planner_dict, :sampler)
        sampler_dict = struct2dict(sampler_obj)
        
        # Add a prefix to sampler keys to avoid collisions, e.g., "sampler_goal_bias"
        prefixed_sampler_dict = Dict(Symbol("sampler_", k) => v for (k,v) in sampler_dict)

        # Merge the dictionaries to get a single, flat parameter list
        merge!(planner_dict, prefixed_sampler_dict)
    end
    
    return planner_dict
end

"""
    save_planning_result(
        save_dir::String,
        planner,
        result; # Can be a figure, a solution object, etc.
        scenario_name="scenario",
        filetype=".png",
        ignores = ["propagate_cost", "sampler_heuristic", "sampler_pq"]
    )

Saves a planning result (like a plot or solution data) to a structured directory.

# Example Directory Structure
`plots/scenario_name/RRTStar/FrontierSampler/n_samples=5000_sampler_goal_bias=0.05.png`
"""
function save_planning_result(
    save_dir::String,
    planner,
    result;
    scenario_name="scenario",
    filetype=".jld2",
    ignores = ["propagate_cost", "sampler_heuristic", "sampler_pq"]
)
    params = _prepare_save_params(planner)
    sampler_name = string(nameof(typeof(planner.sampler)))
    planner_name = string(nameof(typeof(planner)))

    # Create the nested directory path
    path = joinpath(save_dir, scenario_name, planner_name, sampler_name)

    # Generate the filename from the flat parameter dictionary
    filename = savename(params; ignores, connector="_", allowedtypes=(Real, String, Symbol)) * filetype

    # DrWatson's wsave will create the path if it doesn't exist
    full_path = joinpath(path, filename)
    wsave(full_path, result)
    @info "Result saved to: $full_path"
end

"""
    _calculate_stats(solutions::Vector{PlannerSolution})

Internal helper to robustly calculate summary statistics from a vector of solutions.
Handles the case where no successful runs occurred.
"""
function _calculate_stats(solutions::Vector{PlannerSolution})
    successful_runs = filter(is_successful, solutions)
    first_sols = [s.first_solution_info for s in successful_runs if !isnothing(s.first_solution_info)]
    n_total = length(solutions)
    n_success = length(successful_runs)

    # Helper to safely compute mean and std, returning NaN for empty inputs
    function safe_stats(values)
        isempty(values) && return (mean=NaN, std=NaN)
        return (mean=mean(values), std=std(values))
    end

    return (
        success_rate = n_total > 0 ? n_success / n_total : 0.0,
        cost = safe_stats([s.cost for s in successful_runs]),
        length = safe_stats([s.euclidean_length for s in successful_runs]),
        time = safe_stats([s.planning_time for s in successful_runs]),
        first_time = safe_stats([f.time_found for f in first_sols]),
        first_cost = safe_stats([f.cost for f in first_sols])
    )
end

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