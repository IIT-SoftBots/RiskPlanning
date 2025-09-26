using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames, DataFramesMeta
using JLD2
using PrettyTables
using Printf
using Statistics
using Dates

# --- Helper Function for Formatting ---

"""
    format_sig(x, n=3) -> String

Formats a number `x` to `n` significant digits. Handles non-numeric,
missing, and non-finite values gracefully.
"""
function format_sig(x, n=3)
    # --- FIX: First, check if the input is a number at all ---
    # If it's a String or another non-numeric type, return it as-is.
    if !(x isa Number)
        return x
    end

    # Now, we can safely perform numeric checks.
    if ismissing(x) || isnan(x)
        return "N/A"
    end

    return isfinite(x) ? @sprintf("%.*g", n, x) : string(x)
end

# --- Functions to Generate Tables for Each Benchmark ---

"""
A robust helper to load benchmark data, writing an error message to the IO stream
if the file is not found. Returns `nothing` on failure.
"""
function load_benchmark_data(io::IO, filename::String, benchmark_name::String)
    filepath = datadir("benchmarks", filename)
    if !isfile(filepath)
        println(io, "% ERROR: Results file for $benchmark_name not found at '$filepath'.")
        println(io, "% Please run the corresponding benchmark script first (e.g., `make data`).\n")
        return nothing
    end
    return wload(filepath)
end


function generate_benchmark1_tables(io::IO)
    println(io, "\n% " * "="^78)
    println(io, "% BENCHMARK 1: BASELINE, HYBRID, AND CC-RRT* COMPARISON")
    println(io, "% " * "="^78 * "\n")

    data_b1 = load_benchmark_data(io, "benchmark1_baseline_extended.jld2", "Benchmark 1")
    isnothing(data_b1) && return

    df = data_b1["results"]
    df_success = @rsubset(df, :Status == ^(:success) || :Status == ^(:success_recovered))
    
    # --- FIX: The formatter receives the cell's VALUE, not the whole table ---
    formatter = (value, i, j) -> format_sig(value)

    # --- Helper to wrap the table in LaTeX environment ---
    function print_wrapped_table(io, data, header, caption, label)
        table_string = sprint() do s_io
            pretty_table(s_io, data;
                backend=Val(:latex),
                header=header,
                formatters=formatter
            )
        end

        println(io, "\\begin{table}[h!]")
        println(io, "    \\centering")
        println(io, "    \\caption{", caption, "}")
        println(io, "    \\label{", label, "}")
        println(io, table_string)
        println(io, "\\end{table}\n\n")
    end

    # Table 1: Inflated RRT*
    table_inflated = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:Inflated))
        @groupby(:ParameterValue)
        @combine(RD_Approx=mean(:RD_Approx_Prob), MC_H2=mean(:MC_Prob_H2), MC_H3=mean(:MC_Prob_H3), Length=mean(:FinalLength))
        rename!(:ParameterValue => "χ")
    end
    print_wrapped_table(io, table_inflated,
        ["χ", "RD Approx P(C)", "MC P(C) (H2)", "MC P(C) (H3)", "Path Length"],
        "Performance of RRT* with inflated obstacles vs. safety factor χ.",
        "tab:inflated-rrt"
    )

    # Table 2: Hybrid RD-RRT*
    table_hybrid = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:Hybrid))
        @groupby(:ParameterValue)
        @combine(RD_Approx=mean(:RD_Approx_Prob), MC_H2=mean(:MC_Prob_H2), MC_H3=mean(:MC_Prob_H3), Length=mean(:FinalLength))
        rename!(:ParameterValue => "λ")
    end
    print_wrapped_table(io, table_hybrid,
        ["λ", "RD Approx P(C)", "MC P(C) (H2)", "MC P(C) (H3)", "Path Length"],
        "Performance of the Hybrid RD-RRT* variant vs. length weight λ.",
        "tab:hybrid-rrt"
    )

    # Table 3: CC-RRT*
    table_ccrrt = @chain df_success begin
        @rsubset(:PlannerVariant == ^(:CCRRT))
        @groupby(:ParameterValue)
        @combine(RD_Approx=mean(:RD_Approx_Prob), MC_H2=mean(:MC_Prob_H2), MC_H3=mean(:MC_Prob_H3), Length=mean(:FinalLength))
        rename!(:ParameterValue => "δ")
    end
    print_wrapped_table(io, table_ccrrt,
        ["δ", "RD Approx P(C)", "MC P(C) (H2)", "MC P(C) (H3)", "Path Length"],
        "Performance of CC-RRT* vs. the maximum collision probability threshold δ.",
        "tab:cc-rrt"
    )
end


function generate_benchmark2_tables(io::IO)
    println(io, "\n% " * "="^78)
    println(io, "% BENCHMARK 2: SAMPLER PERFORMANCE COMPARISON")
    println(io, "% " * "="^78 * "\n")

    data_b2 = load_benchmark_data(io, "benchmark2_samplers.jld2", "Benchmark 2")
    isnothing(data_b2) && return

    summary_df = RiskPlanning.ReportingUtils.process_sampler_results_to_summary(data_b2["results_df"])
    scenarios = unique(summary_df.Scenario)

    for scenario in scenarios
        println(io, "% Table for Sampler Performance in Scenario: $scenario")
        latex_string = RiskPlanning.ReportingUtils.sampler_summary_to_latex(summary_df, scenario)
        println(io, latex_string)
        println(io, "\n\n")
    end
end


function generate_benchmark3_tables(io::IO)
    println(io, "\n% " * "="^78)
    println(io, "% BENCHMARK 3: PARAMETER SENSITIVITY ANALYSIS")
    println(io, "% " * "="^78 * "\n")

    data_b3 = load_benchmark_data(io, "benchmark3_sensitivity.jld2", "Benchmark 3")
    isnothing(data_b3) && return

    df_agg = @chain data_b3["results_df"] begin
        @groupby(:Scenario, :RadiusComputer, :RadiusFactor, :SteerFactor)
        @combine(SuccessRate=mean(:Success), MeanCost=mean(:FinalCost[.&(:Success)]), MeanTime=mean(:PlanningTime[.&(:Success)]))
        @orderby(:Scenario, :RadiusComputer, :RadiusFactor, :SteerFactor)
    end

    # --- FIX: The formatter receives the cell's VALUE, not the whole table ---
    formatter = (value, i, j) -> format_sig(value)

    table_string = sprint() do s_io
        pretty_table(s_io, df_agg;
            backend=Val(:latex),
            header=["Scenario", "Radius Sched.", "Radius Factor", "Steer Factor", "Success Rate", "Mean Cost", "Mean Time (s)"],
            formatters=formatter
        )
    end

    println(io, "\\begin{table}[h!]")
    println(io, "    \\centering")
    println(io, "    \\caption{Summary of sensitivity analysis for search radius factor and cost steer threshold across different radius decay schedules.}")
    println(io, "    \\label{tab:sensitivity-summary}")
    println(io, table_string)
    println(io, "\\end{table}\n\n")
end


function generate_benchmark4_tables(io::IO)
    println(io, "\n% " * "="^78)
    println(io, "% BENCHMARK 4: SCALABILITY ANALYSIS")
    println(io, "% " * "="^78 * "\n")

    data_b4 = load_benchmark_data(io, "benchmark4_scalability.jld2", "Benchmark 4")
    isnothing(data_b4) && return

    df_agg = @chain data_b4["results_df"] begin
        @groupby(:NumUncertainObstacles)
        @combine(SuccessRate=mean(:Success), MeanTimeSuccess=mean(:PlanningTime[.&(:Success)]), StdTimeSuccess=std(:PlanningTime[.&(:Success)]))
        @orderby(:NumUncertainObstacles)
    end
    
    # --- FIX: The formatter receives the cell's VALUE, not the whole table ---
    formatter = (value, i, j) -> format_sig(value)

    table_string = sprint() do s_io
        pretty_table(s_io, df_agg;
            backend=Val(:latex),
            header=["Num. Unc. Obstacles", "Success Rate", "Mean Time (s)", "Std Dev Time (s)"],
            formatters=formatter
        )
    end
    
    println(io, "\\begin{table}[h!]")
    println(io, "    \\centering")
    println(io, "    \\caption{Planner scalability with respect to the number of uncertain obstacles. Time statistics are for successful runs only.}")
    println(io, "    \\label{tab:scalability}")
    println(io, table_string)
    println(io, "\\end{table}\n\n")
end


"""
    generate_report()

Main function to generate the complete LaTeX report file.
"""
function generate_report()
    output_filename = "latex_tables_report.txt"
    open(output_filename, "w") do io
        println(io, "% LaTeX Numerical Results Report")
        println(io, "% Generated automatically on $(now())")
        println(io, "% This file was generated by `generate_latex_report.jl`.")
        println(io, "% To regenerate, run `make report` from the project root.\n")
        println(io, "% Required LaTeX packages: {booktabs}, {caption}\n")

        generate_benchmark1_tables(io)
        generate_benchmark2_tables(io)
        generate_benchmark3_tables(io)
        generate_benchmark4_tables(io)
    end
    @info "LaTeX report successfully generated at: $output_filename"
end

# --- Execution ---
generate_report()