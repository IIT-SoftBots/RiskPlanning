# file: scripts/benchmark_02_samplers.jl

using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Printf
using ThreadsX # For parallel execution
using JLD2

"""
    run_sampler_benchmark(; ...)

Runs a comprehensive benchmark to analyze sampler performance, behavior, and convergence.

This experiment tests a set of specified samplers across multiple challenging scenarios. For each
combination, it performs multiple runs to gather statistical data. Crucially, it logs the
convergence history (best cost over time) for each run, allowing for detailed "anytime"
performance analysis.

The results are saved as a single, tidy DataFrame to a JLD2 file.
"""
function run_sampler_benchmark(;
    # --- Experiment Configuration ---
    n_runs::Int = 20,
    max_time::Float64 = 200.0,
    n_samples_limit::Int = 10000, # A fallback limit
    
    # --- Factors to Test ---
    scenarios::Dict = Dict(
        "Paper Default" => () -> get_paper_scenario(),
        "Risk Trap" => () -> generate_funnel_trap_scenario(), # Using the more descriptive name
        "Local Minimum" => () -> generate_local_minimum_scenario()
    ),
    samplers::Dict = Dict(
        "Uniform" => () -> UniformSampler(goal_bias=0.1),
        "Frontier (Eucl)" => () -> FrontierSampler(heuristic=RiskPlanning.eucl_heur, goal_bias=0.1, p_global=0.2),
        "Frontier (Risk)" => () -> MahalanobisFrontierSampler(λ_dist=1.0, λ_risk=3.0, goal_bias=0.1)
    ),
    
    # --- Fixed Parameters for Consistency ---
    finder_factory = make_quadtree_finder,
    cost_type::Symbol = :RDProbHybrid,
    max_step::Float64 = 0.3,
    
    planner_defaults::Dict = Dict(
        :propagate_cost => true,
        :search_radius_factor => 0.4,
        :cost_steer_threshold => 0.4,
        :convergence_log_frequency => 50 # Log every 50 samples
    ),

    # --- Output ---
    output_filename_prefix::String = "benchmark2_samplers"
)
    # --- Initialization ---
    all_runs_to_do = []
    for scenario_name in keys(scenarios), sampler_name in keys(samplers), run_id in 1:n_runs
        push!(all_runs_to_do, (scenario_name, sampler_name, run_id))
    end
    
    total_runs = length(all_runs_to_do)
    @info "--- Starting Sampler Performance & Convergence Benchmark ---"
    @info "Total Scenarios: $(length(scenarios)) | Total Samplers: $(length(samplers))"
    @info "Runs per combination: $n_runs | Total simulations: $total_runs"
    @info "Termination: max_time = $(max_time)s OR max_samples = $n_samples_limit"

    # --- Main Execution Loop (Parallelized) ---
    results_list = ThreadsX.map(all_runs_to_do) do (scenario_name, sampler_name, run_id)
        # Setup for this specific run (inside the parallel task)
        problem = scenarios[scenario_name](cost_type=cost_type, max_step=max_step, lambda=1e-8)
        sampler = samplers[sampler_name]()
        
        planner = RRTStar(
            n_samples=n_samples_limit,
            max_time=max_time,
            sampler=sampler;
            planner_defaults...
        )

        Random.seed!(hash((scenario_name, sampler_name, run_id)))
        
        solution = plan!(planner, problem, finder_factory)
        
        fsi = solution.first_solution_info
        
        # Return a flat NamedTuple with all parameters and results for this run
        return (
            Scenario=scenario_name, Sampler=sampler_name, RunID=run_id,
            Status=solution.status,
            Success=is_successful(solution),
            FinalCost=solution.cost,
            FinalLength=solution.euclidean_length,
            PlanningTime=solution.planning_time,
            TotalNodes=length(solution.states),
            TimeToFirst=!isnothing(fsi) ? fsi.time_found : NaN,
            CostToFirst=!isnothing(fsi) ? fsi.cost : NaN,
            LengthToFirst=!isnothing(fsi) ? fsi.euclidean_length : NaN,
            ConvergenceHistory=solution.convergence_history
        )
    end

    # --- Aggregate and Save ---
    df_raw = DataFrame(results_list)
    
    params_for_savename = @dict n_runs max_time n_samples_limit cost_type
    output_path = datadir("benchmarks", output_filename_prefix * ".jld2")
    
    wsave(output_path, Dict("results_df" => df_raw, "params" => params_for_savename))
    @info "Benchmark complete. Raw results saved to: $output_path"
    
    return df_raw
end



    raw_results_df = run_sampler_benchmark()

    # Immediately process and display the results using the new reporting functions
    println("\n" * "="^120)
    println("GENERATING SUMMARY TABLES AND LATEX OUTPUT")
    println("="^120)
    
    # Load the reporting utilities (assuming they are in the RiskPlanning module)
    using RiskPlanning.ReportingUtils

    # Process the raw data into a summary table
    summary_df = process_sampler_results_to_summary(raw_results_df)

    # Generate and print a LaTeX table for one of the scenarios as a demonstration
    scenario_to_show = "Risk Trap"
    println("\n--- LaTeX Table for Scenario: '$scenario_to_show' ---")
    
    latex_string = sampler_summary_to_latex(summary_df, scenario_to_show)
    println(latex_string)
