using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Printf
using JLD2
using StaticArrays

"""
    run_single_scalability_trial(n_unc::Int, run_id::Int; kwargs...)

Performs a single, isolated planning run for the scalability benchmark.

By encapsulating the run in a function, we create a "function barrier." This ensures
that the large `solution` object created by `plan!` is properly scoped and can be
fully garbage collected after the function returns, preventing memory leaks across trials.
"""
function run_single_scalability_trial(
    n_unc::Int, 
    run_id::Int; 
    sampler, 
    planner_defaults,
    scenario_generator
)
    # Seed for this specific, isolated run
    Random.seed!(hash((n_unc, run_id)))

    # Generate the problem for this run
    problem = scenario_generator(n_unc)
    
    planner = RRTStar(; sampler=sampler, planner_defaults...)
    
    solution = plan!(planner, problem)

    # Return only the necessary, lightweight summary data as a NamedTuple.
    # The massive `solution` object will be discarded when this function exits.
    return (
        NumUncertainObstacles=n_unc,
        RunID=run_id,
        Status=solution.status,
        Success=is_successful(solution),
        FinalCost=solution.cost,
        PlanningTime=solution.planning_time,
        TotalNodes=length(solution.states)
    )
end


function run_scalability_benchmark(;
    # --- Experiment Configuration ---
    n_runs_per_level::Int = 25, # You can now safely increase this
    max_time::Float64 = 60.0,
    n_samples_limit::Int = 5000,

    # --- Independent Variable ---
    n_unc_levels = [5, 10, 15, 20, 25, 30],

    # --- Fixed "Best" Planner Configuration ---
    sampler = UniformSampler(goal_bias=0.01),
    planner_defaults::Dict = Dict(
        :propagate_cost => true,
        :search_radius_factor => 0.5,
        :cost_steer_threshold => 0.3,
        :max_time => max_time,
        :n_samples => n_samples_limit
    ),

    # --- Scenario Generation ---
    scenario_generator = n_unc -> generate_complex_scenario(
        n_unc=n_unc, n_boxes=10, n_balls=10, mode=HybridMode(0.4, 1e-8),
        workspace=AxisAlignedBox(SVector(0.0, 0.0), SVector(20.0, 15.0))
    ),

    # --- Output ---
    output_filename_prefix::String = "benchmark4_scalability"
)
    # --- Initialization ---
    all_runs_to_do = []
    for n_unc in n_unc_levels, run_id in 1:n_runs_per_level
        push!(all_runs_to_do, (n_unc, run_id))
    end

    total_runs = length(all_runs_to_do)
    @info "--- Starting Scalability Benchmark ---"
    @info "Complexity Levels (n_unc): $n_unc_levels"
    @info "Runs per level: $n_runs_per_level | Total simulations: $total_runs"

    # The number of obstacles is part of the type of the problem, so every level compiles its own planner code.
    # An unrecorded run per level keeps that out of the times.
    for n_unc in n_unc_levels
        run_single_scalability_trial(n_unc, 0; sampler, planner_defaults, scenario_generator)
    end

    # --- Main Execution Loop (Serial) ---
    results_list = []
    for (i, (n_unc, run_id)) in enumerate(all_runs_to_do)
        @info "Running trial $i of $total_runs (n_unc=$n_unc, run=$run_id)..."
        
        # Call the isolated trial function
        result_tuple = run_single_scalability_trial(
            n_unc, run_id;
            sampler, planner_defaults, scenario_generator
        )
        
        push!(results_list, result_tuple)

        # --- Aggressive Garbage Collection ---
        # This is now much more likely to be effective because the `solution`
        # object is guaranteed to be out of scope.
        GC.gc()
    end

    # --- Aggregate and Save ---
    df_raw = DataFrame(results_list)
    params_for_savename = @dict n_runs_per_level max_time
    output_path = datadir("benchmarks", output_filename_prefix * ".jld2")

    wsave(output_path, Dict("results_df" => df_raw, "params" => params_for_savename))
    @info "Benchmark complete. Results saved to: $output_path"

    return df_raw
end

# --- Execution ---
if abspath(PROGRAM_FILE) == @__FILE__
	run_scalability_benchmark()
end
