using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Printf
using OhMyThreads: tmap
using JLD2
using ProgressMeter

"""
    run_sensitivity_benchmark(; ...)

Runs a benchmark to analyze the sensitivity of the RD-RRT* (Hybrid) planner
to key parameters: the rewiring radius rfactor and the radius decay schedule.

It tests a factorial combination of:
- A set of challenging scenarios.
- Several radius computation functions (constant, shrinking, etc.).
- A range of search radius multiplier factors.

This helps identify robust parameter settings and understand the trade-offs between
solution quality and computation time.
"""
function run_sensitivity_benchmark(;
    # --- Experiment Configuration ---
    n_runs::Int = 30,
    max_time::Float64 = 15.0,
    n_samples_limit::Int = 3000,
    max_tasks::Int = Threads.nthreads(), # For parallel execution

    # --- Independent Variables (Factors to Test) ---
    scenarios::Dict = Dict(
        "Paper Default" => () -> get_paper_scenario(mode=HybridMode(0.3, 1e-8)),
        "Local Minimum" => () -> generate_local_minimum_scenario(mode=HybridMode(0.3, 1e-8))
    ),
    radius_computers::Dict = Dict(
        "constant" => RiskPlanning.constant_radius_fn,
        "shrinking" => RiskPlanning.shrinking_radius_fn,
        "linear_decay" => RiskPlanning.linear_decay_fn,
        "exponential_decay" => RiskPlanning.exponential_decay_fn
    ),
    radius_factors = [0.1, 0.3, 0.5, 1.0, 1.5, 2.5],
    steering_radiuses = [0.1, 0.2, 0.3, 0.4, 0.5],

    # --- Fixed "Best" Planner Configuration ---
    sampler_factory = () -> UniformSampler(goal_bias=0.1),
    # If this benchmark is rerun: use make_growing_kdtree_finder, now the default of the planners, for all of them.
    finder_factory = make_ntree_finder,
    planner_defaults::Dict = Dict(
        :propagate_cost => true,
        :max_time => max_time,
        :n_samples => n_samples_limit
    ),

    # --- Output ---
    output_filename_prefix::String = "benchmark3_sensitivity"
)
    # --- Initialization ---
    all_runs_to_do = []
    for scenario_name in keys(scenarios), (rc_name, rc_func) in radius_computers, rfactor in radius_factors, steer in steering_radiuses, run_id in 1:n_runs
        push!(all_runs_to_do, (scenario_name, rc_name, rc_func, rfactor, steer, run_id))
    end

    total_runs = length(all_runs_to_do)
    @info "--- Starting Parameter Sensitivity Benchmark ---"
    @info "Scenarios: $(length(scenarios)) | Radius Computers: $(length(radius_computers)) | Factors: $(length(radius_factors))"
    @info "Runs per combination: $n_runs | Total simulations: $total_runs"

    # --- Main Execution Loop (Parallelized) ---
    results_list = tmap(all_runs_to_do; scheduler=:dynamic, ntasks=max_tasks) do (scenario_name, rc_name, rc_func, rfactor, steer, run_id)
        problem = scenarios[scenario_name]()
        sampler = sampler_factory()

        planner = RRTStar(;
            sampler=sampler,
            search_radius_factor=rfactor,
            radius_computer=rc_func,
            cost_steer_threshold=steer,
            planner_defaults...
        )

        Random.seed!(hash((scenario_name, rc_name, rfactor, steer, run_id)))
        solution = plan!(planner, problem, finder_factory)

        return (
            Scenario=scenario_name,
            RadiusComputer=rc_name,
            RadiusFactor=rfactor,
            SteerFactor=steer,
            RunID=run_id,
            Status=solution.status,
            Success=is_successful(solution),
            FinalCost=solution.cost,
            PlanningTime=solution.planning_time
        )
    end

    # --- Aggregate and Save ---
    df_raw = DataFrame(results_list)
    params_for_savename = @dict n_runs max_time
    output_path = datadir("benchmarks", output_filename_prefix * ".jld2")

    wsave(output_path, Dict("results_df" => df_raw, "params" => params_for_savename))
    @info "Benchmark complete. Results saved to: $output_path"

    return df_raw
end

# --- Execution ---
if abspath(PROGRAM_FILE) == @__FILE__
	run_sensitivity_benchmark()
end
