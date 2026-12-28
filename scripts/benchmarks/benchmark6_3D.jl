using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using StaticArrays

"""
    run_3d_benchmark(; ...)

Focused 3D benchmark producing only two datasets:
1) Timing vs number of uncertain obstacles (mean over successful runs in analysis).
2) Approximation quality over random complex 3D scenarios.

Planning is done with RDProbHybrid (default lambda=1e-7), while approximation
quality is always evaluated against RDProb on the same uncertain obstacles.
"""
function run_3d_benchmark(;
    n_runs_per_level::Int = 25,
    n_random_scenarios::Int = 100,
    n_samples::Int = 10000,
    n_mc_samples::Int = 10000,
    max_step::Float64 = 1.0,
    lambda::Float64 = 1e-7,

    # Experiment 1: timing-vs-obstacles (3D)
    n_unc_levels = [5, 10, 15, 20, 25, 30],
    timing_n_boxes::Int = 10,
    timing_n_balls::Int = 10,

    # Experiment 2: approximation quality (3D complex)
    complex_workspace = AxisAlignedBox(SVector(0.0, 0.0, 0.0), SVector(10.0, 10.0, 10.0)),
    complex_n_boxes::Int = 25,
    complex_n_balls::Int = 25,
    complex_n_unc::Int = 25,

    dist_type::Symbol = :gaussian,

    # planner config
    sampler_factory = () -> UniformSampler(goal_bias=0.05),
    # If this benchmark is rerun: use make_growing_kdtree_finder, now the default of the planners, for all of them.
    finder_factory = make_ntree_finder,
    planner_defaults = Dict(
        :search_radius_factor => 0.7,
        :cost_steer_threshold => 0.2
    ),

    output_filename::String = "benchmark6_3d.jld2"
)
    @info "--- Benchmark 6: Focused 3D (timing + approximation quality) ---"
    @info "n_runs_per_level=$n_runs_per_level | n_random_scenarios=$n_random_scenarios | n_samples=$n_samples | MC=$n_mc_samples | max_step=$max_step | lambda=$lambda | dist_type=$dist_type"

    timing_results = NamedTuple[]
    approx_results = NamedTuple[]

    # ---------- Experiment 1: timing vs number of uncertain obstacles ----------
    total_timing_runs = length(n_unc_levels) * n_runs_per_level
    @info "Timing experiment: levels=$n_unc_levels | runs per level=$n_runs_per_level | total=$total_timing_runs"

    trial_idx = 0
    for n_unc in n_unc_levels
        for run_id in 1:n_runs_per_level
            trial_idx += 1
            @info "Timing trial $trial_idx/$total_timing_runs (n_unc=$n_unc, run=$run_id)"
            Random.seed!(hash((:b6, :timing, n_unc, run_id, dist_type, lambda)))

            problem = generate_complex_scenario(
                workspace=complex_workspace,
                n_boxes=timing_n_boxes,
                n_balls=timing_n_balls,
                n_unc=n_unc,
                mode=HybridMode(max_step, lambda),
                dist_type=dist_type
            )

            planner = RRTStar(n_samples=n_samples, sampler=sampler_factory(); planner_defaults...)
            sol = plan!(planner, problem, finder_factory)

            push!(timing_results, (
                NumUncertainObstacles=n_unc,
                RunID=run_id,
                Status=sol.status,
                Success=is_successful(sol),
                PlanningTime=sol.planning_time,
                FinalCost=sol.cost,
                FinalLength=sol.euclidean_length
            ))
        end
    end

    # ---------- Experiment 2: approximation quality on random 3D complex scenarios ----------
    @info "Approximation experiment: random complex scenarios=$n_random_scenarios"

    function process_approx_solution(sol, validation_cost_func, scenario_id)
        mc_probs = run_monte_carlo_validation(sol, validation_cost_func; n_samples=n_mc_samples)
        rd_approx = is_successful(sol) ? evaluate_path_cost(sol.path, validation_cost_func) : Inf

        return (
            ScenarioID=scenario_id,
            Status=sol.status,
            Success=is_successful(sol),
            PlanningTime=sol.planning_time,
            FinalCost=sol.cost,
            FinalLength=sol.euclidean_length,
            MC_Prob_H2=mc_probs.h2,
            MC_Prob_H3=mc_probs.h3,
            RD_Approx_Prob=rd_approx
        )
    end

    for scenario_id in 1:n_random_scenarios
        @info "Approximation scenario $scenario_id/$n_random_scenarios"
        Random.seed!(hash((:b6, :approx_scenario, scenario_id, dist_type, lambda)))

        problem = generate_complex_scenario(
            workspace=complex_workspace,
            n_boxes=complex_n_boxes,
            n_balls=complex_n_balls,
            n_unc=complex_n_unc,
            mode=HybridMode(max_step, lambda),
            dist_type=dist_type
        )

        validation_cost_func = RDProb(problem.bvp.cost.obstacles)

        planner = RRTStar(n_samples=n_samples, sampler=sampler_factory(); planner_defaults...)
        sol = plan!(planner, problem, finder_factory)
        push!(approx_results, process_approx_solution(sol, validation_cost_func, scenario_id))
    end

    timing_df = DataFrame(timing_results)
    approx_df = DataFrame(approx_results)

    output_path = datadir("benchmarks", output_filename)
    params = Dict(
        "n_runs_per_level" => n_runs_per_level,
        "n_random_scenarios" => n_random_scenarios,
        "n_samples" => n_samples,
        "n_mc_samples" => n_mc_samples,
        "max_step" => max_step,
        "lambda" => lambda,
        "dist_type" => dist_type,
        "n_unc_levels" => collect(n_unc_levels),
        "timing_n_boxes" => timing_n_boxes,
        "timing_n_balls" => timing_n_balls,
        "complex_n_boxes" => complex_n_boxes,
        "complex_n_balls" => complex_n_balls,
        "complex_n_unc" => complex_n_unc,
        "finder" => "make_ntree_finder"
    )

    wsave(output_path, Dict(
        "timing_results" => timing_df,
        "approx_results" => approx_df,
        "params" => params
    ))
    @info "Saved benchmark to $output_path"
    return (timing_df=timing_df, approx_df=approx_df)
end

##

# --- Execution ---
if abspath(PROGRAM_FILE) == @__FILE__
	run_3d_benchmark()
end
