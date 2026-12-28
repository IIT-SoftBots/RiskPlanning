using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Printf
using JLD2

"""
    run_cauchy_benchmark(; ...)

Benchmarks RD-RRT* (RDProb + optional Hybrid) on the paper 2D scenario under:
- Gaussian obstacle distribution context
- Cauchy obstacle distribution context

Monte Carlo validation uses the SAME distribution context as planning (via cost_func.obstacles).
"""
function run_cauchy_benchmark(;
    # --- Experiment config ---
    n_runs::Int = 100,
    n_samples::Int = 5000,
    n_mc_samples::Int = 10000,
    max_step::Float64 = 0.3,

    dist_types = [:gaussian, :cauchy],

    # optional: include Hybrid too
    run_hybrid::Bool = true,
    lambdas = 10.0 .^ range(-8, -2, length=4),

    # planner config
    sampler_factory = () -> UniformSampler(goal_bias=0.05),
    # If this benchmark is rerun: use make_growing_kdtree_finder, now the default of the planners, for all of them.
    finder_factory = make_ntree_finder,
    planner_defaults = Dict(
        :search_radius_factor => 0.4,
        :cost_steer_threshold => 0.3
    ),

    # output
    output_filename::String = "benchmark5_cauchy.jld2"
)
    @info "--- Benchmark 5: Cauchy vs Gaussian (2D paper scenario) ---"
    @info "Runs per setting: $n_runs | n_samples=$n_samples | MC=$n_mc_samples | max_step=$max_step"
    @info "dist_types = $dist_types | run_hybrid = $run_hybrid"

    results = NamedTuple[]

    # helper
    function process_solution(sol, validation_cost_func, dist_type, variant::Symbol, param_value, run_id)
        mc_probs = run_monte_carlo_validation(sol, validation_cost_func; n_samples=n_mc_samples)
        rd_approx = is_successful(sol) ? evaluate_path_cost(sol.path, validation_cost_func) : Inf

        return (
            DistType = dist_type,
            PlannerVariant = variant,
            ParameterValue = Float64(param_value),
            RunID = run_id,
            Status = sol.status,
            FinalCost = sol.cost,
            FinalLength = sol.euclidean_length,
            PlanningTime = sol.planning_time,
            MC_Prob_H2 = mc_probs.h2,
            MC_Prob_H3 = mc_probs.h3,
            RD_Approx_Prob = rd_approx
        )
    end

    # For each dist type, keep a fixed validation environment
    for dist_type in dist_types
        @info "Setting up scenario for dist_type = $dist_type"

        base_problem = get_paper_scenario(mode=RDMode(max_step), dist_type=dist_type)
        validation_cost_func = base_problem.bvp.cost

        # --- RDProb runs ---
        @info "Running RDProb planner (dist_type=$dist_type)..."
        for run_id in 1:n_runs
            Random.seed!(hash((:b5, :RDProb, dist_type, run_id)))
            planner = RRTStar(n_samples=n_samples, sampler=sampler_factory(); planner_defaults...)
            sol = plan!(planner, base_problem, finder_factory)
            push!(results, process_solution(sol, validation_cost_func, dist_type, :RDProb, 0.0, run_id))
        end

        # --- Hybrid runs ---
        if run_hybrid
            for λ in lambdas
                @info "Running Hybrid (λ=$( @sprintf("%.1e", λ) )), dist_type=$dist_type"
                hybrid_problem = get_paper_scenario(mode=HybridMode(max_step, λ), dist_type=dist_type)
                for run_id in 1:n_runs
                    Random.seed!(hash((:b5, :Hybrid, dist_type, λ, run_id)))
                    planner = RRTStar(n_samples=n_samples, sampler=sampler_factory(); planner_defaults...)
                    sol = plan!(planner, hybrid_problem, finder_factory)
                    push!(results, process_solution(sol, validation_cost_func, dist_type, :Hybrid, λ, run_id))
                end
            end
        end
    end

    df = DataFrame(results)

    output_path = datadir("benchmarks", output_filename)
    params = Dict(
        "n_runs" => n_runs,
        "n_samples" => n_samples,
        "n_mc_samples" => n_mc_samples,
        "max_step" => max_step,
        "dist_types" => dist_types,
        "run_hybrid" => run_hybrid,
        "lambdas" => collect(lambdas)
    )

    wsave(output_path, Dict("results" => df, "params" => params))
    @info "Saved benchmark to $output_path"
    return df
end

# --- Execution ---
if abspath(PROGRAM_FILE) == @__FILE__
	run_cauchy_benchmark()
end
