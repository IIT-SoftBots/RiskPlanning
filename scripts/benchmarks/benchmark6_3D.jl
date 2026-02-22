using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Printf
using JLD2
using StaticArrays
using Infiltrator
"""
    run_3d_benchmark(; ...)

Benchmarks 3D RD-RRT* (RDProb + optional Hybrid) on 3D scenarios.
Also includes a Euclidean RRT* baseline that treats uncertain obstacles as deterministic spheres.

Validation is always done against the RDProb uncertainty model for that scenario.
"""
function run_3d_benchmark(;
    n_runs::Int = 100,
    n_samples::Int = 10000,
    n_mc_samples::Int = 10000,
    max_step::Float64 = 1.0,

    # scenario selection
    include_complex::Bool = true,

    # for complex 3D scenario
    complex_workspace = AxisAlignedBox(SVector(0.0, 0.0, 0.0), SVector(10.0, 10.0, 10.0)),
    complex_n_boxes::Int = 25,
    complex_n_balls::Int = 25,
    complex_n_unc::Int = 25,

    dist_type::Symbol = :gaussian,

    # hybrid option
    run_hybrid::Bool = true,
    lambdas = 10.0 .^ range(-8, -3, length=10),

    # planner config
    sampler_factory = () -> UniformSampler(goal_bias=0.05),
    finder_factory = make_ntree_finder,   
    planner_defaults = Dict(
        :search_radius_factor => 0.7,
        :cost_steer_threshold => 0.2
    ),

    output_filename::String = "benchmark6_3d.jld2"
)
    @info "--- Benchmark 6: 3D RD-RRT* ---"
    @info "n_runs=$n_runs | n_samples=$n_samples | MC=$n_mc_samples | max_step=$max_step | dist_type=$dist_type"

    results = NamedTuple[]

    function derive_hybrid_problem_from_base(base_prob::PlanningProblem, λ::Float64)
        unc = base_prob.bvp.cost.obstacles
        b = base_prob.bvp.constraints.b
        bvp = HybridSteering(unc, Float64(λ), Float64(b))
        return PlanningProblem(base_prob.start, base_prob.goal, base_prob.workspace, base_prob.checker, bvp)
    end

    function process_solution(sol, validation_cost_func, scenario_name, variant::Symbol, param_value, run_id)
        mc_probs = run_monte_carlo_validation(sol, validation_cost_func; n_samples=n_mc_samples)
        rd_approx = is_successful(sol) ? evaluate_path_cost(sol.path, validation_cost_func) : Inf

        return (
            Scenario = scenario_name,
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

    # ---------- Build fixed scenarios (so all runs are comparable) ----------
    scenarios = Dict{String, PlanningProblem}()

    scenarios["Simple3D"] = get_simple_3d_scenario(cost_type=:RDProb, max_step=max_step, dist_type=dist_type)

    if include_complex
        # Important: fix seed so the "complex" scenario is stable
        Random.seed!(hash((:b6, :complex_scenario_seed, dist_type)))
        scenarios["Complex3D"] = generate_complex_scenario(
            workspace = complex_workspace,
            n_boxes=complex_n_boxes,
            n_balls=complex_n_balls,
            n_unc=complex_n_unc,
            cost_type=:RDProb,
            max_step=max_step,
            dist_type=dist_type
        )
    end

    # ---------- Main loops ----------
    for (scenario_name, base_prob) in scenarios
        @info "Scenario: $scenario_name"

        validation_cost_func = base_prob.bvp.cost

        # Hybrid
        if run_hybrid
            for λ in lambdas
                @info "  Variant: Hybrid (λ=$( @sprintf("%.1e", λ) ))"
                hyb_prob = derive_hybrid_problem_from_base(base_prob, λ)
                for run_id in 1:n_runs
                    @info "Run id: $run_id"
                    Random.seed!(hash((:b6, scenario_name, :Hybrid, λ, run_id)))
                    planner = RRTStar(n_samples=n_samples, sampler=sampler_factory(); planner_defaults...)
                    sol = plan!(planner, hyb_prob, finder_factory)
                    push!(results, process_solution(sol, validation_cost_func, scenario_name, :Hybrid, λ, run_id))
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
        "dist_type" => dist_type,
        "include_complex" => include_complex,
        "lambdas" => collect(lambdas),
        "finder" => "make_ntree_finder"
    )

    wsave(output_path, Dict("results" => df, "params" => params))
    @info "Saved benchmark to $output_path"
    return df
end

##

# --- Execution ---
run_3d_benchmark()
