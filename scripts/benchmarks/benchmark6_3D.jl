using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Printf
using JLD2
using StaticArrays

"""
    run_3d_benchmark(; ...)

Benchmarks 3D RD-RRT* (RDProb + optional Hybrid) on 3D scenarios.
Also includes a Euclidean RRT* baseline that treats uncertain obstacles as deterministic spheres.

Validation is always done against the RDProb uncertainty model for that scenario.
"""
function run_3d_benchmark(;
    n_runs::Int = 40,
    n_samples::Int = 12000,
    n_mc_samples::Int = 15000,
    max_step::Float64 = 1.0,

    # scenario selection
    include_complex::Bool = true,

    # for complex 3D scenario
    complex_workspace = AxisAlignedBox(SVector(0.0, 0.0, 0.0), SVector(20.0, 15.0, 10.0)),
    complex_n_boxes::Int = 10,
    complex_n_balls::Int = 10,
    complex_n_unc::Int = 10,

    # distribution type in 3D benchmark (Gaussian is safest if you compare to CC later)
    dist_type::Symbol = :gaussian,

    # hybrid option
    run_hybrid::Bool = true,
    lambdas = 10.0 .^ range(-8, -4, length=3),

    # planner config
    sampler_factory = () -> UniformSampler(goal_bias=0.05),
    finder_factory = make_kdtree_finder,   # stable default for 3D
    planner_defaults = Dict(
        :search_radius_factor => 0.4,
        :cost_steer_threshold => 0.5
    ),

    output_filename::String = "benchmark6_3d.jld2"
)
    @info "--- Benchmark 6: 3D RD-RRT* ---"
    @info "n_runs=$n_runs | n_samples=$n_samples | MC=$n_mc_samples | max_step=$max_step | dist_type=$dist_type"
    @info "finder_factory=$(string(nameof(typeof(finder_factory)))) (note: factory is a function)"

    results = NamedTuple[]

    # ---------- Helpers ----------
    function derive_euclidean_problem_from_base(base_prob::PlanningProblem)
        # base_prob.checker has deterministic obstacles only
        det_obs = vcat(base_prob.checker.boxes, base_prob.checker.balls)

        # add uncertain as deterministic spheres
        unc = base_prob.bvp.cost.obstacles
        extra_balls = [Ball(o.mean, o.radius) for o in unc]

        checker = CollisionChecker(vcat(det_obs, extra_balls))
        bvp = SteeringBVP(base_prob.bvp.dynamics, EuclideanLength(), base_prob.bvp.constraints)

        return PlanningProblem(base_prob.start, base_prob.goal, base_prob.workspace, checker, bvp)
    end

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
            complex_workspace;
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

        # RDProb
        @info "  Variant: RDProb"
        for run_id in 1:n_runs
            Random.seed!(hash((:b6, scenario_name, :RDProb, run_id)))
            planner = RRTStar(n_samples=n_samples, sampler=sampler_factory(); planner_defaults...)
            sol = plan!(planner, base_prob, finder_factory)
            push!(results, process_solution(sol, validation_cost_func, scenario_name, :RDProb, 0.0, run_id))
        end

        # Euclidean baseline
        @info "  Variant: Euclidean baseline"
        eucl_prob = derive_euclidean_problem_from_base(base_prob)
        for run_id in 1:n_runs
            Random.seed!(hash((:b6, scenario_name, :Euclidean, run_id)))
            planner = RRTStar(n_samples=n_samples, sampler=sampler_factory();
                search_radius_factor=planner_defaults[:search_radius_factor],
                cost_steer_threshold=Inf,   # irrelevant for Euclidean steering
                max_time=30.0
            )
            sol = plan!(planner, eucl_prob, finder_factory)
            push!(results, process_solution(sol, validation_cost_func, scenario_name, :Euclidean, 0.0, run_id))
        end

        # Hybrid
        if run_hybrid
            for λ in lambdas
                @info "  Variant: Hybrid (λ=$( @sprintf("%.1e", λ) ))"
                hyb_prob = derive_hybrid_problem_from_base(base_prob, λ)
                for run_id in 1:n_runs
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
        "finder" => "make_kdtree_finder"
    )

    wsave(output_path, Dict("results" => df, "params" => params))
    @info "Saved benchmark to $output_path"
    return df
end

# --- Execution ---
run_3d_benchmark()
