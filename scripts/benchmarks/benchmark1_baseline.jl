using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Printf
using ThreadsX

"""
    run_paper_reproduction_benchmark(; ...)

Runs a comprehensive benchmark to reproduce and extend the core comparisons from the
RD-RRT* paper. It evaluates and compares the performance of:
1. RD-RRT* with the RDProb cost.
2. RD-RRT* with the RDRisk cost (for multiple severity cases).
3. RD-RRT* with the Hybrid cost (sweeping over lambda).
4. Standard RRT* with inflated obstacles (sweeping over the inflation factor χ).
5. CC-RRT* with a Euclidean cost (sweeping over the safety threshold δ).

All results are validated via Monte Carlo, and the RD-RRT* approximation is
calculated for all generated paths.
"""
function run_paper_reproduction_benchmark(;
    # --- General Configuration ---
    n_runs::Int = 100,
    n_samples::Int = 5000,
    n_mc_samples::Int = 10000,
    max_step::Float64 = 0.3,

    # --- Variant-Specific Parameters ---
    lambdas = 10. .^ range(-4, 0, length=10),
    inflation_factors = range(1.05, 3.0, 15),
    safety_thresholds = [0.01, 0.025, 0.05, 0.1, 0.15, 0.2], # δ values for CC-RRT*
    severity_cases = [1, 2],
    
    # --- Planner Configuration ---
    sampler_factory = () -> UniformSampler(goal_bias=0.05),
    finder_factory = make_quadtree_finder,
    planner_defaults = Dict(
        :search_radius_factor => 0.4,
        # cost_steer_threshold is for RD-RRT*, not used by others
        :cost_steer_threshold => 0.3 
    ),
    # --- Output ---
    output_filename = "benchmark1_baseline_extended.jld2"
)
    # --- Initialization ---
    results_list = []

    # Base problem to get the ground-truth uncertain obstacles and RD cost function
    base_rd_problem = get_paper_scenario(cost_type=:RDProb, max_step=max_step)
    validation_cost_func = base_rd_problem.bvp.cost

    @info "--- Starting Extended Paper Reproduction Benchmark ---"
    @info "Runs per setting: $n_runs | Planner Samples: $n_samples | MC Samples: $n_mc_samples"

    # --- Helper function for processing results ---
    function process_solution(sol, variant_name, param_value, run_id)
        mc_probs = run_monte_carlo_validation(sol, validation_cost_func; n_samples=n_mc_samples)
        rd_approx = is_successful(sol) ? evaluate_path_cost(sol.path, validation_cost_func) : Inf
        
        push!(results_list, (
            variant_name, param_value, run_id, sol.status, sol.cost, 
            sol.euclidean_length, sol.planning_time, mc_probs.h2, mc_probs.h3, rd_approx
        ))
    end

    # --- 1. Run RD-RRT* (RDProb) ---
    @info "Running RD-RRT* with RDProb cost..."
    planner_prob = RRTStar(n_samples=n_samples, sampler=sampler_factory(); planner_defaults...)
    prob_runs = map(1:n_runs) do i
        Random.seed!(hash((:RDProb, i)))
        plan!(planner_prob, base_rd_problem, finder_factory)
    end
    ThreadsX.foreach(enumerate(prob_runs)) do (i, sol)
        process_solution(sol, :RDProb, 0.0, i)
    end

    # --- 2. Run RD-RRT* (RDRisk) ---
    for case in severity_cases
        @info "Running RD-RRT* with RDRisk cost (Severity Case $case)..."
        problem_risk = get_paper_scenario(cost_type=:RDRisk, sev_case=case, max_step=max_step)
        planner_risk = RRTStar(n_samples=n_samples, sampler=sampler_factory(); planner_defaults...)
        risk_runs = map(1:n_runs) do i
            Random.seed!(hash((:RDRisk, case, i)))
            plan!(planner_risk, problem_risk, finder_factory)
        end
        ThreadsX.foreach(enumerate(risk_runs)) do (i, sol)
            process_solution(sol, :RDRisk, Float64(case), i)
        end
    end

    # --- 3. Run RD-RRT* (Hybrid) ---
    for λ in lambdas
        @info "Running RD-RRT* with Hybrid cost (λ = $(@sprintf("%.1e", λ)))..."
        problem_hybrid = get_paper_scenario(cost_type=:RDProbHybrid, lambda=λ, max_step=max_step)
        planner_hybrid = RRTStar(n_samples=n_samples, sampler=sampler_factory(); planner_defaults...)
        hybrid_runs = map(1:n_runs) do i
            Random.seed!(hash((:Hybrid, λ, i)))
            plan!(planner_hybrid, problem_hybrid, finder_factory)
        end
        ThreadsX.foreach(enumerate(hybrid_runs)) do (i, sol)
            process_solution(sol, :Hybrid, λ, i)
        end
    end

    # --- 4. Run Standard RRT* with Inflated Obstacles ---
    for χ in inflation_factors
        @info "Running RRT* with Inflated Obstacles (χ = $χ)..."
        inflated_obstacles = [Ball(obs.mean, obs.radius * χ) for obs in validation_cost_func.obstacles]
        geom_checker = CollisionChecker([base_rd_problem.checker.boxes; inflated_obstacles])
        geom_bvp = SteeringBVP(base_rd_problem.bvp.dynamics, EuclideanLength(), base_rd_problem.bvp.constraints)
        geom_problem = PlanningProblem(base_rd_problem.start, base_rd_problem.goal, base_rd_problem.workspace, geom_checker, geom_bvp)
        planner_geom = RRTStar(n_samples=n_samples, sampler=sampler_factory(); planner_defaults...)
        
        geom_runs = map(1:n_runs) do i
            Random.seed!(hash((:Inflated, χ, i)))
            plan!(planner_geom, geom_problem, finder_factory)
        end
        ThreadsX.foreach(enumerate(geom_runs)) do (i, sol)
            process_solution(sol, :Inflated, χ, i)
        end
    end

    # --- 5. NEW: Run CC-RRT* ---
    for δ in safety_thresholds
        @info "Running CC-RRT* with Safety Threshold (δ = $δ)..."
        cc_checker = ChanceConstraintChecker(base_rd_problem.checker, validation_cost_func.obstacles, δ)
        euclidean_bvp = SteeringBVP(base_rd_problem.bvp.dynamics, EuclideanLength(), base_rd_problem.bvp.constraints)
        problem_cc = PlanningProblem(base_rd_problem.start, base_rd_problem.goal, base_rd_problem.workspace, cc_checker, euclidean_bvp)
        planner_cc = CCRRTStar(n_samples=n_samples, sampler=sampler_factory(), search_radius_factor=planner_defaults[:search_radius_factor])

        cc_runs = map(1:n_runs) do i
            Random.seed!(hash((:CCRRT, δ, i)))
            plan!(planner_cc, problem_cc, finder_factory)
        end
        ThreadsX.foreach(enumerate(cc_runs)) do (i, sol)
            process_solution(sol, :CCRRT, δ, i)
        end
    end

    # --- Finalize and Save ---
    results_df = DataFrame(results_list, 
        [:PlannerVariant, :ParameterValue, :RunID, :Status, :FinalCost, 
         :FinalLength, :PlanningTime, :MC_Prob_H2, :MC_Prob_H3, :RD_Approx_Prob]
    )

    output_path = datadir("benchmarks", output_filename)
    wsave(output_path, Dict("results" => results_df))
    @info "Benchmark complete. Results saved to $output_path"
    
    return results_df
end

# --- Execution ---
run_paper_reproduction_benchmark()