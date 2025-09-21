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

All results are validated via Monte Carlo simulation and stored in a single DataFrame.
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
    severity_cases = [1, 2],
    
    # --- Planner Configuration ---
    sampler = UniformSampler(goal_bias=0.05),
    finder_factory = make_quadtree_finder,
    planner_defaults = Dict(
        :search_radius_factor => 0.4,
        :cost_steer_threshold => 0.3
    ),
    # --- Output ---
    output_filename = "benchmark1_baseline.jld2"
)
    # --- Initialization ---
    results_list = []

    #all_solutions = Dict()

    # Base problem for risk evaluations
    base_risk_problem = get_paper_scenario(cost_type=:RDProb, max_step=max_step)
    risk_cost_func = base_risk_problem.bvp.cost

    @info "--- Starting Paper Reproduction Benchmark ---"
    @info "Runs per setting: $n_runs | Planner Samples: $n_samples | MC Samples: $n_mc_samples"

    # --- 1. Run RD-RRT* (RDProb) ---
    @info "Running RD-RRT* with RDProb cost..."
    planner = RRTStar(n_samples=n_samples, sampler=sampler; planner_defaults...)
    
    # Unfortunately we must compute these serially cause else it fucks up the timings.
    prob_runs = map(1:n_runs) do i
        Random.seed!(hash((:RDProb, i)))
        plan!(planner, base_risk_problem, finder_factory)
    end

    for (i, sol) in enumerate(prob_runs)
        prob_h2, prob_h3 = if is_successful(sol)
            (mc_simulation_h2(sol.path, risk_cost_func, n_mc_samples),
             mc_simulation_h3(sol.path, risk_cost_func, n_mc_samples))
        else
            (1.0, 1.0)
        end
        push!(results_list, (:RDProb, 0.0, i, sol.status, sol.cost, sol.euclidean_length, sol.planning_time, prob_h2, prob_h3))
        #all_solutions[(:RDProb, 0.0, i)] = sol
    end


    # --- 2. Run RD-RRT* (RDRisk) ---
    for case in severity_cases
        @info "Running RD-RRT* with RDRisk cost (Severity Case $case)..."
        problem_risk = get_paper_scenario(cost_type=:RDRisk, sev_case=case, max_step=max_step)
        planner_risk = RRTStar(n_samples=n_samples, sampler=sampler; planner_defaults...)
        
        risk_runs = map(1:n_runs) do i
            Random.seed!(hash((:RDRisk, case, i)))
            plan!(planner_risk, problem_risk, finder_factory)
        end
        
        for (i, sol) in enumerate(risk_runs)
            prob_h2, prob_h3 = is_successful(sol) ? (mc_simulation_h2(sol.path, risk_cost_func, n_mc_samples), mc_simulation_h3(sol.path, risk_cost_func, n_mc_samples)) : (1.0, 1.0)
            push!(results_list, (:RDRisk, Float64(case), i, sol.status, sol.cost, sol.euclidean_length, sol.planning_time, prob_h2, prob_h3))
            #all_solutions[(:RDRisk, case, i)] = sol
        end
    end


    # --- 3. Run RD-RRT* (Hybrid) ---
    for λ in lambdas
        @info "Running RD-RRT* with Hybrid cost (λ = $(@sprintf("%.1e", λ)))..."
        problem_hybrid = get_paper_scenario(cost_type=:RDProbHybrid, lambda=λ, max_step=max_step)
        planner_hybrid = RRTStar(n_samples=n_samples, sampler=sampler; planner_defaults...)

        hybrid_runs = map(1:n_runs) do i
            Random.seed!(hash((:Hybrid, λ, i)))
            plan!(planner_hybrid, problem_hybrid, finder_factory)
        end

        for (i, sol) in enumerate(hybrid_runs)
            prob_h2, prob_h3 = is_successful(sol) ? (mc_simulation_h2(sol.path, risk_cost_func, n_mc_samples), mc_simulation_h3(sol.path, risk_cost_func, n_mc_samples)) : (1.0, 1.0)
            push!(results_list, (:Hybrid, λ, i, sol.status, sol.cost, sol.euclidean_length, sol.planning_time, prob_h2, prob_h3))
            #all_solutions[(:Hybrid, λ, i)] = sol
        end
    end


    # --- 4. Run Standard RRT* with Inflated Obstacles ---
    for χ in inflation_factors
        @info "Running RRT* with Inflated Obstacles (χ = $χ)..."
        inflated_obstacles = [
            Ball(obs.mean, obs.radius * χ)
            for obs in risk_cost_func.obstacles
        ]
        base_det_obstacles = base_risk_problem.checker.boxes
        geom_checker = CollisionChecker([base_det_obstacles; inflated_obstacles])
        geom_bvp = SteeringBVP(base_risk_problem.bvp.dynamics, EuclideanLength(), base_risk_problem.bvp.constraints)
        geom_problem = PlanningProblem(
            base_risk_problem.start, base_risk_problem.goal, base_risk_problem.workspace,
            geom_checker, geom_bvp
        )
        planner_geom = RRTStar(n_samples=n_samples, sampler=sampler; planner_defaults...)
        
        geom_runs = map(1:n_runs) do i
            Random.seed!(hash((:Inflated, χ, i)))
            plan!(planner_geom, geom_problem, finder_factory)
        end

        for (i, sol) in enumerate(geom_runs)
            prob_h2, prob_h3 = if is_successful(sol)
                (mc_simulation_h2(sol.path, risk_cost_func, n_mc_samples),
                 mc_simulation_h3(sol.path, risk_cost_func, n_mc_samples))
            else
                (1.0, 1.0) # Assign max probability on failure
            end
            push!(results_list, (:Inflated, χ, i, sol.status, sol.cost, sol.euclidean_length, sol.planning_time, prob_h2, prob_h3))
            #all_solutions[(:Inflated, χ, i)] = sol
        end
    end

    results_df = DataFrame(results_list, 
        [:PlannerVariant, :ParameterValue, :RunID, :Status, :FinalCost, 
         :FinalLength, :PlanningTime, :MC_Prob_H2, :MC_Prob_H3]
    )

    # --- Save Results ---
    output_path = datadir("benchmarks", output_filename)
    wsave(output_path, Dict("results" =>  results_df))#, "#all_solutions" => #all_solutions))
    @info "Benchmark complete. Results saved to $output_path"
    
    return results_df #all_solutions
end

##

run_paper_reproduction_benchmark()


results_path = datadir("benchmarks", "benchmark1_baseline.jld2")
data = wload(results_path)
df = data["results_df"]