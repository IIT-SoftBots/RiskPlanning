using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Printf
using OhMyThreads: tmap

"""
    run_lshape_radius_benchmark(; ...)

Measures the accuracy of the Risk Density approximation against the composite 
Monte Carlo simulation (H2 and H3) as a function of the decomposition `ball_radius`.
"""
function run_lshape_radius_benchmark(;
    n_runs::Int = 10,
    n_samples::Int = 7000,
    n_mc_samples::Int = 10000,
    max_step::Float64 = 0.3,
    lambda::Float64 = 1e-9,
    
    # The main independent variable
    ball_radii = [0.035, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2],
    
    max_tasks::Int = Threads.nthreads(),
    output_filename = "benchmark8_lshape_radius.jld2"
)
    results_list = []
    @info "--- Starting L-Shape Radius Benchmark ---"
    @info "Radii to test: $ball_radii | Runs per radius: $n_runs"

    for r in ball_radii
        @info "Running for ball_radius = $r..."
        
        radius_results = tmap(1:n_runs; scheduler=:dynamic, ntasks=max_tasks) do run_id
            Random.seed!(hash((:LShapeRadius, r, run_id)))
            
            # 1. Generate the scenario
            problem, composite_data = get_lshape_decomposition_scenario(
                ball_radius = r,
                mode = HybridMode(max_step, lambda)
            )
            
            # Pure RDProb cost function for analytical evaluation & Independent MC
            pure_prob_cost = RDProb(problem.bvp.cost.obstacles)
            n_decomposed_balls = length(pure_prob_cost.obstacles)
            
            # 2. Configure the Planner
            planner = RRTStar(
                n_samples = n_samples,
                search_radius_factor = 0.5,
                cost_steer_threshold = 0.2,
                sampler = UniformSampler(goal_bias=0.01),
                propagate_cost = true,
                max_time = 30.0
            )
            
            # 3. Plan
            # If this benchmark is rerun: use make_growing_kdtree_finder, now the default of the planners, for all of them.
            sol = plan!(planner, problem, make_ntree_finder)
            
            # 4. Evaluate & Validate
            if is_successful(sol)
                # Analytical Approximation
                rd_approx = evaluate_path_cost(sol.path, pure_prob_cost)
                
                # Rigid Body / Composite MC (Ground Truth for the shape)
                comp_mc = run_composite_mc_validation(sol, composite_data; n_samples=n_mc_samples)
                
                # Independent MC (Assumes balls move randomly independently)
                indep_mc = run_monte_carlo_validation(sol, pure_prob_cost; n_samples=n_mc_samples)
            else
                rd_approx = Inf
                comp_mc = (h2 = 1.0, h3 = 1.0)
                indep_mc = (h2 = 1.0, h3 = 1.0)
            end
            
            return (
                BallRadius = r,
                NumBalls = n_decomposed_balls,
                RunID = run_id,
                Status = sol.status,
                PlanningTime = sol.planning_time,
                FinalLength = sol.euclidean_length,
                RD_Approx = rd_approx,
                Comp_MC_H2 = comp_mc.h2,
                Comp_MC_H3 = comp_mc.h3,
                Indep_MC_H2 = indep_mc.h2,
                Indep_MC_H3 = indep_mc.h3
            )
        end
        
        append!(results_list, radius_results)
        GC.gc() # Keep memory clean between radius steps
    end
    
    # --- Finalize and Save ---
    results_df = DataFrame(results_list)
    output_path = datadir("benchmarks", output_filename)
    wsave(output_path, Dict("results" => results_df))
    
    @info "Benchmark complete. Results saved to $output_path"
    return results_df
end

# --- Execution ---
if abspath(PROGRAM_FILE) == @__FILE__
	run_lshape_radius_benchmark()
end
