using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Statistics
using OhMyThreads: tmap
using TimerOutputs
using StaticArrays

"""
    run_timing_breakdown_benchmark(; ...)

Benchmarks timing breakdown (high-level and kernel-level) for RDProb across
multiple scenarios and planner parameters. Times are normalized to percentages
of the main loop, and merged across runs using TimerOutputs.merge!.
"""
function run_timing_breakdown_benchmark(;
	# --- Experiment Configuration ---
	n_runs::Int = 100,
	n_samples_values = [5000, 10000],
	search_radius_factors = [0.1, 0.3, 0.7],
	cost_steer_thresholds = [0.01, 0.1, 0.2],
	max_tasks::Int = 10,
	run_batch_size::Int = max_tasks,
	instrument_runs::Int = n_runs,

	# --- Samplers ---
	sampler_factories = Dict(
		"Uniform" => () -> UniformSampler(goal_bias=0.05)
	),

	# --- Output ---
	output_filename::String = "benchmark7_timing_breakdown.jld2"
)
	# --- Scenarios ---
	scenarios = [
		(
			name = "Paper2D",
			dim = 2,
			finder_factory = make_ntree_finder,
			builder = () -> get_paper_scenario(cost_type=:RDProb)
		),
		(
			name = "Complex2D",
			dim = 2,
			finder_factory = make_ntree_finder,
			builder = () -> generate_complex_scenario(
				workspace = AxisAlignedBox(SVector(0.0, 0.0), SVector(15.0, 10.0)),
				n_unc = 10,
				cost_type = :RDProb
			)
		),
		(
			name = "Complex3D",
			dim = 3,
			finder_factory = make_ntree_finder,
			builder = () -> generate_complex_scenario(
				workspace = AxisAlignedBox(SVector(0.0, 0.0, 0.0), SVector(20.0, 15.0, 10.0)),
				n_boxes = 10,
				n_balls = 10,
				n_unc = 10,
				cost_type = :RDProb
			)
		)
	]


	results_rows = NamedTuple[]

	for scenario in scenarios
		for (sampler_name, sampler_factory) in sampler_factories
			for n_samples in n_samples_values
				for search_radius_factor in search_radius_factors
					for steer_threshold in cost_steer_thresholds
						@info "Timing benchmark: $(scenario.name) | sampler=$sampler_name | n_samples=$n_samples | r=$search_radius_factor | steer=$steer_threshold"

						instrument_limit = min(instrument_runs, n_runs)
						success_count = 0
						total_planning_time = 0.0
						has_timer = false
						merged = TimerOutput()

						for batch_start in 1:run_batch_size:n_runs
							batch_end = min(batch_start + run_batch_size - 1, n_runs)
							batch_ids = batch_start:batch_end

							# Extract only the metrics we need per run to avoid retaining
							# all full PlannerSolution objects in memory simultaneously.
							run_metrics = tmap(batch_ids; scheduler=:dynamic, ntasks=max_tasks) do run_id
								problem = scenario.builder()
								sampler = sampler_factory()
								planner = RRTStar(
									n_samples = n_samples,
									search_radius_factor = search_radius_factor,
									cost_steer_threshold = steer_threshold,
									sampler = sampler
								)
								do_instrument = run_id <= instrument_limit
								sol = plan!(planner, problem, scenario.finder_factory; instrument=do_instrument)
								return (
									success = is_successful(sol),
									planning_time = sol.planning_time,
									timer = sol.time_sections
								)
							end
						end

						for m in run_metrics
							success_count += m.success ? 1 : 0
							total_planning_time += m.planning_time
							m.timer === nothing && continue
							merge!(merged, m.timer)
							has_timer = true
						end

						run_metrics = nothing
						GC.gc()
					end

					mean_planning_time = total_planning_time / n_runs
					mean_planning_time <= 0 && (@warn "Non-positive planning time for $(scenario.name)"; continue)
					!has_timer && (@warn "No timers recorded for $(scenario.name)"; continue)

					excl = exclusive_map(merged)
					high_rollup = rollup_level(excl, 2)
					high_entries = rollup_percent(high_rollup, mean_planning_time)
					add_other_bucket!(high_entries)

					per_kernel, _ = kernel_rollup(merged)
					low_entries = kernel_percent(per_kernel, mean_planning_time)
					add_other_bucket!(low_entries)

					config_id = savename(
						Dict(
							:Scenario => scenario.name,
							:Sampler => sampler_name,
							:NSamples => n_samples,
							:SearchRadius => search_radius_factor,
							:SteerThreshold => steer_threshold
						);
						connector = "_",
						allowedtypes = (Real, String, Symbol)
					)

					for entry in high_entries
						push!(results_rows, (
							Scenario = scenario.name,
							Dim = scenario.dim,
							Sampler = sampler_name,
							NSamples = n_samples,
							SearchRadius = search_radius_factor,
							SteerThreshold = steer_threshold,
							GroupType = :high,
							Label = entry.Label,
							TimeNS = entry.TimeNS,
							Percent = entry.Percent,
							TotalPlanningTime = mean_planning_time,
							RunCount = n_runs,
							SuccessCount = success_count,
							ConfigID = config_id
						))
					end

					for entry in low_entries
						push!(results_rows, (
							Scenario = scenario.name,
							Dim = scenario.dim,
							Sampler = sampler_name,
							NSamples = n_samples,
							SearchRadius = search_radius_factor,
							SteerThreshold = steer_threshold,
							GroupType = :low,
							Label = entry.Label,
							TimeNS = entry.TimeNS,
							Percent = entry.Percent,
							TotalPlanningTime = mean_planning_time,
							RunCount = n_runs,
							SuccessCount = success_count,
							ConfigID = config_id
						))
					end
				end
			end
		end
	end

	results_df = DataFrame(results_rows)
	params = Dict(
		"n_runs" => n_runs,
		"n_samples_values" => collect(n_samples_values),
		"search_radius_factors" => collect(search_radius_factors),
		"cost_steer_thresholds" => collect(cost_steer_thresholds),
		"samplers" => collect(keys(sampler_factories)),
		"max_tasks" => max_tasks,
		"run_batch_size" => run_batch_size,
		"instrument_runs" => instrument_runs
	)

	output_path = datadir("benchmarks", output_filename)
	wsave(output_path, Dict("results_df" => results_df, "params" => params))
	@info "Benchmark complete. Results saved to $output_path"
	return results_df
end

##

# --- Execution ---
run_timing_breakdown_benchmark()