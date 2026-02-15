using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Statistics
using ThreadsX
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

	# --- Samplers ---
	sampler_factories = Dict(
		"Uniform" => () -> UniformSampler(goal_bias=0.05),
		"Dispersed" => () -> DispersedSampler(goal_bias=0.05)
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
			finder_factory = make_kdtree_finder,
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

						# Extract only the metrics we need per run to avoid retaining
						# all full PlannerSolution objects in memory simultaneously.
						run_metrics = ThreadsX.map(1:n_runs) do _
							problem = scenario.builder()
							sampler = sampler_factory()
							planner = RRTStar(
								n_samples = n_samples,
								search_radius_factor = search_radius_factor,
								cost_steer_threshold = steer_threshold,
								sampler = sampler
							)
							sol = plan!(planner, problem, scenario.finder_factory; instrument=true)
							# Extract only what we need, let the full solution be GC'd
							return (
								success = is_successful(sol),
								planning_time = sol.planning_time,
								timer = sol.time_sections
							)
						end

						success_count = count(m -> m.success, run_metrics)
						planning_times = [m.planning_time for m in run_metrics]
						mean_planning_time = mean(planning_times)
						mean_planning_time <= 0 && (@warn "Non-positive planning time for $(scenario.name)"; continue)

						# Iteratively merge TimerOutputs to avoid holding all n_runs
						# TimerOutput objects in memory after the metrics vector is
						# processed. Each timer is merged then dereferenced.
						merged = TimerOutput()
						for m in run_metrics
							m.timer === nothing && continue
							merge!(merged, m.timer)
						end
						# Release the run_metrics vector (timers included) for GC
						run_metrics = nothing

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
								RunCount = length(run_metrics),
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
								RunCount = length(run_metrics),
								SuccessCount = success_count,
								ConfigID = config_id
							))
						end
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
		"samplers" => collect(keys(sampler_factories))
	)

	output_path = datadir("benchmarks", output_filename)
	wsave(output_path, Dict("results_df" => results_df, "params" => params))
	@info "Benchmark complete. Results saved to $output_path"
	return results_df
end

# --- Execution ---
run_timing_breakdown_benchmark()
