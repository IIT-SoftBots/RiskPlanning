using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Statistics
using OhMyThreads: tmap
using TimerOutputs
using StaticArrays

"Compile every configuration in each timing mode, so that compilation is not measured."
function run_warmup(configs)
	for config in configs, instrument in (false, true, :kernels)
		planner = RRTStar(n_samples=200, cost_steer_threshold=config.steer_threshold, sampler=config.sampler_factory())
		plan!(planner, config.builder(), make_ntree_finder; instrument)
	end
	return nothing
end

"""
    run_timing_breakdown_benchmark(; ...)

Focused mini benchmark for timing breakdowns. Runs exactly 10 configurations:
- 8x Paper 2D combinations:
  sampler in {Uniform(goal=0.01), Dispersed(k=3, goal=0.01)}
  cost_steer_threshold in {0.1, 0.002}
  dist_type in {:gaussian, :cauchy}
- 1x Complex 3D default
- 1x Paper 3D default

Every run is done three times with the same seed: without timers for the planning
time, with the phases timed, and with the kernels timed. Timed sections are merged
across runs using TimerOutputs.merge!, freed from the measured cost of the timers,
and given as percentages of the planning time without timers. `instrument_runs`
limits the number of runs that are timed.

`max_tasks` runs at once slow each other down, so keep it at 1 for published times.
"""
function run_timing_breakdown_benchmark(;
	# --- Experiment configuration ---
	n_runs::Int = 100,
	n_samples::Int = 10000,
	search_radius_factor::Float64 = 0.3,
	max_tasks::Int = 1,
	run_batch_size::Int = max_tasks,
	instrument_runs::Int = n_runs,

	# --- Fixed default for non-Paper2D mini scenarios ---
	default_dist_type::Symbol = :gaussian,
	default_steer_threshold::Float64 = 0.1,
	cc_safety_threshold::Float64 = 0.1,

	# --- Complex3D generation defaults ---
	complex_workspace = AxisAlignedBox(SVector(0.0, 0.0, 0.0), SVector(10.0, 10.0, 10.0)),
	complex_n_boxes::Int = 25,
	complex_n_balls::Int = 25,
	complex_n_unc::Int = 25,

	# --- Output ---
	output_filename::String = "benchmark7_timing_breakdown.jld2"
)
	uniform_sampler_factory = () -> UniformSampler(goal_bias=0.01)
	dispersed_sampler_factory = () -> DispersedSampler(k=3, goal_bias=0.01)

	complex_seed = hash((:b7mini, :complex3d, default_dist_type))
	Random.seed!(complex_seed)
	complex3d_problem = generate_complex_scenario(
		workspace=complex_workspace,
		n_boxes=complex_n_boxes,
		n_balls=complex_n_balls,
		n_unc=complex_n_unc,
		mode=HybridMode(0.4, 1e-7),
		dist_type=default_dist_type
	)

	configs = NamedTuple[]
	for (sampler_name, sampler_factory) in [
		("Dispersed", dispersed_sampler_factory),
		("Uniform", uniform_sampler_factory)
	]
		# CCRRT* is evaluated only with Gaussian uncertainty.
		push!(configs, (
			scenario_name = "Paper2D",
			dim = 2,
			dist_type = :gaussian,
			sampler_name = sampler_name,
			sampler_factory = sampler_factory,
			planner_variant = "CCRRT*",
			steer_threshold = default_steer_threshold,
			builder = () -> make_cc_problem(
				get_paper_scenario(
					mode=HybridMode(0.3, 1e-7),
					dist_type=:gaussian
				),
				cc_safety_threshold
			)
		))

		# RD-RRT* with Gaussian.
		push!(configs, (
			scenario_name = "Paper2D",
			dim = 2,
			dist_type = :gaussian,
			sampler_name = sampler_name,
			sampler_factory = sampler_factory,
			planner_variant = "RD-RRT*",
			steer_threshold = default_steer_threshold,
			builder = () -> get_paper_scenario(
				mode=HybridMode(0.3, 1e-7),
				dist_type=:gaussian
			)
		))

		# Keep a matching RD-RRT* baseline with Cauchy for comparison.
		push!(configs, (
			scenario_name = "Paper2D",
			dim = 2,
			dist_type = :cauchy,
			sampler_name = sampler_name,
			sampler_factory = sampler_factory,
			planner_variant = "RD-RRT*",
			steer_threshold = default_steer_threshold,
			builder = () -> get_paper_scenario(
				mode=HybridMode(0.3, 1e-7),
				dist_type=:cauchy
			)
		))
	end

	push!(configs, (
		scenario_name = "Complex3D",
		dim = 3,
		dist_type = default_dist_type,
		sampler_name = "Uniform",
		sampler_factory = uniform_sampler_factory,
		planner_variant = "RD-RRT*",
		steer_threshold = default_steer_threshold,
		builder = () -> complex3d_problem
	))

	push!(configs, (
		scenario_name = "Paper3D",
		dim = 3,
		dist_type = default_dist_type,
		sampler_name = "Uniform",
		sampler_factory = uniform_sampler_factory,
		planner_variant = "RD-RRT*",
		steer_threshold = default_steer_threshold,
		builder = () -> get_simple_3d_scenario(
			mode=HybridMode(1.0, 1e-7),
			dist_type=default_dist_type
		)
	))

	length(configs) == 8 || error("Mini benchmark must contain exactly 8 configurations")

	results_rows = NamedTuple[]
	timer_cost = section_cost()
	run_warmup(configs)

	for (config_idx, config) in enumerate(configs)
		@info "Timing benchmark mini b7: $(config.scenario_name) | $(config.planner_variant) | dist=$(config.dist_type) | sampler=$(config.sampler_name) | n_samples=$n_samples | r=$search_radius_factor | steer=$(config.steer_threshold)"

		instrument_limit = min(instrument_runs, n_runs)
		success_count = 0
		total_planning_time = 0.0
		timed_planning_time = 0.0 # of the runs that are also instrumented
		phases = TimerOutput()
		kernels = TimerOutput()

		for batch_start in 1:run_batch_size:n_runs
			batch_end = min(batch_start + run_batch_size - 1, n_runs)
			batch_ids = batch_start:batch_end

			# Extract only needed metrics to avoid retaining full solutions.
			run_metrics = tmap(batch_ids; scheduler=:dynamic, ntasks=max_tasks) do run_id
				problem = config.builder()
				sampler = config.sampler_factory()
				planner = RRTStar(
					n_samples=n_samples,
					search_radius_factor=search_radius_factor,
					cost_steer_threshold=config.steer_threshold,
					sampler=sampler
				)
				# If this benchmark is rerun: use make_growing_kdtree_finder, now the default of the planners, for all of them.
				run_seeded(instrument) = (Random.seed!(run_id); plan!(planner, problem, make_ntree_finder; instrument))
				sol = run_seeded(false)
				do_instrument = run_id <= instrument_limit
				return (
					success=is_successful(sol),
					planning_time=sol.planning_time,
					phases=do_instrument ? run_seeded(true).time_sections : nothing,
					kernels=do_instrument ? run_seeded(:kernels).time_sections : nothing
				)
			end

			for m in run_metrics
				success_count += m.success ? 1 : 0
				total_planning_time += m.planning_time
				m.phases === nothing && continue
				timed_planning_time += m.planning_time
				merge!(phases, m.phases)
				merge!(kernels, m.kernels)
			end

			run_metrics = nothing
			GC.gc()
		end

		mean_planning_time = total_planning_time / n_runs
		total_planning_time <= 0 && (@warn "Non-positive planning time for $(config.scenario_name)"; continue)
		timed_planning_time <= 0 && (@warn "No timers recorded for $(config.scenario_name)"; continue)

		high_rollup = rollup_level(exclusive_map(phases; cost=timer_cost), 2)
		high_entries = rollup_percent(high_rollup, timed_planning_time)

		per_kernel, _ = kernel_rollup(kernels; cost=timer_cost)
		low_entries = kernel_percent(per_kernel, timed_planning_time)

		config_id = savename(
			Dict(
				:ConfigIndex => config_idx,
				:Scenario => config.scenario_name,
				:Planner => config.planner_variant,
				:Dist => config.dist_type,
				:Sampler => config.sampler_name,
				:NSamples => n_samples,
				:SearchRadius => search_radius_factor,
				:SteerThreshold => config.steer_threshold
			);
			connector="_",
			allowedtypes=(Real, String, Symbol)
		)

		config_label = "$(config.scenario_name) | $(config.planner_variant) | $(config.sampler_name) | dist=$(config.dist_type) | steer=$(config.steer_threshold)"

		for entry in high_entries
			push!(results_rows, (
				ConfigIndex=config_idx,
				ConfigLabel=config_label,
				Scenario=config.scenario_name,
				PlannerVariant=config.planner_variant,
				Dim=config.dim,
				DistType=config.dist_type,
				Sampler=config.sampler_name,
				NSamples=n_samples,
				SearchRadius=search_radius_factor,
				SteerThreshold=config.steer_threshold,
				GroupType=:high,
				Label=entry.Label,
				TimeNS=entry.TimeNS,
				Percent=entry.Percent,
				TotalPlanningTimeSum=total_planning_time,
				TotalPlanningTime=mean_planning_time,
				RunCount=n_runs,
				SuccessCount=success_count,
				ConfigID=config_id
			))
		end

		for entry in low_entries
			push!(results_rows, (
				ConfigIndex=config_idx,
				ConfigLabel=config_label,
				Scenario=config.scenario_name,
				PlannerVariant=config.planner_variant,
				Dim=config.dim,
				DistType=config.dist_type,
				Sampler=config.sampler_name,
				NSamples=n_samples,
				SearchRadius=search_radius_factor,
				SteerThreshold=config.steer_threshold,
				GroupType=:low,
				Label=entry.Label,
				TimeNS=entry.TimeNS,
				Percent=entry.Percent,
				TotalPlanningTimeSum=total_planning_time,
				TotalPlanningTime=mean_planning_time,
				RunCount=n_runs,
				SuccessCount=success_count,
				ConfigID=config_id
			))
		end
	end

	results_df = DataFrame(results_rows)
	params = Dict(
		"n_runs" => n_runs,
		"n_samples" => n_samples,
		"search_radius_factor" => search_radius_factor,
		"paper2d_steer_thresholds" => [0.1],
		"paper2d_samplers" => ["Dispersed(k=3,goal=0.01)", "Uniform(goal=0.01)"],
		"paper2d_dist_types" => ["gaussian (CCRRT*)", "gaussian (RD-RRT*)", "cauchy (RD-RRT*)"],
		"paper2d_planner_variants" => ["CCRRT*", "RD-RRT*"],
		"cc_safety_threshold" => cc_safety_threshold,
		"default_dist_type" => String(default_dist_type),
		"default_steer_threshold" => default_steer_threshold,
		"n_configs" => length(configs),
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
if abspath(PROGRAM_FILE) == @__FILE__
	run_timing_breakdown_benchmark()
end
