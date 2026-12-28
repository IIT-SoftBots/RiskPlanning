using DrWatson
@quickactivate "RiskPlanning"

using DataFrames
using Dates
using JLD2
using JSON
using LinearAlgebra
using Random
using StaticArrays

using RiskPlanning

const PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const MUJOCO_RUNNER = joinpath(PROJECT_ROOT, "scripts", "mujoco", "mujoco_runner.py")

function path_length(path)
	length(path) < 2 && return 0.0
	return sum(norm(path[i] - path[i - 1]) for i in 2:length(path))
end

function wilson_interval(k::Integer, n::Integer; z::Real = 1.96)
	n <= 0 && return (NaN, NaN)
	phat = k / n
	denom = 1 + z^2 / n
	center = (phat + z^2 / (2n)) / denom
	margin = z / denom * sqrt(phat * (1 - phat) / n + z^2 / (4n^2))
	return (max(0.0, center - margin), min(1.0, center + margin))
end

function explicit_h3_realizations(
	spec::ScenarioSpec{N,T},
	h3_seeds;
	max_attempts::Integer = 10_000,
	h3_sampling_mode = :joint_valid,
) where {N,T}
	realizations = H3Realization{N,T}[]
	for (index, seed) in enumerate(h3_seeds)
		realization = only(sample_h3_realizations(
			spec;
			seed = seed,
			n_rollouts = 1,
			max_attempts = max_attempts,
			h3_sampling_mode = h3_sampling_mode,
		))
		push!(realizations, H3Realization{N,T}(index, realization.uncertain_centers))
	end
	return realizations
end

function bundle_with_explicit_h3(
	spec,
	solution,
	h3_realizations;
	heading_mode::AbstractString,
	h3_sampling_mode,
	heading_lookahead::Real,
	centerline_length::Real,
	max_tracking_error::Real,
)
	max_speed = 0.35
	base = build_mujoco_experiment_bundle(
		spec,
		solution;
		rollout_count = length(h3_realizations),
		physics_timestep = 0.002,
		control_timestep = 0.008,
		max_speed = max_speed,
		max_acceleration = 0.45,
		goal_tolerance = 0.10,
		max_tracking_error = max_tracking_error,
		max_simulation_time = max(30.0, centerline_length / max_speed + 10.0),
		heading_mode = heading_mode,
		heading_lookahead = heading_lookahead,
		obstacle_asset_mode = "realistic",
		seed = nothing,
	)

	return MujocoExperimentBundle(
		base.schema_version,
		base.name,
		base.workspace,
		base.physical_walls,
		base.robot_radius,
		base.robot_center_offset,
		base.start,
		base.goal_center,
		base.goal_radius,
		base.deterministic_obstacles,
		base.uncertain_obstacles,
		base.uncertainty_dist_type,
		base.robot_centerline,
		base.rollout_count,
		base.physics_timestep,
		base.control_timestep,
		base.max_speed,
		base.max_acceleration,
		base.goal_tolerance,
		base.max_tracking_error,
		base.max_simulation_time,
		base.initial_yaw,
		base.heading_mode,
		base.heading_lookahead,
		base.robot_model,
		base.obstacle_asset_mode,
		nothing,
		Symbol(h3_sampling_mode),
		h3_realizations,
	)
end

function run_mujoco(
	bundle_path::AbstractString,
	mjcf_path::AbstractString,
	summary_path::AbstractString;
	workers::Integer = 0,
)
	workers >= 0 || error("MuJoCo workers must be greater than or equal to zero.")
	command = String[
		"uv", "run", "--project", PROJECT_ROOT, "python", MUJOCO_RUNNER, bundle_path,
		"--xml-output", mjcf_path,
		"--evaluate", "--summary-output", summary_path,
		"--workers", string(workers),
	]
	wall_time = @elapsed run(Cmd(Cmd(command); dir = PROJECT_ROOT))
	return wall_time
end

function success_row(; scenario_seed, planner_seed, h3_seed_start, n_h3_seeds, heading_mode, h3_sampling_mode,
		planning_time, final_length, rd_approx, scenario_path, bundle_path, summary_path, summary,
		mujoco_wall_time)
	rollout_count = Int(summary["rollout_count"])
	uncertain_collision_count = Int(summary["uncertain_collision_count"])
	ci_low, ci_high = wilson_interval(uncertain_collision_count, rollout_count)
	return (
		ScenarioSeed = Int(scenario_seed),
		PlannerSeed = Int(planner_seed),
		H3SeedStart = Int(h3_seed_start),
		NH3Seeds = Int(n_h3_seeds),
		HeadingMode = String(heading_mode),
		H3SamplingMode = String(h3_sampling_mode),
		Status = :success,
		PlanningTime = Float64(planning_time),
		PathLength = Float64(final_length),
		RDApproxP = Float64(rd_approx),
		MujocoWallTime = Float64(mujoco_wall_time),
		WallTimePerH3Seed = Float64(mujoco_wall_time / max(1, n_h3_seeds)),
		MujocoRolloutCount = rollout_count,
		MujocoCollisionCount = uncertain_collision_count,
		MujocoCollisionRate = Float64(summary["uncertain_collision_rate"]),
		MujocoCILow = ci_low,
		MujocoCIHigh = ci_high,
		DeterministicCollisionRate = Float64(summary["deterministic_collision_rate"]),
		BoundaryCollisionRate = Float64(summary["boundary_collision_rate"]),
		TrackingFailureRate = Float64(summary["tracking_failure_count"] / max(1, rollout_count)),
		TimeoutRate = Float64(summary["timeout_count"] / max(1, rollout_count)),
		MeanTrackingError = Float64(summary["mean_tracking_error"]),
		MaxTrackingError = Float64(summary["max_tracking_error"]),
		MeanPathDeviationError = Float64(summary["mean_path_deviation_error"]),
		MaxPathDeviationError = Float64(summary["max_path_deviation_error"]),
		MeanExecutedPathLength = Float64(summary["mean_executed_path_length"]),
		RealtimeFactor = Float64(get(summary, "realtime_factor", NaN)),
		PhysicsStepsPerSecond = Float64(get(summary, "physics_steps_per_second", NaN)),
		MujocoWorkerCount = Int(get(summary, "worker_count", 1)),
		ScenarioPath = String(scenario_path),
		BundlePath = String(bundle_path),
		SummaryPath = String(summary_path),
	)
end

function failure_row(; scenario_seed, planner_seed, h3_seed_start, n_h3_seeds, heading_mode, h3_sampling_mode,
		status, planning_time = NaN, final_length = NaN, rd_approx = NaN,
		scenario_path = "", bundle_path = "", summary_path = "")
	return (
		ScenarioSeed = Int(scenario_seed),
		PlannerSeed = Int(planner_seed),
		H3SeedStart = Int(h3_seed_start),
		NH3Seeds = Int(n_h3_seeds),
		HeadingMode = String(heading_mode),
		H3SamplingMode = String(h3_sampling_mode),
		Status = Symbol(status),
		PlanningTime = Float64(planning_time),
		PathLength = Float64(final_length),
		RDApproxP = Float64(rd_approx),
		MujocoWallTime = NaN,
		WallTimePerH3Seed = NaN,
		MujocoRolloutCount = 0,
		MujocoCollisionCount = 0,
		MujocoCollisionRate = NaN,
		MujocoCILow = NaN,
		MujocoCIHigh = NaN,
		DeterministicCollisionRate = NaN,
		BoundaryCollisionRate = NaN,
		TrackingFailureRate = NaN,
		TimeoutRate = NaN,
		MeanTrackingError = NaN,
		MaxTrackingError = NaN,
		MeanPathDeviationError = NaN,
		MaxPathDeviationError = NaN,
		MeanExecutedPathLength = NaN,
		RealtimeFactor = NaN,
		PhysicsStepsPerSecond = NaN,
		MujocoWorkerCount = 0,
		ScenarioPath = String(scenario_path),
		BundlePath = String(bundle_path),
		SummaryPath = String(summary_path),
	)
end

function run_mujoco_rd_probability_benchmark(;
	scenario_seeds = 1:2,
	planner_seed::Integer = 12345,
	h3_seed_start::Integer = 20_000,
	n_h3_seeds::Integer = 10,
	heading_modes = ("path_tangent",),
	h3_sampling_modes = (:joint_valid, :independent_valid, :independent_allow_outside),
	heading_lookahead::Real = 0.2,
	n_deterministic::Integer = 15,
	n_uncertain::Integer = 8,
	workspace = AxisAlignedBox(SVector(0.0, 0.0), SVector(10.0, 8.0)),
	uncertain_radius_range = (0.1, 0.45),
	uncertainty_std_range = (0.03, 0.17),
	uncertain_candidate_count::Integer = 96,
	uncertain_dispersion_uncertainty_weight::Real = 0.5,
	tracking_margin::Real = 0.01,
	mujoco_max_tracking_error::Real = 1.0e6,
	planner_samples::Integer = 10_000,
	planner_max_neighbors::Integer = -1,
	planner_max_time::Real = 10.0,
	mujoco_workers::Integer = 0,
	output_filename::AbstractString = "benchmark9_mujoco_rd_probability.jld2",
	artifact_root::AbstractString = datadir("mujoco", "benchmarks", "benchmark9"),
	max_h3_sampling_attempts::Integer = 10_000,
)
	n_h3_seeds > 0 || error("n_h3_seeds must be positive.")
	mujoco_workers >= 0 || error("mujoco_workers must be greater than or equal to zero.")
	results = []
	mkpath(artifact_root)

	params = Dict(
		"scenario_seeds" => collect(scenario_seeds),
		"planner_seed" => planner_seed,
		"h3_seed_start" => h3_seed_start,
		"n_h3_seeds" => n_h3_seeds,
		"heading_modes" => collect(heading_modes),
		"h3_sampling_modes" => String.(collect(h3_sampling_modes)),
		"heading_lookahead" => heading_lookahead,
		"n_deterministic" => n_deterministic,
		"n_uncertain" => n_uncertain,
		"tracking_margin" => tracking_margin,
		"mujoco_max_tracking_error" => mujoco_max_tracking_error,
		"planner_samples" => planner_samples,
		"planner_max_neighbors" => planner_max_neighbors,
		"planner_max_time" => planner_max_time,
		"mujoco_workers" => mujoco_workers,
		"created_at" => string(now()),
	)

	@info "Starting MuJoCo RD probability benchmark" scenario_seeds = collect(scenario_seeds) planner_seed n_h3_seeds heading_modes h3_sampling_modes mujoco_workers

	for scenario_seed in scenario_seeds
		@info "Generating scenario" scenario_seed n_deterministic n_uncertain
		spec = generate_seeded_scenario_spec(
			scenario_seed;
			workspace = workspace,
			n_deterministic = n_deterministic,
			n_uncertain = n_uncertain,
			uncertain_radius_range = uncertain_radius_range,
			uncertainty_std_range = uncertainty_std_range,
			uncertain_candidate_count = uncertain_candidate_count,
			uncertain_dispersion_uncertainty_weight = uncertain_dispersion_uncertainty_weight,
			tracking_margin = tracking_margin,
		)
		scenario_dir = joinpath(artifact_root, spec.name)
		mkpath(scenario_dir)
		scenario_path = joinpath(scenario_dir, "scenario.toml")
		write_scenario_spec(scenario_path, spec)

		Random.seed!(planner_seed)
		problem = build_planning_problem(spec, HybridMode(0.3, 1.0e-8))
		planner = RRTStar(
			n_samples = planner_samples,
			search_radius_factor = 0.6,
			cost_steer_threshold = 0.2,
			sampler = UniformSampler(goal_bias = 0.02),
			max_neighbors = planner_max_neighbors,
			max_time = planner_max_time,
			convergence_log_frequency = -1,
		)
		planning_wall_time = @elapsed solution = plan!(planner, problem)

		if !is_successful(solution) || length(solution.path) < 2
			@warn "Planning failed; skipping MuJoCo evaluation" scenario_seed status = solution.status
			for h3_sampling_mode in h3_sampling_modes
				for heading_mode in heading_modes
					push!(results, failure_row(
						scenario_seed = scenario_seed,
						planner_seed = planner_seed,
						h3_seed_start = h3_seed_start,
						n_h3_seeds = n_h3_seeds,
						heading_mode = heading_mode,
						h3_sampling_mode = h3_sampling_mode,
						status = solution.status,
						planning_time = planning_wall_time,
						scenario_path = scenario_path,
					))
				end
			end
			continue
		end

		final_length = path_length(solution.path)
		pure_prob_cost = RDProb(problem.bvp.cost.obstacles)
		rd_approx = evaluate_path_cost(solution.path, pure_prob_cost)
		h3_seeds = h3_seed_start:(h3_seed_start + n_h3_seeds - 1)
		for h3_sampling_mode in h3_sampling_modes
			@info "Sampling explicit H3 realizations" scenario_seed n_h3_seeds h3_sampling_mode
			h3_realizations = explicit_h3_realizations(
				spec,
				h3_seeds;
				max_attempts = max_h3_sampling_attempts,
				h3_sampling_mode = h3_sampling_mode,
			)

			for heading_mode in heading_modes
				heading_dir = joinpath(scenario_dir, string(h3_sampling_mode), heading_mode)
				mkpath(heading_dir)
				bundle_path = joinpath(heading_dir, "bundle.json")
				mjcf_path = joinpath(heading_dir, "scene.mjcf")
				summary_path = joinpath(heading_dir, "summary.json")
				bundle = bundle_with_explicit_h3(
					spec,
					solution,
					h3_realizations;
					heading_mode = heading_mode,
					h3_sampling_mode = h3_sampling_mode,
					heading_lookahead = heading_lookahead,
					centerline_length = final_length,
					max_tracking_error = mujoco_max_tracking_error,
				)
				write_mujoco_experiment_bundle(bundle_path, bundle)

				@info "Running MuJoCo validation" scenario_seed heading_mode h3_sampling_mode n_h3_seeds
				try
					mujoco_wall_time = run_mujoco(
						bundle_path,
						mjcf_path,
						summary_path;
						workers = mujoco_workers,
					)
					summary = JSON.parsefile(summary_path)
					push!(results, success_row(
						scenario_seed = scenario_seed,
						planner_seed = planner_seed,
						h3_seed_start = h3_seed_start,
						n_h3_seeds = n_h3_seeds,
						heading_mode = heading_mode,
						h3_sampling_mode = h3_sampling_mode,
						planning_time = planning_wall_time,
						final_length = final_length,
						rd_approx = rd_approx,
						scenario_path = scenario_path,
						bundle_path = bundle_path,
						summary_path = summary_path,
						summary = summary,
						mujoco_wall_time = mujoco_wall_time,
					))
				catch err
					err isa InterruptException && rethrow()
					@warn "MuJoCo validation failed" scenario_seed heading_mode h3_sampling_mode exception = (err, catch_backtrace())
					push!(results, failure_row(
						scenario_seed = scenario_seed,
						planner_seed = planner_seed,
						h3_seed_start = h3_seed_start,
						n_h3_seeds = n_h3_seeds,
						heading_mode = heading_mode,
						h3_sampling_mode = h3_sampling_mode,
						status = :mujoco_failed,
						planning_time = planning_wall_time,
						final_length = final_length,
						rd_approx = rd_approx,
						scenario_path = scenario_path,
						bundle_path = bundle_path,
						summary_path = summary_path,
					))
				end
			end
		end

		GC.gc()
	end

	results_df = DataFrame(results)
	output_path = datadir("benchmarks", output_filename)
	wsave(output_path, Dict("results" => results_df, "params" => params))
	@info "Benchmark complete" output_path rows = nrow(results_df)
	return results_df
end

function load_mujoco_benchmark_analysis()
	if !isdefined(@__MODULE__, :save_mujoco_rd_probability_plots)
		include(joinpath(PROJECT_ROOT, "scripts", "analysis_b9_mujoco_rd_probability.jl"))
	end
	return nothing
end

function save_mujoco_rd_probability_benchmark_plots(; kwargs...)
	load_mujoco_benchmark_analysis()
	return Base.invokelatest(save_mujoco_rd_probability_plots; kwargs...)
end

function add_geometric_h3_to_mujoco_benchmark_results(; kwargs...)
	load_mujoco_benchmark_analysis()
	return Base.invokelatest(add_geometric_h3_to_mujoco_results; kwargs...)
end

if abspath(PROGRAM_FILE) == @__FILE__
	run_mujoco_rd_probability_benchmark(
		scenario_seeds = 1:50,
		planner_seed = 12345,
		h3_seed_start = 20_000,
		n_h3_seeds = 500,
		heading_modes = ("path_tangent",),
		h3_sampling_modes = (:joint_valid, :independent_valid, :independent_allow_outside),
	)
	add_geometric_h3_to_mujoco_benchmark_results(n_geometric_h3_samples = 1000)
	save_mujoco_rd_probability_benchmark_plots(
		input_filename = "benchmark9_mujoco_rd_probability_with_geometric_h3.jld2",
	)
end
