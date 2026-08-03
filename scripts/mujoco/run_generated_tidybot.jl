"""
Seeded end-to-end TidyBot validation pipeline.

This script generates and persists a nominal physical room, derives its
robot-center configuration space, plans with hybrid RD-RRT* using a very small
Euclidean regularizer, and exports the unchanged nominal geometry to MuJoCo for
static H3 rollouts.
"""

using DrWatson
@quickactivate "RiskPlanning"

using GLMakie
using Random
using StaticArrays

using RiskPlanning

PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
MUJOCO_RUNNER = joinpath(PROJECT_ROOT, "scripts", "mujoco", "mujoco_runner.py")

"""
	run_generated_tidybot(; scenario_seed=42, planner_seed=1042,
		h3_seed=2042, n_deterministic=2, n_uncertain=3,
		workspace=AxisAlignedBox(SVector(0.0, 0.0), SVector(10.0, 8.0)),
		uncertain_radius_range=(0.10, 0.45), uncertainty_std_range=(0.03, 0.70),
		uncertain_candidate_count=96,
		align_heading_with_path=false, heading_lookahead=0.2,
		tracking_margin=0.01, mujoco_max_tracking_error=1.0e6,
		rollout_count=10, view=true, view_fps=50, view_speed=2,
		view_overlay=true, keep_viewer_open_on_done=true,
		save_screenshots=false, screenshot_times=(0.0, 0.33, 0.67, 1.0),
		screenshot_camera_mode="angled", screenshot_camera_height_scale=1.8)

Generate one reproducible nominal scenario, plan in its inflated robot-center
configuration space with `HybridMode(0.3, 1e-8)`, and evaluate the same nominal
world in MuJoCo. Scenario, planner, and H3 seeds are intentionally independent.
"""
function run_generated_tidybot(
	;
	scenario_seed::Integer = 42,
	planner_seed::Integer = 1042,
	h3_seed::Integer = 2042,
	n_deterministic::Integer = 2,
	n_uncertain::Integer = 3,
	workspace = AxisAlignedBox(SVector(0.0, 0.0), SVector(10.0, 8.0)),
	uncertain_radius_range = (0.1, 0.45),
	uncertainty_std_range = (0.03, 0.17),
	uncertain_candidate_count::Integer = 96,
	uncertain_dispersion_uncertainty_weight::Real = 0.5,
	tracking_margin::Real = 0.01,
	mujoco_max_tracking_error::Real = 1.0e6,
	rollout_count::Integer = 10,
	planner_samples::Integer = 10000,
	planner_max_neighbors::Integer = -1,
	planner_max_time::Real = 10.0,
	project_root,
	mujoco_runner,
	plot_plan::Bool = true,
	show_plan_plot::Bool = true,
	plan_plot_filename::AbstractString = "plan.png",
	align_heading_with_path::Bool = false,
	heading_lookahead::Real = 0.2,
	view::Bool = true,
	view_fps::Real = 50.0,
	view_speed::Real = 2.0,
	view_overlay::Bool = true,
	overlay_update_stride::Integer = 5,
	max_overlay_geoms::Integer = 512,
	keep_viewer_open_on_done::Bool = true,
	save_screenshots::Bool = false,
	screenshot_times = (0.0, 0.33, 0.67, 1.0),
	screenshot_realization::Integer = 0,
	screenshot_width::Integer = 1600,
	screenshot_height::Integer = 1000,
	screenshot_camera_mode::AbstractString = "angled",
	screenshot_camera_height_scale::Real = 1.8,
	screenshot_camera_x_offset_scale::Real = 0.0,
	screenshot_camera_y_offset_scale::Real = 0.0,
	screenshot_dirname::AbstractString = "screenshots",
)
	spec = generate_seeded_scenario_spec(
		scenario_seed;
		workspace = workspace,
		n_deterministic = n_deterministic,
		n_uncertain = n_uncertain,
		uncertain_radius_range = uncertain_radius_range,
		uncertainty_std_range = uncertainty_std_range,
		uncertain_candidate_count = uncertain_candidate_count,
		uncertain_dispersion_uncertainty_weight = uncertain_dispersion_uncertainty_weight,
		tracking_margin = tracking_margin
	)
	scenario_dir = joinpath(project_root, "data", "mujoco", "scenarios", "generated")
	run_dir = joinpath(project_root, "data", "mujoco", "runs", spec.name)
	scenario_path = joinpath(scenario_dir, "$(spec.name).toml")
	write_scenario_spec(scenario_path, spec)

	Random.seed!(planner_seed)
	problem = build_planning_problem(spec, HybridMode(0.3, 1.0e-8))
	solution = plan!(
		RRTStar(
			n_samples = planner_samples,
			search_radius_factor = 0.6,
			cost_steer_threshold = 0.2,
			sampler = UniformSampler(goal_bias = 0.02),
			max_neighbors = planner_max_neighbors,
			max_time = planner_max_time,
			convergence_log_frequency = -1,
		),
		problem,
	)
	is_successful(solution) || error("Generated scenario plan failed with status $(solution.status).")
	length(solution.path) > 1 || error("Generated centerline needs at least two waypoints.")

	centerline_length = sum(
		hypot(current[1] - previous[1], current[2] - previous[2])
		for (previous, current) in zip(solution.path, Iterators.drop(solution.path, 1))
	)
	max_speed = 0.35
	bundle = build_mujoco_experiment_bundle(
		spec,
		solution;
		rollout_count = rollout_count,
		physics_timestep = 0.002,
		control_timestep = 0.008,
		max_speed = max_speed,
		max_acceleration = 0.45,
		goal_tolerance = 0.10,
		max_tracking_error = mujoco_max_tracking_error,
		max_simulation_time = max(30.0, centerline_length / max_speed + 10.0),
		heading_mode = align_heading_with_path ? "path_tangent" : "fixed",
		heading_lookahead = heading_lookahead,
		obstacle_asset_mode = "realistic",
		seed = h3_seed,
	)

	mkpath(run_dir)
	bundle_path = joinpath(run_dir, "bundle.json")
	mjcf_path = joinpath(run_dir, "scene.mjcf")
	summary_path = joinpath(run_dir, "summary.json")
	plan_plot_path = joinpath(run_dir, plan_plot_filename)
	screenshot_dir = joinpath(run_dir, screenshot_dirname)
	write_mujoco_experiment_bundle(bundle_path, bundle)
	if plot_plan
		fig = plot_solution(problem, solution; graph_edge_alpha = 1.0, fontsize = 35, show_graph = true)
		save(plan_plot_path, fig)
		if show_plan_plot
			display(fig)
		end
	end

	evaluate_command = String[
		"uv", "run", "--project", project_root, "python", mujoco_runner, bundle_path,
		"--xml-output", mjcf_path,
		"--evaluate", "--summary-output", summary_path,
	]
	run(Cmd(Cmd(evaluate_command); dir = project_root))

	if save_screenshots
		screenshot_command = String[
			"uv", "run", "--project", project_root, "python", mujoco_runner, bundle_path,
			"--xml-output", mjcf_path,
			"--screenshot-times", join(string.(screenshot_times), ","),
			"--screenshot-dir", screenshot_dir,
			"--screenshot-realization", string(screenshot_realization),
			"--screenshot-width", string(screenshot_width),
			"--screenshot-height", string(screenshot_height),
			"--screenshot-camera-mode", screenshot_camera_mode,
			"--screenshot-camera-height-scale", string(screenshot_camera_height_scale),
			"--screenshot-camera-x-offset-scale", string(screenshot_camera_x_offset_scale),
			"--screenshot-camera-y-offset-scale", string(screenshot_camera_y_offset_scale),
		]
		run(Cmd(Cmd(screenshot_command); dir = project_root))
	end

	if view
		view_command = String[
			"uv", "run", "--project", project_root, "python", mujoco_runner, bundle_path,
			"--xml-output", mjcf_path,
			"--view", "--view-realization", "0",
			"--view-fps", string(view_fps),
			"--view-speed", string(view_speed),
			"--overlay-update-stride", string(overlay_update_stride),
			"--max-overlay-geoms", string(max_overlay_geoms),
		]
		view_overlay || push!(view_command, "--no-overlay")
		if keep_viewer_open_on_done
			push!(view_command, "--keep-viewer-open-on-done")
		else
			push!(view_command, "--close-viewer-on-done")
		end
		try
			run(Cmd(Cmd(view_command); dir = project_root))
		catch err
			err isa InterruptException && rethrow()
			@warn "MuJoCo viewer failed after evaluation succeeded" exception = (err, catch_backtrace()) command = view_command
		end
	end

	@info "Generated TidyBot scenario complete" name = spec.name scenario_seed planner_seed h3_seed centerline_length
	return (
		spec = spec,
		problem = problem,
		solution = solution,
		bundle = bundle,
		scenario_path = scenario_path,
		bundle_path = bundle_path,
		mjcf_path = mjcf_path,
		summary_path = summary_path,
		plan_plot_path = plan_plot_path,
		screenshot_dir = screenshot_dir,
	)
end

	generated_tidybot_run = run_generated_tidybot(
		scenario_seed = 26,
		planner_seed = 123451,
		h3_seed = 11911,
		n_deterministic = 15,
		n_uncertain = 8,
		rollout_count = 10,
		planner_samples = 10000,
		planner_max_neighbors = -1,
		planner_max_time = 10.0,
		project_root = PROJECT_ROOT,
		mujoco_runner = MUJOCO_RUNNER,
		align_heading_with_path = true,
		view = false,
		view_overlay = false,
		save_screenshots = true,
		screenshot_times = (0.0, 0.25, 0.5, 0.75, 1.0),
		screenshot_camera_mode = "angled",
		screenshot_camera_height_scale = 0.6,
		screenshot_camera_y_offset_scale = -0.3
	);
