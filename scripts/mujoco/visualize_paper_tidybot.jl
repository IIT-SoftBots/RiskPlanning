"""
VS Code / Julia REPL workflow for the uniformly scaled paper scenario with the
TidyBot MuJoCo model.

Open this file in VS Code, then use Ctrl+Enter to execute the setup and function
cells in the Julia REPL. Finally, execute the last cell to build, evaluate, and
open the MuJoCo viewer. Set `view = false` there for a headless replay.
"""

using DrWatson
@quickactivate "RiskPlanning"

# Setup
using GLMakie
using Random

using RiskPlanning

# Scenario constants
const TIDYBOT_RADIUS = 0.2838940391676091
const PAPER_ROBOT_RADIUS = 0.1
const PAPER_TIDYBOT_SCALE = TIDYBOT_RADIUS / PAPER_ROBOT_RADIUS
const PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const PAPER_TIDYBOT_SCENARIO = joinpath(PROJECT_ROOT, "data", "mujoco", "scenarios", "paper_default_tidybot.toml")
const MUJOCO_RUNNER = joinpath(PROJECT_ROOT, "scripts", "mujoco", "mujoco_runner.py")

# Build, evaluate, and view function
"""
    visualize_paper_tidybot(; paper_solution=nothing, seed=20260728, output_dir,
		align_heading_with_path=false, heading_lookahead=0.2,
		view=true, view_fps=50, view_speed=2, view_overlay=true,
		keep_viewer_open_on_done=true)

Scale and replay `paper_solution` when supplied. This is the exact solution
produced by `prova.jl` in the original paper coordinate frame. Otherwise, plan
the TidyBot-scale scenario with the same RRT* settings as `prova.jl`. Write the
replayable MuJoCo bundle, MJCF, and rollout summary to `output_dir`, and
optionally launch the viewer for the same seeded H3 realization.
"""
function visualize_paper_tidybot(
	;
	paper_solution = nothing,
	seed::Integer = 20_260_728,
	output_dir::AbstractString = joinpath(PROJECT_ROOT, "data", "mujoco", "runs", "paper_default_tidybot"),
	plot_plan::Bool = true,
	show_plan_plot::Bool = true,
	plan_plot_filename::AbstractString = "plan.png",
	align_heading_with_path::Bool = false,
	heading_lookahead::Real = 0.2,
	view::Bool = true,
	view_fps::Real = 50.0,
	view_speed::Real = 2.0,
	view_overlay::Bool = false,
	overlay_update_stride::Integer = 5,
	max_overlay_geoms::Integer = 512,
	keep_viewer_open_on_done::Bool = true,
)
	output_dir = isabspath(output_dir) ? output_dir : joinpath(PROJECT_ROOT, output_dir)
	spec = load_scenario_spec(PAPER_TIDYBOT_SCENARIO)
	spec.name == "paper_default_tidybot" || error("Expected the TidyBot paper scenario.")
	spec.robot_radius ≈ TIDYBOT_RADIUS || error("Unexpected TidyBot robot radius.")
	problem = build_planning_problem(spec, RDMode(0.3 * PAPER_TIDYBOT_SCALE))

	if isnothing(paper_solution)
		# This is the uniformly scaled equivalent of the active planner in prova.jl.
		Random.seed!(seed)
		paper_solution = plan!(
			RRTStar(
				n_samples = 10_000,
				search_radius_factor = 0.3 * PAPER_TIDYBOT_SCALE,
				cost_steer_threshold = 0.2,
				sampler = UniformSampler(goal_bias = 0.01),
				max_neighbors = -1,
				max_time = 10.0,
				convergence_log_frequency = -1,
			),
			problem,
		)
		centerline = copy(paper_solution.path)
		centerline_source = "scaled_scenario_plan"
	else
		# `prova.jl` plans in the original 8.5 m x 5 m paper frame.
		expected_start = spec.start / PAPER_TIDYBOT_SCALE
		isapprox(first(paper_solution.path), expected_start) || error(
			"paper_solution does not start at the original paper scenario start $(expected_start)."
		)
		centerline = [PAPER_TIDYBOT_SCALE * state for state in paper_solution.path]
		scaled_states = [PAPER_TIDYBOT_SCALE * state for state in paper_solution.states]
		paper_solution = PlannerSolution(
			paper_solution.status,
			centerline,
			paper_solution.cost * PAPER_TIDYBOT_SCALE,
			paper_solution.euclidean_length * PAPER_TIDYBOT_SCALE,
			paper_solution.tree,
			scaled_states,
			paper_solution.path_indices,
			paper_solution.costs_to_come,
			paper_solution.planning_time,
			paper_solution.time_sections,
			paper_solution.finder_name,
			paper_solution.first_solution_info,
			paper_solution.convergence_history,
		)
		centerline_source = "prova.jl_solution"
	end
	is_successful(paper_solution) || error("The TidyBot paper plan failed with status $(paper_solution.status).")
	length(centerline) > 1 || error("The TidyBot centerline needs at least two waypoints.")
	centerline_length = sum(
		hypot(current[1] - previous[1], current[2] - previous[2])
		for (previous, current) in zip(centerline, Iterators.drop(centerline, 1))
	)
	@info "Exporting MuJoCo centerline" source = centerline_source waypoint_count = length(centerline) centerline_length

	# Execution settings that represent distances are scaled as well. The
	# simulation horizon is derived from the actual path so the visualization is
	# not truncated merely because this is a larger physical scene.
	max_speed = 0.35
	bundle = build_mujoco_experiment_bundle(
		spec,
		paper_solution;
		rollout_count = 1,
		physics_timestep = 0.002,
		control_timestep = 0.008,
		max_speed = max_speed,
		max_acceleration = 0.35,
		goal_tolerance = 0.1 * PAPER_TIDYBOT_SCALE,
		max_tracking_error = 0.5 * PAPER_TIDYBOT_SCALE,
		max_simulation_time = max(30.0, centerline_length / max_speed + 10.0),
		heading_mode = align_heading_with_path ? "path_tangent" : "fixed",
		heading_lookahead = heading_lookahead,
		obstacle_asset_mode = "realistic",
		robot_centerline = centerline,
		seed = seed,
	)

	mkpath(output_dir)
	bundle_path = joinpath(output_dir, "bundle.json")
	mjcf_path = joinpath(output_dir, "scene.mjcf")
	summary_path = joinpath(output_dir, "summary.json")
	plan_plot_path = joinpath(output_dir, plan_plot_filename)
	write_mujoco_experiment_bundle(bundle_path, bundle)
	if plot_plan
		fig = plot_solution(problem, paper_solution; graph_edge_alpha = 1.0, fontsize = 35, show_graph = true)
		save(plan_plot_path, fig)
		if show_plan_plot
			GLMakie.activate!()
			display(GLMakie.Screen(), fig)
		end
	end

	evaluate_command = String[
		"uv", "run", "--project", PROJECT_ROOT, "python", MUJOCO_RUNNER, bundle_path,
		"--xml-output", mjcf_path,
		"--evaluate", "--summary-output", summary_path,
	]
	run(Cmd(Cmd(evaluate_command); dir = PROJECT_ROOT))

	if view
		view_command = String[
			"uv", "run", "--project", PROJECT_ROOT, "python", MUJOCO_RUNNER, bundle_path,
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
			run(Cmd(Cmd(view_command); dir = PROJECT_ROOT))
		catch err
			err isa InterruptException && rethrow()
			@warn "MuJoCo viewer failed after evaluation succeeded" exception = (err, catch_backtrace()) command = view_command
		end
	end

	return (
		spec = spec,
		solution = paper_solution,
		centerline_source = centerline_source,
		bundle = bundle,
		bundle_path = bundle_path,
		mjcf_path = mjcf_path,
		summary_path = summary_path,
		plan_plot_path = plan_plot_path,
	)
end
##
# Execute this cell in the VS Code Julia REPL
paper_solution_for_mujoco = @isdefined(solution) ? solution : nothing
paper_tidybot_run = visualize_paper_tidybot(
	paper_solution = paper_solution_for_mujoco,
	output_dir = joinpath("data", "mujoco", "runs", "paper_default_tidybot"),
	view = true,
)
