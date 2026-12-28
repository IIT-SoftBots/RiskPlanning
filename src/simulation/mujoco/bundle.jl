# One validation experiment: scenario, path, and settings of the rollouts.

"""
    MujocoExperimentBundle{N,T}

A serializable description of a MuJoCo validation experiment. Geometry remains
nominal and in physical-world coordinates; `robot_centerline` is the planned
trajectory expressed at the physical center of the finite-radius robot.
"""
struct MujocoExperimentBundle{N,T}
	schema_version::Int
	name::String
	workspace::AxisAlignedBox{N,T}
	physical_walls::Bool
	robot_radius::T
	robot_center_offset::SVector{N,T}
	start::SVector{N,T}
	goal_center::SVector{N,T}
	goal_radius::T
	deterministic_obstacles::Vector{Scenarios.NominalObstacleSpec{N,T}}
	uncertain_obstacles::Vector{Scenarios.UncertainObstacleSpec{N,T}}
	uncertainty_dist_type::Symbol
	robot_centerline::Vector{SVector{N,T}}
	rollout_count::Int
	physics_timestep::T
	control_timestep::T
	max_speed::T
	max_acceleration::T
	goal_tolerance::T
	max_tracking_error::T
	max_simulation_time::T
	initial_yaw::T
	heading_mode::String
	heading_lookahead::T
	robot_model::String
	obstacle_asset_mode::String
	seed::Union{Nothing,Int}
	h3_sampling_mode::Symbol
	h3_realizations::Vector{H3Realization{N,T}}
end

"Settings that the runner could not use are refused here."
function _check_rollout_options(;
	rollout_count, physics_timestep, control_timestep, max_speed, max_acceleration, goal_tolerance, max_tracking_error,
	max_simulation_time, heading_mode, heading_lookahead, robot_model, obstacle_asset_mode,
)
	rollout_count > 0 || error("rollout_count must be positive.")
	physics_timestep > 0 || error("physics_timestep must be positive.")
	control_timestep > 0 || error("control_timestep must be positive.")
	control_timestep >= physics_timestep || error("control_timestep must be greater than or equal to physics_timestep.")
	max_speed > 0 || error("max_speed must be positive.")
	max_acceleration > 0 || error("max_acceleration must be positive.")
	goal_tolerance > 0 || error("goal_tolerance must be positive.")
	max_tracking_error > 0 || error("max_tracking_error must be positive.")
	max_simulation_time > 0 || error("max_simulation_time must be positive.")
	heading_mode in ("fixed", "path_tangent") || error(
		"heading_mode must be either \"fixed\" or \"path_tangent\"."
	)
	heading_lookahead > 0 || error("heading_lookahead must be positive.")
	robot_model == "stanford_tidybot_base" || error("Unsupported robot_model: $robot_model")
	obstacle_asset_mode in ("primitive", "realistic") || error(
		"obstacle_asset_mode must be either \"primitive\" or \"realistic\"."
	)
	return nothing
end

"""
    build_mujoco_experiment_bundle(spec, solution; kwargs...) -> MujocoExperimentBundle

Create the physical-world validation bundle for `solution`. The planner path
uses the robot reference point, so each state is shifted by
`spec.robot_center_offset` before it is handed to MuJoCo as a robot-center
waypoint.

Keyword arguments configure the MuJoCo rollout executor without affecting the
Julia planning problem: `rollout_count`, `physics_timestep`,
`control_timestep`, `max_speed`, `max_acceleration`, `goal_tolerance`,
`max_tracking_error`, `max_simulation_time`, `initial_yaw`, `heading_mode`,
`heading_lookahead`, `obstacle_asset_mode`, and `seed`.
`robot_centerline` can override `solution.path` when the planning result must be
mapped into a different physical coordinate frame.
Supplying `seed` makes Julia sample and embed one accepted H3 realization per
rollout.

Set `obstacle_asset_mode = "realistic"` to replace eligible nominal obstacle
primitives with curated, conservatively scaled object visuals and object-derived
collision geometry in the Python runner. The default `"primitive"` mode retains
the original cylinder/box representation.
"""
function build_mujoco_experiment_bundle(
	spec::ScenarioSpec{N,T},
	solution::PlannerSolution;
	rollout_count::Integer = 1,
	physics_timestep::Real = 0.002,
	control_timestep::Real = 0.008,
	max_speed::Real = 0.35,
	max_acceleration::Real = 0.35,
	goal_tolerance::Real = 0.1,
	max_tracking_error::Real = 0.5,
	max_simulation_time::Real = 30.0,
	initial_yaw::Real = 0.0,
	heading_mode::AbstractString = "fixed",
	heading_lookahead::Real = 0.2,
	robot_model::AbstractString = "stanford_tidybot_base",
	obstacle_asset_mode::AbstractString = "primitive",
	robot_centerline::Union{Nothing,AbstractVector} = nothing,
	seed::Union{Nothing,Integer} = nothing,
	h3_sampling_mode = :joint_valid,
	max_h3_sampling_attempts::Integer = 10_000
) where {N,T}
	N in (2, 3) || error("MuJoCo bundles support only 2D or 3D scenarios, got $N dimensions.")
	isempty(solution.path) && error("Cannot build a MuJoCo bundle from an empty planner path.")
	_check_rollout_options(;
		rollout_count, physics_timestep, control_timestep, max_speed, max_acceleration, goal_tolerance, max_tracking_error,
		max_simulation_time, heading_mode, heading_lookahead, robot_model, obstacle_asset_mode,
	)
	sampling_mode = _validate_h3_sampling_mode(h3_sampling_mode)
	max_h3_sampling_attempts > 0 || error("max_h3_sampling_attempts must be positive.")

	centerline = if isnothing(robot_centerline)
		SVector{N,T}[_physical_center(state, spec.robot_center_offset) for state in solution.path]
	else
		SVector{N,T}[SVector{N,T}(state) for state in robot_centerline]
	end
	isempty(centerline) && error("robot_centerline must contain at least one waypoint.")
	h3_realizations = isnothing(seed) ? H3Realization{N,T}[] : sample_h3_realizations(
		spec;
		seed = seed,
		n_rollouts = rollout_count,
		max_attempts = max_h3_sampling_attempts,
		h3_sampling_mode = sampling_mode,
	)

	return MujocoExperimentBundle(
		3,
		spec.name,
		spec.workspace,
		spec.physical_walls,
		spec.robot_radius,
		spec.robot_center_offset,
		_physical_center(spec.start, spec.robot_center_offset),
		_physical_center(spec.goal.region.c, spec.robot_center_offset),
		spec.goal.region.r,
		copy(spec.deterministic_obstacles),
		copy(spec.uncertain_obstacles),
		spec.dist_type,
		centerline,
		Int(rollout_count),
		T(physics_timestep),
		T(control_timestep),
		T(max_speed),
		T(max_acceleration),
		T(goal_tolerance),
		T(max_tracking_error),
		T(max_simulation_time),
		T(initial_yaw),
		String(heading_mode),
		T(heading_lookahead),
		String(robot_model),
		String(obstacle_asset_mode),
		isnothing(seed) ? nothing : Int(seed),
		sampling_mode,
		h3_realizations
	)
end
