# The bundle as JSON for the Python runner.

_uncertain_obstacle_dict(obstacle::UncertainDiskSpec) = _uncertain_spec_dict(obstacle)
# the runner expects the key also if the radius is not given
_uncertain_obstacle_dict(obstacle::UncertainBoxSpec) = merge(Dict{String,Any}("bound_radius" => nothing), _uncertain_spec_dict(obstacle))

_h3_realization_dict(realization::H3Realization) = Dict(
	"index" => realization.index,
	"uncertain_centers" => [_spec_vector(center) for center in realization.uncertain_centers],
)

"""
    mujoco_experiment_bundle_dict(bundle) -> Dict{String,Any}

Convert a bundle to JSON-compatible primitive values. The schema intentionally
uses nominal obstacle dimensions, so the Python runner can build MuJoCo contact
geometries without reconstructing planner-space inflation.
"""
function mujoco_experiment_bundle_dict(bundle::MujocoExperimentBundle)
	return Dict(
		"schema_version" => bundle.schema_version,
		"name" => bundle.name,
		"dimension" => length(bundle.start),
		"workspace" => Dict(
			"lo" => _spec_vector(bundle.workspace.lo),
			"hi" => _spec_vector(bundle.workspace.hi),
			"physical_walls" => bundle.physical_walls,
		),
		"robot" => Dict(
			"radius" => bundle.robot_radius,
			"center_offset" => _spec_vector(bundle.robot_center_offset),
		),
		"start" => _spec_vector(bundle.start),
		"goal" => Dict(
			"center" => _spec_vector(bundle.goal_center),
			"radius" => bundle.goal_radius,
		),
		"deterministic_obstacles" => [
			_nominal_spec_dict(obstacle) for obstacle in bundle.deterministic_obstacles
		],
		"uncertain_obstacles" => [
			_uncertain_obstacle_dict(obstacle) for obstacle in bundle.uncertain_obstacles
		],
		"uncertainty_dist_type" => String(bundle.uncertainty_dist_type),
		"robot_centerline_frame" => "physical_robot_center",
		"robot_centerline" => [_spec_vector(state) for state in bundle.robot_centerline],
		"rollout" => Dict(
			"count" => bundle.rollout_count,
			"physics_timestep" => bundle.physics_timestep,
			"control_timestep" => bundle.control_timestep,
			"max_speed" => bundle.max_speed,
			"max_acceleration" => bundle.max_acceleration,
			"goal_tolerance" => bundle.goal_tolerance,
			"max_tracking_error" => bundle.max_tracking_error,
			"max_simulation_time" => bundle.max_simulation_time,
			"initial_yaw" => bundle.initial_yaw,
			"heading_mode" => bundle.heading_mode,
			"heading_lookahead" => bundle.heading_lookahead,
			"robot_model" => bundle.robot_model,
			"obstacle_asset_mode" => bundle.obstacle_asset_mode,
			"seed" => bundle.seed,
		),
		"h3" => Dict(
			"sampling_owner" => "julia",
			"sampling_mode" => String(bundle.h3_sampling_mode),
			"realizations" => [_h3_realization_dict(realization) for realization in bundle.h3_realizations],
		),
	)
end

"""
    write_mujoco_experiment_bundle(path, bundle; indent=2)

Write a JSON bundle consumable by `scripts/mujoco/mujoco_runner.py`. This is
the dependency-light bridge when PythonCall integration is not desired.
"""
function write_mujoco_experiment_bundle(
	path::AbstractString,
	bundle::MujocoExperimentBundle;
	indent::Integer = 2
)
	open(path, "w") do io
		JSON.print(io, mujoco_experiment_bundle_dict(bundle), indent)
	end
	return path
end
