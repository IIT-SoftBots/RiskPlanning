module Mujoco

using ..Geometry
using ..CollisionChecking
using ..PlanningCore
using ..Scenarios
using Distributions
using JSON
using LinearAlgebra
using PDMats
using Random
using StaticArrays

export MujocoExperimentBundle, H3Realization
export sample_h3_realizations, build_mujoco_experiment_bundle
export mujoco_experiment_bundle_dict, write_mujoco_experiment_bundle

"""
    H3Realization{N,T}

One accepted static world realization for H3. `uncertain_centers` contains the
physical center of every uncertain obstacle in scenario order.
"""
struct H3Realization{N,T}
	index::Int
	uncertain_centers::Vector{SVector{N,T}}
end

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

_physical_center(state::SVector{N}, center_offset::SVector{N,T}) where {N,T} =
	SVector{N,T}((state + center_offset)...)

_physical_shape(obstacle::NominalDiskSpec) = Ball(obstacle.center, obstacle.radius)
_physical_shape(obstacle::NominalBoxSpec) = AxisAlignedBox(obstacle.lo, obstacle.hi)

_physical_shape(obstacle::UncertainDiskSpec{N,T}, center::SVector{N,T}) where {N,T} =
	Ball(center, obstacle.radius)
function _physical_shape(obstacle::UncertainBoxSpec{N,T}, center::SVector{N,T}) where {N,T}
	half_size = obstacle.size / 2
	return AxisAlignedBox(center - half_size, center + half_size)
end

_inside_workspace(shape::Ball, workspace::AxisAlignedBox) =
	all(workspace.lo .<= shape.c .- shape.r) && all(shape.c .+ shape.r .<= workspace.hi)
_inside_workspace(shape::AxisAlignedBox, workspace::AxisAlignedBox) =
	all(workspace.lo .<= shape.lo) && all(shape.hi .<= workspace.hi)

function _h3_distribution(obstacle::Union{UncertainDiskSpec,UncertainBoxSpec}, dist_type::Symbol)
	if dist_type == :gaussian
		return MvNormal(obstacle.mean, Symmetric(Matrix(obstacle.covariance)))
	elseif dist_type == :cauchy
		return MvTDist(1.0, obstacle.mean, PDMat(Matrix(obstacle.covariance)))
	end
	error("Unsupported uncertainty distribution: $dist_type")
end

const H3_SAMPLING_MODES = (:joint_valid, :independent_valid, :independent_allow_outside)

function _validate_h3_sampling_mode(mode)
	sampling_mode = Symbol(mode)
	sampling_mode in H3_SAMPLING_MODES || error(
		"h3_sampling_mode must be one of $(H3_SAMPLING_MODES), got $sampling_mode."
	)
	return sampling_mode
end

function _h3_reference_shapes(spec::ScenarioSpec{N,T}) where {N,T}
	return (
		start = Ball(_physical_center(spec.start, spec.robot_center_offset), spec.robot_radius),
		goal = Ball(
			_physical_center(spec.goal.region.c, spec.robot_center_offset),
			spec.robot_radius + spec.tracking_margin + spec.goal.region.r,
		),
	)
end

function _h3_center_is_valid(
	spec::ScenarioSpec{N,T},
	obstacle::Scenarios.UncertainObstacleSpec{N,T},
	center::SVector{N,T},
	deterministic_shapes,
	reference_shapes;
	check_workspace::Bool,
	check_reference_shapes::Bool,
) where {N,T}
	shape = _physical_shape(obstacle, center)
	check_workspace && !_inside_workspace(shape, spec.workspace) && return false
	if check_reference_shapes
		intersects(shape, reference_shapes.start) && return false
		intersects(shape, reference_shapes.goal) && return false
	end
	any(deterministic_shape -> intersects(shape, deterministic_shape), deterministic_shapes) && return false
	return true
end

function _h3_world_is_valid(spec::ScenarioSpec{N,T}, uncertain_centers::Vector{SVector{N,T}}) where {N,T}
	length(uncertain_centers) == length(spec.uncertain_obstacles) || return false
	deterministic_shapes = SimpleConvexSet[_physical_shape(obstacle) for obstacle in spec.deterministic_obstacles]
	reference_shapes = _h3_reference_shapes(spec)
	uncertain_shapes = SimpleConvexSet[
		_physical_shape(obstacle, center)
		for (obstacle, center) in zip(spec.uncertain_obstacles, uncertain_centers)
	]

	for shape in uncertain_shapes
		_inside_workspace(shape, spec.workspace) || return false
		intersects(shape, reference_shapes.start) && return false
		intersects(shape, reference_shapes.goal) && return false
		any(deterministic_shape -> intersects(shape, deterministic_shape), deterministic_shapes) && return false
	end

	for i in eachindex(uncertain_shapes)
		for j in 1:(i - 1)
			intersects(uncertain_shapes[i], uncertain_shapes[j]) && return false
		end
	end
	return true
end

function _sample_independent_h3_centers(
	spec::ScenarioSpec{N,T},
	distributions,
	rng::AbstractRNG,
	sampling_mode::Symbol,
	max_attempts::Integer,
) where {N,T}
	deterministic_shapes = SimpleConvexSet[_physical_shape(obstacle) for obstacle in spec.deterministic_obstacles]
	reference_shapes = _h3_reference_shapes(spec)
	check_workspace = sampling_mode == :independent_valid
	check_reference_shapes = sampling_mode == :independent_valid
	centers = SVector{N,T}[]

	for (obstacle_index, (obstacle, distribution)) in enumerate(zip(spec.uncertain_obstacles, distributions))
		accepted = false
		for _ in 1:max_attempts
			center = SVector{N,T}(rand(rng, distribution)...)
			if _h3_center_is_valid(
				spec,
				obstacle,
				center,
				deterministic_shapes,
				reference_shapes;
				check_workspace = check_workspace,
				check_reference_shapes = check_reference_shapes,
			)
				push!(centers, center)
				accepted = true
				break
			end
		end
		accepted || error(
			"Could not sample a valid H3 center after $max_attempts attempts for obstacle $obstacle_index."
		)
	end
	return centers
end

"""
    sample_h3_realizations(spec; seed, n_rollouts=100, max_attempts=10_000, h3_sampling_mode=:joint_valid)

Sample static H3 worlds from the scenario's physical uncertainty model.

`h3_sampling_mode` controls physical validity rejection:
- `:joint_valid`: current whole-world rejection; rejects workspace exits,
  deterministic overlaps, uncertain-uncertain overlaps, start overlaps, and goal
  overlaps.
- `:independent_valid`: resamples each obstacle independently until it is inside
  the workspace and avoids deterministic obstacles, start, and goal; uncertain
  obstacles may overlap each other.
- `:independent_allow_outside`: resamples each obstacle independently only when
  it overlaps deterministic obstacles; workspace, start, goal, and
  uncertain-uncertain overlaps are allowed.

The planned path is deliberately not part of this predicate.
"""
function sample_h3_realizations(
	spec::ScenarioSpec{N,T};
	seed::Integer,
	n_rollouts::Integer = 100,
	max_attempts::Integer = 10_000,
	h3_sampling_mode = :joint_valid,
) where {N,T}
	n_rollouts > 0 || error("n_rollouts must be positive.")
	max_attempts > 0 || error("max_attempts must be positive.")
	sampling_mode = _validate_h3_sampling_mode(h3_sampling_mode)
	rng = MersenneTwister(seed)
	distributions = [_h3_distribution(obstacle, spec.dist_type) for obstacle in spec.uncertain_obstacles]
	realizations = H3Realization{N,T}[]

	for index in 1:n_rollouts
		if sampling_mode == :joint_valid
			for _ in 1:max_attempts
				uncertain_centers = SVector{N,T}[
					SVector{N,T}(rand(rng, distribution)...)
					for distribution in distributions
				]
				if _h3_world_is_valid(spec, uncertain_centers)
					push!(realizations, H3Realization(index, uncertain_centers))
					break
				end
			end
			length(realizations) == index || error(
				"Could not sample a valid H3 world after $max_attempts attempts for rollout $index."
			)
		else
			uncertain_centers = _sample_independent_h3_centers(spec, distributions, rng, sampling_mode, max_attempts)
			push!(realizations, H3Realization(index, uncertain_centers))
		end
	end

	return realizations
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

_vector_dict(values::SVector) = collect(values)
_matrix_dict(values::SMatrix{N,N}) where {N} = [[values[i, j] for j in 1:N] for i in 1:N]

function _deterministic_obstacle_dict(obstacle::NominalDiskSpec)
	return Dict(
		"shape" => "disk",
		"center" => _vector_dict(obstacle.center),
		"radius" => obstacle.radius,
	)
end

function _deterministic_obstacle_dict(obstacle::NominalBoxSpec)
	return Dict(
		"shape" => "box",
		"lo" => _vector_dict(obstacle.lo),
		"hi" => _vector_dict(obstacle.hi),
	)
end

function _uncertain_obstacle_dict(obstacle::UncertainDiskSpec)
	return Dict(
		"shape" => "disk",
		"mean" => _vector_dict(obstacle.mean),
		"radius" => obstacle.radius,
		"covariance" => _matrix_dict(obstacle.covariance),
		"severity" => obstacle.severity,
	)
end

function _uncertain_obstacle_dict(obstacle::UncertainBoxSpec)
	return Dict(
		"shape" => "box",
		"mean" => _vector_dict(obstacle.mean),
		"size" => _vector_dict(obstacle.size),
		"bound_radius" => obstacle.bound_radius,
		"covariance" => _matrix_dict(obstacle.covariance),
		"severity" => obstacle.severity,
	)
end

_h3_realization_dict(realization::H3Realization) = Dict(
	"index" => realization.index,
	"uncertain_centers" => [_vector_dict(center) for center in realization.uncertain_centers],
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
			"lo" => _vector_dict(bundle.workspace.lo),
			"hi" => _vector_dict(bundle.workspace.hi),
			"physical_walls" => bundle.physical_walls,
		),
		"robot" => Dict(
			"radius" => bundle.robot_radius,
			"center_offset" => _vector_dict(bundle.robot_center_offset),
		),
		"start" => _vector_dict(bundle.start),
		"goal" => Dict(
			"center" => _vector_dict(bundle.goal_center),
			"radius" => bundle.goal_radius,
		),
		"deterministic_obstacles" => [
			_deterministic_obstacle_dict(obstacle) for obstacle in bundle.deterministic_obstacles
		],
		"uncertain_obstacles" => [
			_uncertain_obstacle_dict(obstacle) for obstacle in bundle.uncertain_obstacles
		],
		"uncertainty_dist_type" => String(bundle.uncertainty_dist_type),
		"robot_centerline_frame" => "physical_robot_center",
		"robot_centerline" => [_vector_dict(state) for state in bundle.robot_centerline],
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

end
