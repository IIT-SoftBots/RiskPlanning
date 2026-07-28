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
	timestep::T
	waypoint_tolerance::T
	controller_kp::T
	controller_kd::T
	max_simulation_time::T
	seed::Union{Nothing,Int}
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

function _h3_world_is_valid(spec::ScenarioSpec{N,T}, uncertain_centers::Vector{SVector{N,T}}) where {N,T}
	length(uncertain_centers) == length(spec.uncertain_obstacles) || return false
	deterministic_shapes = SimpleConvexSet[_physical_shape(obstacle) for obstacle in spec.deterministic_obstacles]
	robot_shape = Ball(_physical_center(spec.start, spec.robot_center_offset), spec.robot_radius)
	uncertain_shapes = SimpleConvexSet[
		_physical_shape(obstacle, center)
		for (obstacle, center) in zip(spec.uncertain_obstacles, uncertain_centers)
	]

	for shape in uncertain_shapes
		_inside_workspace(shape, spec.workspace) || return false
		intersects(shape, robot_shape) && return false
		any(deterministic_shape -> intersects(shape, deterministic_shape), deterministic_shapes) && return false
	end

	for i in eachindex(uncertain_shapes)
		for j in 1:(i - 1)
			intersects(uncertain_shapes[i], uncertain_shapes[j]) && return false
		end
	end
	return true
end

"""
    sample_h3_realizations(spec; seed, n_rollouts=100, max_attempts=10_000)

Sample static H3 worlds from the scenario's physical uncertainty model. A whole
world is re-sampled when any uncertain object leaves the workspace, intersects
a deterministic object, intersects another uncertain object, or overlaps the
fixed robot start. The planned path is deliberately not part of this predicate.
"""
function sample_h3_realizations(
	spec::ScenarioSpec{N,T};
	seed::Integer,
	n_rollouts::Integer = 100,
	max_attempts::Integer = 10_000
) where {N,T}
	n_rollouts > 0 || error("n_rollouts must be positive.")
	max_attempts > 0 || error("max_attempts must be positive.")
	rng = MersenneTwister(seed)
	distributions = [_h3_distribution(obstacle, spec.dist_type) for obstacle in spec.uncertain_obstacles]
	realizations = H3Realization{N,T}[]

	for index in 1:n_rollouts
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
	end

	return realizations
end

"""
    build_mujoco_experiment_bundle(spec, solution; kwargs...) -> MujocoExperimentBundle

Create the physical-world validation bundle for `solution`. The planner path
uses the robot reference point, so each state is shifted by
`spec.robot_center_offset` before it is handed to MuJoCo as a robot-center
waypoint.

Keyword arguments configure the future rollout executor without affecting the
Julia planning problem: `rollout_count`, `timestep`, `waypoint_tolerance`,
`controller_kp`, `controller_kd`, `max_simulation_time`, and `seed`. Supplying
`seed` makes Julia sample and embed one accepted H3 realization per rollout.
"""
function build_mujoco_experiment_bundle(
	spec::ScenarioSpec{N,T},
	solution::PlannerSolution;
	rollout_count::Integer = 1,
	timestep::Real = 0.01,
	waypoint_tolerance::Real = 0.05,
	controller_kp::Real = 20.0,
	controller_kd::Real = 4.0,
	max_simulation_time::Real = 30.0,
	seed::Union{Nothing,Integer} = nothing,
	max_h3_sampling_attempts::Integer = 10_000
) where {N,T}
	N in (2, 3) || error("MuJoCo bundles support only 2D or 3D scenarios, got $N dimensions.")
	isempty(solution.path) && error("Cannot build a MuJoCo bundle from an empty planner path.")
	rollout_count > 0 || error("rollout_count must be positive.")
	timestep > 0 || error("timestep must be positive.")
	waypoint_tolerance > 0 || error("waypoint_tolerance must be positive.")
	max_simulation_time > 0 || error("max_simulation_time must be positive.")
	max_h3_sampling_attempts > 0 || error("max_h3_sampling_attempts must be positive.")

	robot_centerline = SVector{N,T}[
		_physical_center(state, spec.robot_center_offset) for state in solution.path
	]
	h3_realizations = isnothing(seed) ? H3Realization{N,T}[] : sample_h3_realizations(
		spec;
		seed = seed,
		n_rollouts = rollout_count,
		max_attempts = max_h3_sampling_attempts
	)

	return MujocoExperimentBundle(
		2,
		spec.name,
		spec.workspace,
		spec.robot_radius,
		spec.robot_center_offset,
		_physical_center(spec.start, spec.robot_center_offset),
		_physical_center(spec.goal.center, spec.robot_center_offset),
		spec.goal.radius,
		copy(spec.deterministic_obstacles),
		copy(spec.uncertain_obstacles),
		spec.dist_type,
		robot_centerline,
		Int(rollout_count),
		T(timestep),
		T(waypoint_tolerance),
		T(controller_kp),
		T(controller_kd),
		T(max_simulation_time),
		isnothing(seed) ? nothing : Int(seed),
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
			"timestep" => bundle.timestep,
			"waypoint_tolerance" => bundle.waypoint_tolerance,
			"controller_kp" => bundle.controller_kp,
			"controller_kd" => bundle.controller_kd,
			"max_simulation_time" => bundle.max_simulation_time,
			"seed" => bundle.seed,
		),
		"h3" => Dict(
			"sampling_owner" => "julia",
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
		JSON.print(io, mujoco_experiment_bundle_dict(bundle), indent = indent)
	end
	return path
end

end
