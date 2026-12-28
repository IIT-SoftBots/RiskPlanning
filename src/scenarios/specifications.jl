using TOML

struct NominalDiskSpec{N,T}
	center::SVector{N,T}
	radius::T
end

struct NominalBoxSpec{N,T}
	lo::SVector{N,T}
	hi::SVector{N,T}
end

struct UncertainDiskSpec{N,T}
	mean::SVector{N,T}
	radius::T
	covariance::SMatrix{N,N,T}
	severity::T
end

struct UncertainBoxSpec{N,T}
	mean::SVector{N,T}
	size::SVector{N,T}
	covariance::SMatrix{N,N,T}
	severity::T
	bound_radius::Union{Nothing,T}
end

const NominalObstacleSpec{N,T} = Union{NominalDiskSpec{N,T},NominalBoxSpec{N,T}}
const UncertainObstacleSpec{N,T} = Union{UncertainDiskSpec{N,T},UncertainBoxSpec{N,T}}

struct ScenarioSpec{N,T}
	name::String
	workspace::AxisAlignedBox{N,T}
	physical_walls::Bool
	generation_seed::Union{Nothing,Int}
	start::SVector{N,T}
	goal::GoalState{N,T}
	robot_radius::T
	robot_center_offset::SVector{N,T}
	tracking_margin::T
	dist_type::Symbol
	deterministic_obstacles::Vector{NominalObstacleSpec{N,T}}
	uncertain_obstacles::Vector{UncertainObstacleSpec{N,T}}
end

_svector(values, ::Val{N}, ::Type{T}) where {N,T} = SVector{N,T}(T.(values)...)

function _smatrix(rows, ::Val{N}, ::Type{T}) where {N,T}
	length(rows) == N || error("Expected $N covariance rows, got $(length(rows)).")
	mat = Matrix{T}(undef, N, N)
	for i in 1:N
		length(rows[i]) == N || error("Expected $N covariance columns in row $i, got $(length(rows[i])).")
		for j in 1:N
			mat[i, j] = T(rows[i][j])
		end
	end
	return SMatrix{N,N,T,N^2}(mat)
end

function _parse_nominal_obstacle(entry, ::Val{N}, ::Type{T}) where {N,T}
	shape = Symbol(entry["shape"])
	if shape == :disk
		return NominalDiskSpec(_svector(entry["center"], Val(N), T), T(entry["radius"]))
	elseif shape == :box
		return NominalBoxSpec(_svector(entry["lo"], Val(N), T), _svector(entry["hi"], Val(N), T))
	else
		error("Unsupported deterministic obstacle shape: $shape")
	end
end

function _parse_uncertain_obstacle(entry, ::Val{N}, ::Type{T}) where {N,T}
	shape = Symbol(entry["shape"])
	mean = _svector(entry["mean"], Val(N), T)
	covariance = _smatrix(entry["covariance"], Val(N), T)
	severity = T(entry["severity"])
	if shape == :disk
		return UncertainDiskSpec(mean, T(entry["radius"]), covariance, severity)
	elseif shape == :box
		bound_radius = haskey(entry, "bound_radius") ? T(entry["bound_radius"]) : nothing
		return UncertainBoxSpec(mean, _svector(entry["size"], Val(N), T), covariance, severity, bound_radius)
	else
		error("Unsupported uncertain obstacle shape: $shape")
	end
end

function load_scenario_spec(path::AbstractString; T::Type = Float64)
	data = TOML.parsefile(path)
	workspace_data = data["workspace"]
	N = length(workspace_data["lo"])
	valN = Val(N)

	workspace = AxisAlignedBox(
		_svector(workspace_data["lo"], valN, T),
		_svector(workspace_data["hi"], valN, T)
	)
	physical_walls = get(workspace_data, "physical_walls", false)
	generation_seed = haskey(data, "generation") ? Int(data["generation"]["seed"]) : nothing
	start = _svector(data["start"], valN, T)
	goal_data = data["goal"]
	goal = GoalState(_svector(goal_data["center"], valN, T), T(goal_data["radius"]))

	robot = data["robot"]
	center_offset = haskey(robot, "center_offset") ? _svector(robot["center_offset"], valN, T) : zeros(SVector{N,T})
	tracking_margin = haskey(data, "tracking_margin") ? T(data["tracking_margin"]) : zero(T)
	dist_type = haskey(data, "uncertainty") && haskey(data["uncertainty"], "dist_type") ? Symbol(data["uncertainty"]["dist_type"]) : :gaussian

	deterministic_data = get(data, "deterministic_obstacles", Any[])
	uncertain_data = get(data, "uncertain_obstacles", Any[])
	deterministic_obstacles = NominalObstacleSpec{N,T}[
		_parse_nominal_obstacle(entry, valN, T) for entry in deterministic_data
	]
	uncertain_obstacles = UncertainObstacleSpec{N,T}[
		_parse_uncertain_obstacle(entry, valN, T) for entry in uncertain_data
	]

	return ScenarioSpec(
		get(data, "name", ""),
		workspace,
		physical_walls,
		generation_seed,
		start,
		goal,
		T(robot["radius"]),
		center_offset,
		tracking_margin,
		dist_type,
		deterministic_obstacles,
		uncertain_obstacles
	)
end

_spec_vector(values::SVector) = collect(values)
_spec_matrix(values::SMatrix{N,N}) where {N} = [[values[i, j] for j in 1:N] for i in 1:N]

function _nominal_spec_dict(obstacle::NominalDiskSpec)
	return Dict(
		"shape" => "disk",
		"center" => _spec_vector(obstacle.center),
		"radius" => obstacle.radius,
	)
end

function _nominal_spec_dict(obstacle::NominalBoxSpec)
	return Dict(
		"shape" => "box",
		"lo" => _spec_vector(obstacle.lo),
		"hi" => _spec_vector(obstacle.hi),
	)
end

function _uncertain_spec_dict(obstacle::UncertainDiskSpec)
	return Dict(
		"shape" => "disk",
		"mean" => _spec_vector(obstacle.mean),
		"radius" => obstacle.radius,
		"covariance" => _spec_matrix(obstacle.covariance),
		"severity" => obstacle.severity,
	)
end

function _uncertain_spec_dict(obstacle::UncertainBoxSpec)
	result = Dict{String,Any}(
		"shape" => "box",
		"mean" => _spec_vector(obstacle.mean),
		"size" => _spec_vector(obstacle.size),
		"covariance" => _spec_matrix(obstacle.covariance),
		"severity" => obstacle.severity,
	)
	isnothing(obstacle.bound_radius) || (result["bound_radius"] = obstacle.bound_radius)
	return result
end

"""
    scenario_spec_dict(spec) -> Dict{String,Any}

Convert the nominal physical-world scenario to TOML-compatible values. Inflated
configuration-space geometry is deliberately not serialized.
"""
function scenario_spec_dict(spec::ScenarioSpec)
	result = Dict{String,Any}(
		"name" => spec.name,
		"start" => _spec_vector(spec.start),
		"tracking_margin" => spec.tracking_margin,
		"workspace" => Dict(
			"lo" => _spec_vector(spec.workspace.lo),
			"hi" => _spec_vector(spec.workspace.hi),
			"physical_walls" => spec.physical_walls,
		),
		"goal" => Dict(
			"center" => _spec_vector(spec.goal.region.c),
			"radius" => spec.goal.region.r,
		),
		"robot" => Dict(
			"radius" => spec.robot_radius,
			"center_offset" => _spec_vector(spec.robot_center_offset),
		),
		"uncertainty" => Dict("dist_type" => String(spec.dist_type)),
		"deterministic_obstacles" => [_nominal_spec_dict(obstacle) for obstacle in spec.deterministic_obstacles],
		"uncertain_obstacles" => [_uncertain_spec_dict(obstacle) for obstacle in spec.uncertain_obstacles],
	)
	isnothing(spec.generation_seed) || (result["generation"] = Dict("seed" => spec.generation_seed))
	return result
end

"""
    write_scenario_spec(path, spec)

Write a nominal `ScenarioSpec` as TOML, creating its parent directory when
needed. The file is suitable for both planning reconstruction and MuJoCo export.
"""
function write_scenario_spec(path::AbstractString, spec::ScenarioSpec)
	parent = dirname(path)
	isdir(parent) || mkpath(parent)
	open(path, "w") do io
		TOML.print(io, scenario_spec_dict(spec); sorted = true)
	end
	return path
end
