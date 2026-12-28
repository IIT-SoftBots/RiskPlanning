module Dynamics

using StaticArrays
using LinearAlgebra

export DifferentialDynamics, CostFunctional
export SingleIntegratorDynamics, propagate
export SteeringBVP, SteeringConstraints, BoundedControlNorm
export BicycleDynamics, ArcSegment, steer, end_pose, path_length, truncate_path, path_curvature, steer_angle, min_turning_radius
export pose_compose, pose_difference, twist_translation, rotation

# --- Abstract Types ---

"Abstract type for robot dynamics models `ẋ = f(x, u)`."
abstract type DifferentialDynamics end

"Abstract type for cost functionals `J = L(x, u)` to be minimized."
abstract type CostFunctional end

"Abstract type for constraints on the steering problem."
abstract type SteeringConstraints end


# --- Concrete Implementations ---

"""
    SingleIntegratorDynamics{N}()

Represents simple point-mass dynamics in `N` dimensions: `ẋ = u`.
The state `x` is the position and the control `u` is the velocity.
"""
struct SingleIntegratorDynamics{N} <: DifferentialDynamics end

"""
    propagate(::SingleIntegratorDynamics, x, u, t)

Propagates the state `x` forward in time by `t` under control `u`. For a single integrator, this is simple linear motion.
"""
propagate(::SingleIntegratorDynamics, x::S, u::S, t::T) where {T,S <: AbstractVector{T}} = x + u * t

"""
    BoundedControlNorm(b::T)

A steering constraint that limits the maximum Euclidean distance of a single step to `b`.
"""
struct BoundedControlNorm{T} <: SteeringConstraints
    b::T
end

"""
    SteeringBVP

A container for the two-point Boundary Value Problem that defines how to steer between states.

# Fields
- `dynamics::DifferentialDynamics`: The robot's motion model.
- `cost::CostFunctional`: The cost function to evaluate edges.
- `constraints::SteeringConstraints`: Constraints on the steering maneuver.
"""
struct SteeringBVP{D<:DifferentialDynamics, C<:CostFunctional, SC<:SteeringConstraints}
    dynamics::D
    cost::C
    constraints::SC
end

# --- Planar poses ---
# A pose is `(x, y, θ)`. Errors of a pose are written as the constant twist `ξ = (ρ₁, ρ₂, θ)` that produces them, in the
# frame of the body: `pose_compose(x, ξ)` moves along `ξ` for one unit of time.

"Matrix `V(θ)` with `exp(ρ, θ) = (V(θ) ρ, θ)`."
function twist_translation(θ::T) where {T}
	if abs(θ) < 1e-4
		return SMatrix{2, 2, T, 4}(1 - θ^2 / 6, θ / 2, -θ / 2, 1 - θ^2 / 6)
	end
	s, c = sincos(θ)
	return SMatrix{2, 2, T, 4}(s / θ, (1 - c) / θ, -(1 - c) / θ, s / θ)
end

"Rotation matrix."
rotation(θ::T) where {T} = (sc = sincos(θ); SMatrix{2, 2, T, 4}(sc[2], sc[1], -sc[1], sc[2]))

"Pose reached from `x` by the body twist `ξ`."
function pose_compose(x::SVector{3}, ξ::SVector{3})
	p = rotation(x[3]) * (twist_translation(ξ[3]) * SVector(ξ[1], ξ[2]))
	return SVector(x[1] + p[1], x[2] + p[2], x[3] + ξ[3])
end

"Body twist that leads from `x` to `y`, for a relative rotation smaller than π."
function pose_difference(x::SVector{3}, y::SVector{3})
	θ = rem2pi(y[3] - x[3], RoundNearest)
	ρ = twist_translation(θ) \ (rotation(x[3])' * SVector(y[1] - x[1], y[2] - x[2]))
	return SVector(ρ[1], ρ[2], θ)
end

# --- Bicycle ---

"""
	BicycleDynamics(wheelbase, max_steer)

Kinematic bicycle. The state is the pose `(x, y, θ)` of the rear axle, the control `(speed, steering angle)`:
`ẋ = v cos θ`, `ẏ = v sin θ`, `θ̇ = v tan(φ) / wheelbase`.
"""
struct BicycleDynamics{T} <: DifferentialDynamics
	wheelbase::T
	max_steer::T
end

path_curvature(d::BicycleDynamics, steer) = tan(steer) / d.wheelbase
steer_angle(d::BicycleDynamics, curvature) = atan(curvature * d.wheelbase)
min_turning_radius(d::BicycleDynamics) = d.wheelbase / tan(d.max_steer)

"Exact motion under constant speed and steering angle: an arc of a circle."
propagate(d::BicycleDynamics, x::SVector{3}, u::SVector{2}, t) = pose_compose(x, SVector(u[1] * t, zero(t), u[1] * path_curvature(d, u[2]) * t))

"""
	ArcSegment(curvature, length)

Piece of a path with constant curvature, positive to the left.
"""
struct ArcSegment{T}
	curvature::T
	length::T
end
propagate(x::SVector{3}, a::ArcSegment, s = a.length) = pose_compose(x, SVector(s, zero(s), a.curvature * s))
path_length(path) = sum(a -> a.length, path; init = 0.0)

"Shorten a path of arcs to length `s`."
function truncate_path(path, s)
	out = empty(path)
	for a in path
		s <= 0 && break
		push!(out, ArcSegment(a.curvature, min(a.length, s)))
		s -= a.length
	end
	return out
end

# Dubins formulas use distances normalized by the minimum turning radius.
@inline function _dubins_angle(angle::T) where {T}
	wrapped = mod2pi(angle)
	return wrapped > T(2π) - T(1e-9) ? zero(T) : wrapped
end

# An infeasible candidate cannot win the length comparison.
@inline _infeasible_dubins_lengths(distance::T) where {T} = (T(Inf), zero(T), zero(T))

# Curve, straight, curve with both turns in the same direction.
@inline function _dubins_same_turn(geometry, direction)
	(; distance, start_heading, goal_heading, sin_start, cos_start, sin_goal, cos_goal, cos_difference) = geometry
	offset = distance + direction * (sin_start - sin_goal)
	line_squared = 2 + distance^2 - 2cos_difference + 2distance * (direction * (sin_start - sin_goal))
	line_squared >= 0 || return _infeasible_dubins_lengths(distance)
	heading = atan(direction * (cos_goal - cos_start), offset)
	return (
		_dubins_angle(direction * (heading - start_heading)),
		sqrt(line_squared),
		_dubins_angle(direction * (goal_heading - heading)),
	)
end

# Curve, straight, curve with turns in opposite directions.
@inline function _dubins_opposite_turn(geometry, direction)
	(; distance, start_heading, goal_heading, sin_start, cos_start, sin_goal, cos_goal, cos_difference) = geometry
	offset = distance + direction * (sin_start + sin_goal)
	line_squared = -2 + distance^2 + 2cos_difference + 2distance * (direction * (sin_start + sin_goal))
	line_squared >= 0 || return _infeasible_dubins_lengths(distance)
	line = sqrt(line_squared)
	heading = atan(-direction * (cos_start + cos_goal), offset) -
		atan(-oftype(distance, 2) * direction, line)
	return (
		_dubins_angle(direction * (heading - start_heading)),
		line,
		_dubins_angle(direction * (heading - goal_heading)),
	)
end

# Three alternating curves. The cosine test rules out an unreachable middle turn.
@inline function _dubins_three_turns(geometry, direction)
	(; distance, start_heading, goal_heading, sin_start, cos_start, sin_goal, cos_goal, cos_difference) = geometry
	turn_offset = direction * (sin_goal - sin_start)
	middle_cosine = (6 - distance^2 + 2cos_difference + 2distance * turn_offset) / 8
	abs(middle_cosine) <= 1 || return _infeasible_dubins_lengths(distance)
	middle = _dubins_angle(oftype(distance, 2π) - acos(middle_cosine))
	first = _dubins_angle(-direction * start_heading -
		atan(cos_start - cos_goal, distance - turn_offset) + middle / 2)
	last = _dubins_angle(direction * (goal_heading - start_heading) - first + middle)
	return (first, middle, last)
end

"""
	steer(dynamics::BicycleDynamics, x0, xf) -> Vector{ArcSegment}

Shortest forward path between two poses with bounded curvature (Dubins): at most three pieces, each a straight line or
an arc of minimal radius. The steering angle jumps between pieces.
"""
function steer(d::BicycleDynamics{T}, x0::SVector{3,T}, xf::SVector{3,T}) where {T}
	radius = min_turning_radius(d)
	dx, dy = xf[1] - x0[1], xf[2] - x0[2]
	distance = hypot(dx, dy) / radius
	bearing = atan(dy, dx)
	start_heading = _dubins_angle(x0[3] - bearing)
	goal_heading = _dubins_angle(xf[3] - bearing)
	sin_start, cos_start = sincos(start_heading)
	sin_goal, cos_goal = sincos(goal_heading)
	geometry = (; distance, start_heading, goal_heading, sin_start, cos_start,
		sin_goal, cos_goal, cos_difference = cos(start_heading - goal_heading))

	candidates = (
		(_dubins_same_turn(geometry, 1), (1, 0, 1)),
		(_dubins_same_turn(geometry, -1), (-1, 0, -1)),
		(_dubins_opposite_turn(geometry, 1), (1, 0, -1)),
		(_dubins_opposite_turn(geometry, -1), (-1, 0, 1)),
		(_dubins_three_turns(geometry, -1), (-1, 1, -1)),
		(_dubins_three_turns(geometry, 1), (1, -1, 1)),
	)
	best_length = T(Inf)
	best_lengths = (zero(T), zero(T), zero(T))
	best_turns = (0, 0, 0)
	for (lengths, turns) in candidates
		total = sum(lengths)
		if total < best_length
			best_length = total
			best_lengths = lengths
			best_turns = turns
		end
	end

	minimum_length = T(1e-9)
	path = Vector{ArcSegment{T}}(undef, count(length -> length > minimum_length, best_lengths))
	segment = 0
	for i in 1:3
		best_lengths[i] > minimum_length || continue
		segment += 1
		path[segment] = ArcSegment(T(best_turns[i]) / radius, best_lengths[i] * radius)
	end
	return path
end

"Pose at the end of a path of arcs that starts at `x`."
end_pose(x::SVector{3}, path) = foldl((p, a) -> propagate(p, a), path; init = x)

end
