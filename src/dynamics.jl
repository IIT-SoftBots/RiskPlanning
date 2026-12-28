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

"""
	steer(dynamics::BicycleDynamics, x0, xf) -> Vector{ArcSegment}

Shortest forward path between two poses with bounded curvature (Dubins): at most three pieces, each a straight line or
an arc of minimal radius. The steering angle jumps between pieces.
"""
function steer(d::BicycleDynamics{T}, x0::SVector{3, T}, xf::SVector{3, T}) where {T}
	r = min_turning_radius(d)
	Δx, Δy = xf[1] - x0[1], xf[2] - x0[2]
	D = hypot(Δx, Δy) / r
	φ = atan(Δy, Δx)
	m(a) = (b = mod2pi(a); b > 2π - 1e-9 ? zero(b) : b)
	α, β = m(x0[3] - φ), m(xf[3] - φ)
	(sa, ca), (sb, cb), cab = sincos(α), sincos(β), cos(α - β)
	best, word = T(Inf), (zero(T), zero(T), zero(T), 0, 0, 0)
	function try_word(t, p, q, a, b, c)
		if t + p + q < best
			best, word = t + p + q, (t, p, q, a, b, c)
		end
	end
	# TODO think about this and understand
	h = 2 + D^2 - 2cab + 2D * (sa - sb) # left, straight, left
	h >= 0 && (w = atan(cb - ca, D + sa - sb); try_word(m(w - α), sqrt(h), m(β - w), 1, 0, 1))
	h = 2 + D^2 - 2cab + 2D * (sb - sa) # right, straight, right
	h >= 0 && (w = atan(ca - cb, D - sa + sb); try_word(m(α - w), sqrt(h), m(w - β), -1, 0, -1))
	h = -2 + D^2 + 2cab + 2D * (sa + sb) # left, straight, right
	h >= 0 && (p = sqrt(h); w = atan(-ca - cb, D + sa + sb) - atan(-T(2), p); try_word(m(w - α), p, m(w - β), 1, 0, -1))
	h = -2 + D^2 + 2cab - 2D * (sa + sb) # right, straight, left
	h >= 0 && (p = sqrt(h); w = atan(ca + cb, D - sa - sb) - atan(T(2), p); try_word(m(α - w), p, m(β - w), -1, 0, 1))
	h = (6 - D^2 + 2cab + 2D * (sa - sb)) / 8 # right, left, right
	abs(h) <= 1 && (p = m(2π - acos(h)); t = m(α - atan(ca - cb, D - sa + sb) + p / 2); try_word(t, p, m(α - β - t + p), -1, 1, -1))
	h = (6 - D^2 + 2cab + 2D * (sb - sa)) / 8 # left, right, left
	abs(h) <= 1 && (p = m(2π - acos(h)); t = m(-α - atan(ca - cb, D + sa - sb) + p / 2); try_word(t, p, m(β - α - t + p), 1, -1, 1))
	return [ArcSegment(T(word[k + 3]) / r, word[k] * r) for k in 1:3 if word[k] > 1e-9]
end

"Pose at the end of a path of arcs that starts at `x`."
end_pose(x::SVector{3}, path) = foldl((p, a) -> propagate(p, a), path; init = x)

end
