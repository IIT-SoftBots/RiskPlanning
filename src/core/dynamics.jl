module Dynamics

using StaticArrays
using LinearAlgebra

export DifferentialDynamics, CostFunctional, edge_lower_bound
export SingleIntegratorDynamics, propagate
export SteeringBVP, SteeringConstraints, BoundedControlNorm
export BicycleDynamics, ArcSegment, steer, biarc, arc_line_arc, end_pose, path_length, truncate_path, path_curvature, steer_angle, min_turning_radius
export pose_compose, pose_difference, twist_translation, rotation
export ArcPath, TimedPath, state_at, space_time_path, unit_speed_path, duration, BoundedSpeed

# --- Abstract Types ---

"Abstract type for robot dynamics models `ẋ = f(x, u)`."
abstract type DifferentialDynamics end

"Abstract type for cost functionals `J = L(x, u)` to be minimized."
abstract type CostFunctional end

"A lower bound on the cost of the edge from `a` to `b`, cheap to compute. Costs are never negative."
edge_lower_bound(::CostFunctional, a, b) = zero(eltype(a))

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

"Steering constraint of a robot that moves in any direction at a speed of at most `vmax`, by at most `reach` seconds."
struct BoundedSpeed{T} <: SteeringConstraints
	vmax::T
	reach::T
end

include("poses.jl")
include("paths.jl")
include("dubins.jl")
include("biarcs.jl")

end
