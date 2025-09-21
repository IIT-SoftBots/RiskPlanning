module Dynamics

using StaticArrays
using LinearAlgebra

export DifferentialDynamics, CostFunctional
export SingleIntegratorDynamics, propagate
export SteeringBVP, SteeringConstraints, BoundedControlNorm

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

end 