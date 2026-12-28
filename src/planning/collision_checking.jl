module CollisionChecking

using ..Geometry
using ..RiskCostsDefinitions
using ..RiskComputation: halfspace_bound
using StaticArrays
using LinearAlgebra

export CollisionChecker, ChanceConstraintChecker, AbstractCollisionChecker
export is_free_state, is_free_motion, rand_free_state, is_probabilistically_feasible

# TODO we could probably find better collision checking algorithms, maybe enven continuous ones
# For example we could skip checking collisions for some obstacles, for example we could put obstacles in a N-tree aswell and check only those within radius ≈ segment_length + max_obstacle_radius of the segment midpoint
# TODO also maybe a functor design is better


# TODO: Add spatial index for obstacles (e.g., N-tree or grid) to accelerate
# collision checking in cluttered environments. Currently all obstacles are
# checked linearly in is_free_state / is_free_motion.

"Abstract supertype for all collision checking strategies."
abstract type AbstractCollisionChecker end

"""
    CollisionChecker{N,T}(obstacles)
    CollisionChecker(obstacles)

Certain obstacles, boxes and balls, that the robot must not touch. The short form reads dimension and number type from
the obstacles, so it needs at least one.
"""
struct CollisionChecker{N,T} <: AbstractCollisionChecker
    # one vector per concrete type, so that the checks are type stable
    boxes::Vector{AxisAlignedBox{N, T}}
    balls::Vector{Ball{N, T}}
end

function CollisionChecker{N,T}(obstacles::AbstractVector) where {N,T}
	checker = CollisionChecker{N,T}(AxisAlignedBox{N,T}[], Ball{N,T}[])
	foreach(o -> _add_obstacle!(checker, o), obstacles)
	return checker
end
_add_obstacle!(checker::CollisionChecker, box::AxisAlignedBox) = push!(checker.boxes, box)
_add_obstacle!(checker::CollisionChecker, ball::Ball) = push!(checker.balls, ball)
_add_obstacle!(::CollisionChecker, shape) = throw(ArgumentError("The collision checker knows boxes and balls, not $(typeof(shape))."))

CollisionChecker(boxes::Vector{AxisAlignedBox{N,T}}) where {N,T} = CollisionChecker{N,T}(boxes, Ball{N,T}[])
CollisionChecker(balls::Vector{Ball{N,T}}) where {N,T} = CollisionChecker{N,T}(AxisAlignedBox{N,T}[], balls)
function CollisionChecker(obstacles::Vector{<:SimpleConvexSet})
	isempty(obstacles) && throw(ArgumentError("The dimension of an empty scene is unknown; use CollisionChecker{N, T}(obstacles)."))
	return CollisionChecker{_dimension_and_type(first(obstacles))...}(obstacles)
end
_dimension_and_type(::Union{AxisAlignedBox{N,T}, Ball{N,T}}) where {N,T} = (N, T)
_dimension_and_type(shape) = throw(ArgumentError("The collision checker knows boxes and balls, not $(typeof(shape))."))

"""
    ChanceConstraintChecker

A checker that enforces both deterministic geometric constraints and probabilistic
chance constraints on the state.
"""
struct ChanceConstraintChecker{N, T, V<:AbstractVector{<:UncertainObstacle}} <: AbstractCollisionChecker
    deterministic_checker::CollisionChecker{N, T}
    uncertain_obstacles::V
    safety_threshold::T               # δ, e.g., 0.01 for 99% safety
end

"Does the state keep the bound on the collision probability with the uncertain obstacles below the threshold?"
is_probabilistically_feasible(checker::ChanceConstraintChecker, x::SVector) =
	halfspace_bound(checker.uncertain_obstacles, x) <= checker.safety_threshold

@inline function is_free_state(cc::CollisionChecker{N,T}, x::SVector{N,T}) where {N,T}
    @inbounds for obs in cc.boxes
        x in obs && return false
    end
    @inbounds for obs in cc.balls
        x in obs && return false
    end
    return true
end

@inline function is_free_motion(cc::CollisionChecker{N,T}, x0::SVector{N,T}, xf::SVector{N,T}) where {N,T}
    @inbounds for obs in cc.boxes
        sweep_intersecting(obs, x0, xf) && return false
    end
    @inbounds for obs in cc.balls
        sweep_intersecting(obs, x0, xf) && return false
    end
    return true
end

"""
    is_free_motion(checker::ChanceConstraintChecker, x0, xf)

For CC-RRT*, a motion is free if:
1. The path from x0 to xf is geometrically free (deterministic).
2. The destination state xf is probabilistically safe (chance constraint).
"""
function is_free_motion(cc::ChanceConstraintChecker, x0::S, xf::S) where {S}
    # 1. Deterministic Geometric Check (Sweep)
    if !is_free_motion(cc.deterministic_checker, x0, xf)
        return false
    end

    # 2. Probabilistic Feasibility Check (Endpoint Only)
    # The original CCRRT logic checks if the *new* node is feasible.
    return is_probabilistically_feasible(cc, xf)
end


"Samples a random state from the workspace `ss` that is collision-free."
function rand_free_state(cc::CollisionChecker, ss::AxisAlignedBox)
    while true
        x = rand(ss)
        is_free_state(cc, x) && return x
    end
end

rand_free_state(cc::ChanceConstraintChecker, ss::AxisAlignedBox) = rand_free_state(cc.deterministic_checker, ss)

end # module CollisionChecking
