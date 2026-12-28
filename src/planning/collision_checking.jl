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

# TODO we can probably make this better
"""
    CollisionChecker(obstacles::Vector{<:SimpleConvexSet})

A container for all obstacles in the environment. Provides methods to check for collisions.
"""
struct CollisionChecker{N,T} <: AbstractCollisionChecker
    # Store each concrete type in its own vector
    boxes::Vector{AxisAlignedBox{N, T}}
    balls::Vector{Ball{N, T}}
end

# Method 1: For when you ONLY have AxisAlignedBoxes
function CollisionChecker(obstacles::Vector{AxisAlignedBox{N,T}}) where {N,T}
    # This is now fully type-stable. No sorting or filtering is needed.
    return CollisionChecker{N,T}(obstacles, Ball{N,T}[])
end

# Method 2: For when you ONLY have Balls
function CollisionChecker(obstacles::Vector{Ball{N,T}}) where {N,T}
    return CollisionChecker{N,T}(AxisAlignedBox{N,T}[], obstacles)
end

# Constructor, whatever if it is not performant for our usecase
function CollisionChecker(obstacles::Vector{<:SimpleConvexSet})

    if isempty(obstacles)
        # We can return a default empty checker. The types don't matter much if it's empty.
        return CollisionChecker{Any, Any}([], [])
    end

    # Infer N and T from the first element
    first_obs = first(obstacles)
    N = dimension(first_obs)
    T = eltype(isa(first_obs, AxisAlignedBox) ? first_obs.lo : first_obs.c)
    
    boxes = AxisAlignedBox{N, T}[obs for obs in obstacles if isa(obs, AxisAlignedBox)]
    balls = Ball{N, T}[obs for obs in obstacles if isa(obs, Ball)]

    return CollisionChecker(boxes, balls)
end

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
