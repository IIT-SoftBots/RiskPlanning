module CollisionChecking

using ..Geometry
import ..Geometry: intersects
using ..Dynamics
using ..RiskCostsDefinitions
using StaticArrays
using LinearAlgebra
using Distributions
using SpecialFunctions
using RegionTrees: HyperRectangle
using Infiltrator

export CollisionChecker, Goal, GoalState, ChanceConstraintChecker, AbstractCollisionChecker
export is_free_state, is_free_motion, rand_free_state, intersects, sweep_intersecting, is_probabilistically_feasible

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

"""
    is_probabilistically_feasible(checker::ChanceConstraintChecker, x_mean, P_state) -> Bool

Checks if a state distribution N(x_mean, P_state) satisfies the chance constraint.

This function implements a standard chance-constrained check using two key principles:
1.  **Half-Space Approximation:** For each uncertain obstacle (a ball), it finds the
    closest point on its boundary to the robot's mean position. It then conservatively
    approximates the entire collision region with the single linear half-space at that point.
2.  **Boole's Inequality:** It calculates the probability of violating each of these
    individual half-space constraints and sums them. This sum serves as a valid
    (though conservative) upper bound on the probability of colliding with *any* obstacle.
"""
function is_probabilistically_feasible(checker::ChanceConstraintChecker, x_mean::SVector)

    total_collision_prob_bound = 0.0
    for obs in checker.uncertain_obstacles
        # Combined covariance of the relative position (robot - obstacle)
        P_relative = get_shape_matrix(obs)
        # Mean of the relative position
        μ_relative = obs.mean - x_mean
        norm_μ_relative = norm(μ_relative)

        # --- Half-Space Approximation ---
        # `v` is the unit vector pointing from the robot's mean to the obstacle's mean.
        # This defines the normal of our conservative half-space constraint.
        v = μ_relative / norm_μ_relative
        
        # `d` is the signed distance from the robot's mean to the collision boundary along vector `v`.
        # A positive `d` means the robot mean is outside the obstacle ball.
        d = norm_μ_relative - obs.radius
        
        # Project the combined variance onto the direction `v` to get the 1D variance.
        sigma_d_sq = v' * P_relative * v
        
        # This is the probability that a 1D Gaussian N(d, sigma_d_sq) is less than 0.
        # It's the standard formula for a Gaussian CDF.
        prob_violating_halfspace = 0.5 * (1.0 - erf(d / (sqrt(2 * sigma_d_sq) + 1e-9)))
        
        total_collision_prob_bound += prob_violating_halfspace
    end
    
    # The state is feasible if the total upper-bounded probability is within the safety threshold.
    return total_collision_prob_bound <= checker.safety_threshold
end
#=
@generated function obstacle_vectors(cc::CollisionChecker)
    fields = fieldnames(CollisionChecker)
    # Build an expression returning a tuple (getfield(cc, :boxes), getfield(cc, :balls), ...)
    exprs = [:(getfield(cc, $(QuoteNode(f)))) for f in fields]
    return :(($(exprs...),))
end

@inline function is_free_state(cc::CollisionChecker{N,T}, x::SVector{N,T}) where {N,T}
    @inbounds for vec in obstacle_vectors(cc)
        for obs in vec
            x in obs && return false
        end
    end
    return true
end

@inline function is_free_motion(cc::CollisionChecker{N,T}, x0::SVector{N,T}, xf::SVector{N,T}) where {N,T}
    @inbounds for vec in obstacle_vectors(cc)
        for obs in vec
            sweep_intersecting(obs, x0, xf) && return false
        end
    end
    return true
end
=#

# The above is more general but allocates, we can work on that but it is not pressing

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

"""
    intersects(ball::Ball, rect::HyperRectangle) -> Bool

Checks if a sphere and a `HyperRectangle` (from `RegionTrees.jl`) overlap.
Inlined to avoid constructing an intermediate `AxisAlignedBox` on every call,
since this is invoked thousands of times during recursive N-tree queries.
"""
function intersects(ball::Ball{N,T}, rect::HyperRectangle{N,T}) where {N,T}
    # Compute squared distance from ball center to nearest point in the rect,
    # using the HyperRectangle's {origin, widths} representation directly.
    dist_squared = zero(T)
    @inbounds for i in 1:N
        lo_i = rect.origin[i]
        hi_i = lo_i + rect.widths[i]
        box_coord = max(lo_i, min(ball.c[i], hi_i))
        dist_squared += (ball.c[i] - box_coord)^2
    end
    return dist_squared <= ball.r^2
end

_get_bounding_ball(b::Ball) = b
_get_bounding_ball(b::AxisAlignedBox) = Ball((b.lo + b.hi) / 2, norm(b.hi - b.lo) / 2)

# --- Goal Definition ---

"Abstract type for goal regions."
abstract type Goal end

"""
    GoalState(center, radius)

Defines a spherical goal region.
"""
struct GoalState{N,T} <: Goal
    region::Ball{N,T}
end
GoalState(center::S, radius::T)  where {T,S <: AbstractVector{T}} = GoalState(Ball(center, radius))
Base.in(x::S, g::GoalState{N,T}) where {T,N,S <: AbstractVector{T}} = x in g.region
Base.rand(g::GoalState) = rand(g.region)

end # module CollisionChecking
