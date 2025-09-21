module CollisionChecking

using ..Geometry
using ..Dynamics
using StaticArrays
using LinearAlgebra
using RegionTrees: HyperRectangle

export CollisionChecker, Goal, GoalState
export is_free_state, is_free_motion, rand_free_state, intersects, sweep_intersecting


"""
    CollisionChecker(obstacles::Vector{<:SimpleConvexSet})

A container for all obstacles in the environment. Provides methods to check for collisions.
"""
struct CollisionChecker{N,T}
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


"Checks if a single state `x` is in free space."
function is_free_state(cc::CollisionChecker, x::S) where {S <: AbstractVector{<:Number}}
    # Iterate over the field names (:boxes, :balls, etc.)
    for name in fieldnames(typeof(cc))
        obstacle_vector = getfield(cc, name)
        for obs in obstacle_vector
            if is_colliding_state(obs, x)
                return false 
            end
        end
    end
    return true
end
# Function barrier to specialize
is_colliding_state(set::SimpleConvexSet, x::AbstractVector) = x in set

"Checks if a straight-line motion between `x0` and `xf` is collision-free."
function is_free_motion(cc::CollisionChecker, x0::S, xf::S) where {S <: AbstractVector{<:Number}}
    # Iterate over the field names of the CollisionChecker struct (e.g., :boxes, :balls)
    for name in fieldnames(typeof(cc))
        obstacle_vector = getfield(cc, name)
        for obs in obstacle_vector
            if _is_motion_colliding(obs, x0, xf)
                return false
            end
        end
    end
    return true
end

"Checks if a straight-line motion is free by checking against a single obstacle."
function _is_motion_colliding(obstacle::SimpleConvexSet, x0, xf)
    return sweep_intersecting(obstacle, x0, xf)
end

function sweep_intersecting(B::Ball, x0::S, xf::S) where {S <: AbstractVector{<:Number}}
    x0 in B && return true
    xf in B && return true
    d = xf - x0
    oc = x0 - B.c
    a = dot(d, d)
    b = 2 * dot(oc, d)
    c = dot(oc, oc) - B.r^2
    discriminant = b^2 - 4*a*c
    if discriminant < 0
        return false # No real intersection
    end
    # Check if intersection lies on the segment [0, 1]
    sqrt_d = sqrt(discriminant)
    t1 = (-b - sqrt_d) / (2a)
    t2 = (-b + sqrt_d) / (2a)
    return (0 <= t1 <= 1) || (0 <= t2 <= 1)
end

function sweep_intersecting(B::AxisAlignedBox{N,T}, x0::S, xf::S) where {N,T,S <: AbstractVector{T}}
    d = xf - x0
    t_near = T(0.0)
    t_far = T(1.0)

    for i in 1:N
        # If the ray is parallel to the slab
        if abs(d[i]) < 1e-9
            # If the start point is not inside the slab, it's a miss
            if x0[i] < B.lo[i] || x0[i] > B.hi[i]
                return false
            end
            # Otherwise, this slab doesn't constrain the intersection
        else
            # Calculate intersection times with the slab planes
            t1 = (B.lo[i] - x0[i]) / d[i]
            t2 = (B.hi[i] - x0[i]) / d[i]

            # Ensure t1 is the entrance time and t2 is the exit time
            if t1 > t2
                t1, t2 = t2, t1
            end

            # Update the overall intersection interval
            t_near = max(t_near, t1)
            t_far = min(t_far, t2)

            # If the interval is invalid, there's no collision
            if t_near > t_far
                return false
            end
        end
    end

    # If the intersection interval is valid, a collision occurs.
    return true
end


"Samples a random state from the workspace `ss` that is collision-free."
function rand_free_state(cc::CollisionChecker, ss::AxisAlignedBox)
    while true
        x = rand(ss)
        is_free_state(cc, x) && return x
    end
end

"""
    intersects(ball::Ball, box::AxisAlignedBox) -> Bool

Checks if a sphere and an axis-aligned box overlap.
"""
function intersects(ball::Ball{N,T}, box::AxisAlignedBox{N,T}) where {N,T}
    # Find the squared distance from the sphere's center to the closest point in the box
    dist_squared = T(0)
    for i in 1:N
        # Find the closest coordinate on the box's axis i
        box_coord = max(box.lo[i], min(ball.c[i], box.hi[i]))
        dist_squared += (ball.c[i] - box_coord)^2
    end
    return dist_squared <= ball.r^2
end
intersects(box::AxisAlignedBox, ball::Ball) = intersects(ball, box)

"""
    intersects(ball::Ball, rect::HyperRectangle) -> Bool

An adapter method that allows checking for intersections between our custom `Ball`
and the `HyperRectangle` type used by `RegionTrees.jl`. It works by converting
the `HyperRectangle` to our internal `AxisAlignedBox` and reusing the existing logic.
"""
function intersects(ball::Ball{N,T}, rect::HyperRectangle{N,T}) where {N,T}
    # Convert the HyperRectangle's {origin, widths} representation
    # to our {lo, hi} representation.
    box = AxisAlignedBox(rect.origin, rect.origin .+ rect.widths)
    
    # Call the already-existing, efficient method.
    return intersects(ball, box)
end

"""
    intersects(b1::AxisAlignedBox, b2::AxisAlignedBox) -> Bool
"""
function intersects(b1::AxisAlignedBox{N,T}, b2::AxisAlignedBox{N,T}) where {N,T}
    # For each axis, check if the boxes are separated. If they are on any axis, no overlap.
    for i in 1:N
        if b1.hi[i] < b2.lo[i] || b1.lo[i] > b2.hi[i]
            return false
        end
    end
    return true # No separating axis found, so they overlap.
end

"""
    intersects(b1::Ball, b2::Ball) -> Bool
"""
intersects(b1::Ball, b2::Ball) = norm(b1.c - b2.c) <= b1.r + b2.r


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