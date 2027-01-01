module Geometry

using StaticArrays
using LinearAlgebra

export SimpleConvexSet, AxisAlignedBox, Ball, SetComplement
export ConvexPolygon, RoundedPolygon, CompoundShape, box_polygon, regular_polygon, disk, capsule, translate, rounded, outer_polygon
export edge, outer_normal, corner_cone, cross2, support, reach, bounding_radius, minkowski_difference, difference_hull!, parts
export intersects, sweep_intersecting, overlap, side_normals
export dimension, area

"""
    abstract type SimpleConvexSet end

An abstract type for simple convex geometric primitives.
"""
abstract type SimpleConvexSet end

"""
    AxisAlignedBox(lo::SVector{N,T}, hi::SVector{N,T})

A `N`-dimensional hyperrectangle defined by its lower (`lo`) and upper (`hi`) corner coordinates.
"""
struct AxisAlignedBox{N,T} <: SimpleConvexSet
    lo::SVector{N,T}
    hi::SVector{N,T}
end
Base.in(x::SVector, B::AxisAlignedBox) = all(B.lo .<= x .<= B.hi)
Base.rand(B::AxisAlignedBox) = B.lo .+ (B.hi .- B.lo) .* rand(typeof(B.lo))
dimension(::AxisAlignedBox{N}) where {N} = N
area(B::AxisAlignedBox) = prod(B.hi - B.lo)

"""
    Ball(c::SVector{N,T}, r::T)

A `N`-dimensional hypersphere defined by its center (`c`) and radius (`r`).
"""
struct Ball{N,T} <: SimpleConvexSet
    c::SVector{N,T}
    r::T
end
Base.in(x::SVector, B::Ball) = norm(x - B.c) <= B.r
Base.rand(B::Ball) = (x = B.c + 2*B.r*(rand(typeof(B.c)) .- 0.5); x in B ? x : rand(B)) # Rejection sampling
dimension(::Ball{N}) where {N} = N
area(B::Ball{2}) = pi*B.r^2
area(B::Ball{3}) = 4/3*pi*B.r^3


"""
    SetComplement(set::S)

Represents the complement of a given set. Used for defining free space.
"""
struct SetComplement{S}
    set::S
end
Base.in(x, S::SetComplement) = !(x in S.set)

include("polygons.jl")
include("predicates.jl")

end # module Geometry
