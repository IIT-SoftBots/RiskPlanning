module NeighborFinders

using ..Geometry
using ..CollisionChecking
using StaticArrays
using NearestNeighbors
using RegionTrees
using LinearAlgebra

export NeighborFinder, KDTreeFinder, BruteTreeFinder, NTreeFinder
export update_finder!, find_neighbors_in_range!, find_nearest_neighbor
export make_kdtree_finder, make_brute_tree_finder, make_ntree_finder
export rand_dispersed_state
export EdgeCostCache, reset!, hascost, cost, setcost!, ensure_capacity!


# --- Neighbor Finding Abstraction ---

"""
    abstract type NeighborFinder{N, T} end

Abstract supertype for neighbor finding strategies (e.g., KD-Tree, Quadtree).
This allows the planner to be agnostic to the specific spatial data structure used.
"""
abstract type NeighborFinder{N, T} end

# --- Concrete Implementations ---

"""
    KDTreeFinder(states)

A high-performance neighbor finder using a `KDTree` from `NearestNeighbors.jl`.
It is efficient for general N-dimensional Euclidean searches but requires rebuilding
the tree for every new point added.
"""
struct KDTreeFinder{N,T} <: NeighborFinder{N, T}
    tree::KDTree{SVector{N,T}, Euclidean}
end
KDTreeFinder(states::AbstractVector{SVector{N,T}}) where {N,T} = KDTreeFinder(KDTree(states))

"""
    BruteTreeFinder(states)

A simple neighbor finder using `BruteTree` from `NearestNeighbors.jl`.
It performs a linear scan through all points and is mainly for debugging or for
problems with a very small number of nodes.
"""
struct BruteTreeFinder{N,T} <: NeighborFinder{N,T}
    tree::BruteTree{SVector{N,T}, Euclidean}
end
BruteTreeFinder(states::AbstractVector{SVector{N,T}}) where {N,T} = BruteTreeFinder(BruteTree(states))


"""
    NTreeFinder(workspace)

A high-performance finder for 2D problems using a N-tree from `RegionTrees.jl`.
It supports efficient incremental updates, making it suitable for planners that add
nodes one by one without rebuilding the entire structure.
"""
struct NTreeFinder{N,T,L} <: NeighborFinder{N,T}
    tree::Cell{Int, N, T, L} # Stores the index of the state
end
NTreeFinder(tree::Cell{I,N,T,L}) where {I<:Integer,N,T,L} = NTreeFinder{N,T,L}(tree)

# --- Finder Factory Functions ---

"""
    make_kdtree_finder(states, workspace) -> KDTreeFinder

A factory function that creates a `KDTreeFinder`.
The `workspace` argument is ignored but is part of the common factory signature.
"""
make_kdtree_finder(states::AbstractVector{<:SVector}, workspace) = KDTreeFinder(states)


"""
    make_brute_tree_finder(states, workspace) -> BruteTreeFinder

A factory function that creates a `BruteTreeFinder`.
"""
make_brute_tree_finder(states::AbstractVector{<:SVector}, workspace) = BruteTreeFinder(states)

"""
    make_ntree_finder(states, workspace) -> NTreeFinder

A factory function that creates and populates a `NTreeFinder` for 2D problems.
"""
function make_ntree_finder(states::AbstractVector{SVector{N,T}}, workspace::AxisAlignedBox{N,T}) where {N,T}
    # The root cell covers the whole workspace. Data `0` means empty leaf.
    root_cell = Cell(workspace.lo, workspace.hi .- workspace.lo, 0)
    finder = NTreeFinder(root_cell)

    # Insert each initial state into the tree.
    for (i, state) in enumerate(states)
        update_finder!(finder, state, i, states)
    end
    return finder
end

# --- Unified API for Planners ---

"""
    update_finder!(finder, new_state, new_idx, all_states) -> NeighborFinder

Updates the finder with a new state.
- For `KDTreeFinder` and `BruteTreeFinder`, this returns a new finder with a rebuilt tree.
- For `NTreeFinder`, this mutates the tree in-place and returns the same finder.
"""
function update_finder! end # Forward declaration

# Here we have to reconstruct the three
function update_finder!(finder::KDTreeFinder, new_state, new_idx, all_states)
    return KDTreeFinder(view(all_states, 1:new_idx))
end


function update_finder!(finder::BruteTreeFinder, new_state, new_idx, all_states)
    return BruteTreeFinder(view(all_states, 1:new_idx))
end

# Named function to avoid anonymous closure re-compilation in split!()
_zero_child_data(::Any, ::Any) = zero(Int)

# Here we can actually update it
function update_finder!(finder::NTreeFinder{N,T,L},
                        new_state::SVector{N,T},
                        new_idx::Int,
                        all_states::AbstractVector{SVector{N,T}}) where {N,T,L}
    leaf = findleaf(finder.tree, new_state)
    while leaf.data != 0
        old_idx = leaf.data
        old_state = all_states[old_idx]
        new_state == old_state && return finder # Do nothing if point already exists
        leaf.data = 0 # Mark this cell as an internal node
        split!(leaf, _zero_child_data) # Split, making all new children empty
        findleaf(leaf, old_state).data = old_idx # Re-insert old point
        leaf = findleaf(leaf, new_state) # Find new leaf for current point
    end
    leaf.data = new_idx # Store the new point's index
    return finder # Return the mutated finder
end

"""
    find_nearest_neighbor(finder, state, all_states) -> (Int, Float64)

Unified function to find the single nearest neighbor.
Returns a tuple of `(index, distance)`. Returns `(-1, Inf)` if the tree is empty.
"""
function find_nearest_neighbor end # Forward declaration

function find_nearest_neighbor(finder::Union{KDTreeFinder, BruteTreeFinder}, state::SVector, all_states::AbstractVector)
    isempty(finder.tree.data) && return -1, Inf
    return nn(finder.tree, state)
end

function find_nearest_neighbor(finder::NTreeFinder{N,T}, state::SVector{N,T}, all_states::AbstractVector) where {N,T}
    isleaf(finder.tree) && finder.tree.data == 0 && return -1, typemax(T)
    best_idx, min_dist_sq = _find_nearest_recursive(finder.tree, state, all_states, -1, typemax(T))
    return best_idx, sqrt(min_dist_sq)
end

# This one is called a lot, we should understand why
"""
    find_neighbors_in_range!(results, finder, state, radius, all_states)

Unified, in-place function to find all neighbors within a given `radius`.
The indices of the neighbors are pushed into the `results` vector.
"""
function find_neighbors_in_range! end # Forward declaration

function find_neighbors_in_range!(results::Vector{Int}, finder::KDTreeFinder, state::SVector, radius::Real, all_states::AbstractVector)
    empty!(results)
    neighbors = inrange(finder.tree, state, radius)
    append!(results, neighbors)
    return
end

# In-place linear scan for BruteTree: avoids the allocation from inrange()
function find_neighbors_in_range!(results::Vector{Int}, finder::BruteTreeFinder{N,T}, state::SVector{N,T}, radius::Real, all_states::AbstractVector) where {N,T}
    empty!(results)
    r_sq = T(radius)^2
    data = finder.tree.data
    @inbounds for i in eachindex(data)
        dist_sq = sum(abs2, data[i] - state)
        if dist_sq <= r_sq
            push!(results, i)
        end
    end
    return
end

function find_neighbors_in_range!(results::Vector{Int}, finder::NTreeFinder{N,T}, state::SVector{N,T}, radius::Real, all_states::AbstractVector) where {N,T}
    empty!(results)
    
    # Pre-calculate squared radius to avoid sqrt() inside the leaf check
    r_sq = T(radius)^2
    
    # We still need the ball for the box intersection checks
    query_ball = Ball(state, T(radius))
    
    # Start recursion from the root
    _query_recursive!(finder.tree, state, r_sq, query_ball, results, all_states)
    
    return
end

function _query_recursive!(cell::Cell{Int, N, T, L},
                           state::SVector{N, T},
                           r_sq::T,
                           query_ball::Ball{N, T},
                           results::Vector{Int},
                           all_states::AbstractVector{SVector{N, T}}) where {N, T, L}

    # If the ball doesn't hit this cell, ignore it and all its children.
    if !intersects(query_ball, cell.boundary)
        return
    end

    if isleaf(cell)
        # 2. Leaf Logic
        if cell.data != 0
            # Retrieve state (avoid bounds check with @inbounds)
            @inbounds neighbor_state = all_states[cell.data]
            
            # Use Squared Distance to avoid sqrt()

            @inbounds begin
                v = all_states[cell.data] - state
                dist_sq::T = sum(abs2, v)
            end
            
            if dist_sq <= r_sq
                push!(results, cell.data)
            end
        end
    else
        # RegionTrees.children(cell) returns a StaticArray or Tuple.
        # Iterating over it is allocation-free.
        for child in children(cell)
            _query_recursive!(child, state, r_sq, query_ball, results, all_states)
        end
    end
end

"""
    rand_dispersed_state(checker, workspace, finder, k, all_states)

Generates `k` collision-free samples and returns the one that is farthest
from any existing node in the tree, promoting exploration. If k=1, this is
equivalent to standard uniform sampling.
"""
function rand_dispersed_state(cc::CollisionChecker, ss::AxisAlignedBox, finder::NeighborFinder, k::Int, all_states::AbstractVector)
    k == 1 && return rand_free_state(cc, ss) # Optimization for uniform case
    best_sample = rand_free_state(cc, ss)
    _, max_dist = find_nearest_neighbor(finder, best_sample, all_states)
    for _ in 2:k
        candidate_sample = rand_free_state(cc, ss)
        _, dist = find_nearest_neighbor(finder, candidate_sample, all_states)
        if dist > max_dist
            max_dist = dist
            best_sample = candidate_sample
        end
    end
    return best_sample
end

@inline function child_key_sq(child, qp::SVector)
    ctr = SVector(RegionTrees.center(child.boundary))  # make sure this is non-alloc
    return sum(abs2, qp - ctr)
end

@inline function child_order(cell::RegionTrees.Cell{Int,N,T,L}, qp::SVector{N,T}) where {N,T,L}
    ch = children(cell)                               # NTuple{L,Cell}
    d  = ntuple(i -> child_key_sq(ch[i], qp), Val(L)) # NTuple{L,T}
    perm = sortperm(SVector{L,T}(d))                  # SVector{L,Int}
    return ntuple(i -> ch[perm[i]], Val(L))           # NTuple{L,Cell}
end

# --- Internal N-tree Helpers ---
function _dist_sq_to_box(p::SVector{N,T}, box::RegionTrees.HyperRectangle{N,T}) where {N,T}
    dist_sq = zero(T)
    @inbounds for i in 1:N
        if p[i] < box.origin[i]
            dist_sq += (box.origin[i] - p[i])^2
        elseif p[i] > box.origin[i] + box.widths[i]
            dist_sq += (p[i] - (box.origin[i] + box.widths[i]))^2
        end
    end
    return dist_sq
end

"""
    _find_nearest_recursive(cell, query_point, all_states, best_idx, min_dist_sq) -> (best_idx, min_dist_sq)

Returns a tuple to avoid heap-allocating Ref objects. The compiler keeps
the returned tuple on the stack across recursive calls.
"""
@inline function _find_nearest_recursive(
    cell::Cell{Int,N,T,L},
    query_point::SVector{N,T},
    all_states,
    best_idx::Int,
    min_dist_sq::T
) where {N,T,L}

    if isleaf(cell)
        if cell.data != 0
            @inbounds begin
                v = all_states[cell.data] - query_point
                dist_sq = sum(abs2, v)
            end
            if dist_sq < min_dist_sq
                min_dist_sq = dist_sq
                best_idx = cell.data
            end
        end
        return best_idx, min_dist_sq
    end

    _dist_sq_to_box(query_point, cell.boundary) > min_dist_sq && return best_idx, min_dist_sq

    for child in children(cell)
        best_idx, min_dist_sq = _find_nearest_recursive(child, query_point, all_states, best_idx, min_dist_sq)
    end
    return best_idx, min_dist_sq
end

# Dense (array-backed) cache for edge costs keyed by node index (Int)
mutable struct EdgeCostCache{T}
    vals::Vector{T}         # cached values
    stamp::Vector{UInt32}   # stamp per index
    epoch::UInt32           # current epoch
end

function EdgeCostCache{T}(n::Int) where {T}
    EdgeCostCache{T}(fill(zero(T), n), fill(UInt32(0), n), UInt32(1))
end

@inline function reset!(c::EdgeCostCache)
    c.epoch += UInt32(1)
    if c.epoch == UInt32(0)           # overflow safety: very rare
        fill!(c.stamp, UInt32(0))
        c.epoch = UInt32(1)
    end
    return nothing
end

@inline hascost(c::EdgeCostCache, i::Int) = (@inbounds c.stamp[i] == c.epoch)

@inline cost(c::EdgeCostCache{T}, i::Int) where {T} = (@inbounds c.vals[i])

@inline function setcost!(c::EdgeCostCache{T}, i::Int, v::T) where {T}
    @inbounds begin
        c.vals[i]  = v
        c.stamp[i] = c.epoch
    end
    return nothing
end

# Grow if needed (when node_count increases)
function ensure_capacity!(c::EdgeCostCache{T}, n::Int) where {T}
    if length(c.vals) < n
        old = length(c.vals)
        resize!(c.vals, n)
        resize!(c.stamp, n)
        fill!(view(c.vals, old+1:n), zero(T))
        fill!(view(c.stamp, old+1:n), UInt32(0))
    end
    return nothing
end

end