module NeighborFinders

using ..Geometry
using ..CollisionChecking
using StaticArrays
using NearestNeighbors
using RegionTrees
using LinearAlgebra

export NeighborFinder, KDTreeFinder, BruteTreeFinder, QuadtreeFinder
export update_finder!, find_neighbors_in_range!, find_nearest_neighbor
export make_kdtree_finder, make_brute_tree_finder, make_quadtree_finder
export rand_dispersed_state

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
    QuadtreeFinder(workspace)

A high-performance finder for 2D problems using a Quadtree from `RegionTrees.jl`.
It supports efficient incremental updates, making it suitable for planners that add
nodes one by one without rebuilding the entire structure.
"""
struct QuadtreeFinder{N,T} <: NeighborFinder{N,T}
    tree::Cell{Int, N, T} # Stores the index of the state
end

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

# TODO here we can generalize it to N-trees, octotrees should be enough
"""
    make_quadtree_finder(states, workspace) -> QuadtreeFinder

A factory function that creates and populates a `QuadtreeFinder` for 2D problems.
"""
function make_quadtree_finder(states::AbstractVector{SVector{N,T}}, workspace::AxisAlignedBox{N,T}) where {N,T}
    @assert N == 2 "QuadtreeFinder as implemented only supports 2D problems."
    # The root cell covers the whole workspace. Data `0` means empty leaf.
    root_cell = Cell(workspace.lo, workspace.hi .- workspace.lo, 0)
    finder = QuadtreeFinder{N,T}(root_cell)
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
- For `QuadtreeFinder`, this mutates the tree in-place and returns the same finder.
"""
function update_finder! end # Forward declaration

# Here we have to reconstruct the three
function update_finder!(finder::KDTreeFinder, new_state, new_idx, all_states)
    return KDTreeFinder(view(all_states, 1:new_idx))
end


function update_finder!(finder::BruteTreeFinder, new_state, new_idx, all_states)
    return BruteTreeFinder(view(all_states, 1:new_idx))
end

# Here we can actually update it
# TODO here we can generalize it to N-trees, octotrees should be enough 
function update_finder!(finder::QuadtreeFinder, new_state, new_idx, all_states)
    leaf = findleaf(finder.tree, new_state)
    while leaf.data != 0
        old_idx = leaf.data
        old_state = all_states[old_idx]
        new_state == old_state && return finder # Do nothing if point already exists
        leaf.data = 0 # Mark this cell as an internal node
        split!(leaf, (c, I) -> 0) # Split, making all new children empty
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

# TODO here we can generalize it to N-trees, octotrees should be enough
function find_nearest_neighbor(finder::QuadtreeFinder{N,T}, state::SVector{N,T}, all_states::AbstractVector) where {N,T}
    isleaf(finder.tree) && finder.tree.data == 0 && return -1, typemax(T)
    best_idx = [-1]
    min_dist_sq = [typemax(T)]
    _find_nearest_recursive!(finder.tree, state, all_states, best_idx, min_dist_sq)
    return best_idx[1], sqrt(min_dist_sq[1])
end

# This one is called a lot, we should understand why
"""
    find_neighbors_in_range!(results, finder, state, radius, all_states)

Unified, in-place function to find all neighbors within a given `radius`.
The indices of the neighbors are pushed into the `results` vector.
"""
function find_neighbors_in_range! end # Forward declaration

function find_neighbors_in_range!(results::Vector{Int}, finder::Union{KDTreeFinder, BruteTreeFinder}, state::SVector, radius::Real, all_states::AbstractVector)
    empty!(results)
    neighbors = inrange(finder.tree, state, radius)
    append!(results, neighbors)
    return
end

# TODO here we can generalize it to N-trees, octotrees should be enough
# TODO check here cause it seems its the actual bottleneck
function find_neighbors_in_range!(results::Vector{Int}, finder::QuadtreeFinder{N,T}, state::SVector{N,T}, radius::Real, all_states::AbstractVector) where {N,T}
    empty!(results)
    
    # Pre-calculate squared radius to avoid sqrt() inside the leaf check
    r_sq = T(radius)^2
    
    # We still need the ball for the box intersection checks
    query_ball = Ball(state, T(radius))
    
    # Start recursion from the root
    _query_recursive!(finder.tree, state, r_sq, query_ball, results, all_states)
    
    return
end

function _query_recursive!(cell, state, r_sq, query_ball, results, all_states)
    # 1. Pruning Check
    # If the ball doesn't hit this cell, ignore it and all its children.
    # Note: intersects() is fast for Ball vs Box.
    if !intersects(query_ball, cell.boundary)
        return
    end

    if isleaf(cell)
        # 2. Leaf Logic
        if cell.data != 0
            # Retrieve state (avoid bounds check with @inbounds if you trust your logic)
            @inbounds neighbor_state = all_states[cell.data]
            
            # Use Squared Distance to avoid sqrt()
            dist_sq = sum(abs2, neighbor_state - state)
            
            if dist_sq <= r_sq
                push!(results, cell.data)
            end
        end
    else
        # 3. Internal Node Logic (The bottleneck fix)
        # RegionTrees.children(cell) returns a StaticArray or Tuple.
        # Iterating over it is allocation-free.
        # Calling the function recursively uses the stack, avoiding Vector push! allocations.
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


# --- Internal Quadtree Helpers ---
# TODO here we can generalize it to N-trees, octotrees should be enough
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

function _find_nearest_recursive!(cell::Cell, query_point::SVector, all_states::AbstractVector, best_idx::Vector{Int}, min_dist_sq::Vector{T}) where {T}
    if isleaf(cell)
        if cell.data != 0 # If the leaf contains a point
            dist_sq = sum((all_states[cell.data] - query_point) .^ 2)
            if dist_sq < min_dist_sq[1]
                min_dist_sq[1] = dist_sq
                best_idx[1] = cell.data
            end
        end
        return
    end

    # Pruning
    _dist_sq_to_box(query_point, cell.boundary) > min_dist_sq[1] && return

    # Heuristic search order
    cell_children = children(cell)
    distances_sq = map(c -> sum((query_point - RegionTrees.center(c.boundary)).^2), cell_children)
    perm = sortperm(vec(distances_sq))

    # Iterate using the permutation on the original static array of children.
    # This avoids `vec` and intermediate allocations.
    for i in perm
        # Indexing into a StaticArray is efficient.
        _find_nearest_recursive!(cell_children[i], query_point, all_states, best_idx, min_dist_sq)
    end
end

end