module NeighborFinders

using ..Geometry
using ..CollisionChecking
using StaticArrays
using NearestNeighbors
using RegionTrees
using LinearAlgebra

export NeighborFinder, KDTreeFinder, BruteTreeFinder, NTreeFinder, BucketNTreeFinder
export update_finder!, delete_from_finder!, find_neighbors_in_range!, find_nearest_neighbor
export make_kdtree_finder, make_brute_tree_finder, make_ntree_finder, make_bucket_ntree_finder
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
struct KDTreeFinder{N,T,K<:KDTree{SVector{N,T},Euclidean}} <: NeighborFinder{N,T}
    tree::K
end
KDTreeFinder{N,T}(tree::K) where {N,T,K<:KDTree{SVector{N,T},Euclidean}} = KDTreeFinder{N,T,K}(tree)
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

"""
    BucketNTreeFinder(workspace; bucket_capacity=16, max_depth=64)

A RegionTrees-backed N-tree whose leaves store buckets of stable integer ids.
This avoids the one-point-per-leaf split policy of `NTreeFinder` and supports
distinct ids at identical coordinates plus deletion for dynamic active sets.

Allocation behavior:
- Warmed nearest and radius queries are intended to be allocation-free when the
  caller-provided result buffer has sufficient capacity.
- Insertion into an existing leaf bucket is allocation-free while that bucket has
  spare capacity.
- Splitting a leaf still allocates because RegionTrees represents each child as
  a mutable heap-allocated `Cell`, and this implementation also creates one
  bucket vector per child. The purpose of bucketed leaves is therefore not to
  eliminate RegionTrees split allocations, but to make splits much less frequent
  than the original one-point-per-leaf `NTreeFinder` policy.
"""
struct BucketNTreeFinder{N,T,L} <: NeighborFinder{N,T}
	tree::Cell{Vector{Int}, N, T, L}
	bucket_capacity::Int
	max_depth::Int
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

"""
    make_bucket_ntree_finder(states, workspace; bucket_capacity=16, max_depth=64)

Create a bucketed, deletion-capable N-tree finder. The returned finder uses
the same planner-facing nearest/radius API as the other finders, while storing
stable external ids in each leaf bucket.

`bucket_capacity` controls the main allocation/performance tradeoff. Larger
buckets reduce RegionTrees `split!` calls and therefore reduce child-`Cell`
allocation, at the cost of scanning more ids inside each visited leaf. In low
dimensions, small buckets such as 8 or 16 are usually a good starting point.

`max_depth` prevents pathological subdivision for nearly identical points. If a
leaf reaches this depth, further points remain in the bucket even when capacity
is exceeded. Exact duplicate coordinates also remain together because no amount
of spatial subdivision can separate them.
"""
function make_bucket_ntree_finder(
	states::AbstractVector{SVector{N,T}},
	workspace::AxisAlignedBox{N,T};
	bucket_capacity::Int=16,
	max_depth::Int=64,
) where {N,T}
	bucket_capacity > 0 || throw(ArgumentError("bucket_capacity must be positive"))
	max_depth >= 0 || throw(ArgumentError("max_depth must be non-negative"))
	root_cell = Cell(workspace.lo, workspace.hi .- workspace.lo, Int[])
	finder = BucketNTreeFinder(root_cell, bucket_capacity, max_depth)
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

"""
    delete_from_finder!(finder, state, idx, all_states) -> Bool

Remove `idx` from a dynamic finder. Returns `true` when the id was present.
Finders without deletion support should not implement this method.
"""
function delete_from_finder! end # Forward declaration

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

_empty_child_bucket_data(::Any, ::Any) = Int[]

@inline function _cell_depth(cell::Cell)
	depth = 0
	while parent(cell) !== nothing
		depth += 1
		cell = parent(cell)
	end
	return depth
end

@inline function _in_boundary(point::SVector{N,T}, boundary::RegionTrees.HyperRectangle{N,T}) where {N,T}
	@inbounds for i in 1:N
		lo = boundary.origin[i]
		hi = lo + boundary.widths[i]
		(lo <= point[i] <= hi) || return false
	end
	return true
end

@inline function _bucket_can_split(
	finder::BucketNTreeFinder,
	leaf::Cell{Vector{Int}},
	new_state::SVector,
	all_states::AbstractVector,
)
	_cell_depth(leaf) < finder.max_depth || return false
	# Exact duplicates cannot be separated by additional subdivision.
	for idx in leaf.data
		@inbounds all_states[idx] == new_state || return true
	end
	return false
end

function update_finder!(
	finder::BucketNTreeFinder{N,T,L},
	new_state::SVector{N,T},
	new_idx::Int,
	all_states::AbstractVector{SVector{N,T}},
) where {N,T,L}
	_in_boundary(new_state, finder.tree.boundary) || throw(ArgumentError("state is outside finder workspace"))
	leaf = findleaf(finder.tree, new_state)

	# Splitting allocates RegionTrees child Cells plus child bucket vectors. Keep
	# it rare by splitting only when a bucket is full and subdivision can actually
	# separate at least one existing point from the new point.
	while length(leaf.data) >= finder.bucket_capacity && _bucket_can_split(finder, leaf, new_state, all_states)
		old_ids = leaf.data
		leaf.data = Int[]
		split!(leaf, _empty_child_bucket_data)
		for old_idx in old_ids
			@inbounds old_state = all_states[old_idx]
			push!(findleaf(leaf, old_state).data, old_idx)
		end
		leaf = findleaf(leaf, new_state)
	end

	for idx in leaf.data
		idx == new_idx && return finder
	end
	push!(leaf.data, new_idx)
	return finder
end

function delete_from_finder!(
	finder::BucketNTreeFinder{N,T,L},
	state::SVector{N,T},
	idx::Int,
	all_states::AbstractVector{SVector{N,T}},
) where {N,T,L}
	_in_boundary(state, finder.tree.boundary) || return false
	leaf = findleaf(finder.tree, state)
	pos = findfirst(==(idx), leaf.data)
	pos === nothing && return false
	deleteat!(leaf.data, pos)
	return true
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
    # Start with a nearby upper bound so the search can prune from the root.
    # Keep the original traversal order to give equidistant neighbors the same tie-break.
    initial_bound = typemax(T)
    if _in_boundary(state, finder.tree.boundary)
        leaf = findleaf(finder.tree, state)
        if leaf.data != 0
            @inbounds initial_bound = sum(abs2, all_states[leaf.data] - state)
        end
    end
    best_idx, min_dist_sq = _find_nearest_recursive(finder.tree, state, all_states, -1, initial_bound)
	return best_idx, sqrt(min_dist_sq)
end

function find_nearest_neighbor(finder::BucketNTreeFinder{N,T}, state::SVector{N,T}, all_states::AbstractVector) where {N,T}
	best_idx, min_dist_sq = _find_nearest_bucket_recursive(finder.tree, state, all_states, -1, typemax(T))
	best_idx == -1 && return -1, typemax(T)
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
    inrange!(results, finder.tree, state, radius)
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

function find_neighbors_in_range!(results::Vector{Int}, finder::BucketNTreeFinder{N,T}, state::SVector{N,T}, radius::Real, all_states::AbstractVector) where {N,T}
	empty!(results)
	r_sq = T(radius)^2
	query_ball = Ball(state, T(radius))
	_query_bucket_recursive!(finder.tree, state, r_sq, query_ball, results, all_states)
	return
end

function _query_bucket_recursive!(
	cell::Cell{Vector{Int}, N, T, L},
	state::SVector{N, T},
	r_sq::T,
	query_ball::Ball{N, T},
	results::Vector{Int},
	all_states::AbstractVector{SVector{N, T}},
) where {N, T, L}
	intersects(query_ball, cell.boundary) || return

	if isleaf(cell)
		for idx in cell.data
			@inbounds begin
				v = all_states[idx] - state
				dist_sq::T = sum(abs2, v)
			end
			dist_sq <= r_sq && push!(results, idx)
		end
	else
		for child in children(cell)
			_query_bucket_recursive!(child, state, r_sq, query_ball, results, all_states)
		end
	end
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
            if dist_sq < min_dist_sq || (best_idx == -1 && dist_sq == min_dist_sq && isfinite(dist_sq))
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

@inline function _find_nearest_bucket_recursive(
	cell::Cell{Vector{Int},N,T,L},
	query_point::SVector{N,T},
	all_states,
	best_idx::Int,
	min_dist_sq::T,
) where {N,T,L}
	if isleaf(cell)
		for idx in cell.data
			@inbounds begin
				v = all_states[idx] - query_point
				dist_sq = sum(abs2, v)
			end
			if dist_sq < min_dist_sq || (dist_sq == min_dist_sq && (best_idx == -1 || idx < best_idx))
				min_dist_sq = dist_sq
				best_idx = idx
			end
		end
		return best_idx, min_dist_sq
	end

	_dist_sq_to_box(query_point, cell.boundary) > min_dist_sq && return best_idx, min_dist_sq

	for child in children(cell)
		best_idx, min_dist_sq = _find_nearest_bucket_recursive(child, query_point, all_states, best_idx, min_dist_sq)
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
