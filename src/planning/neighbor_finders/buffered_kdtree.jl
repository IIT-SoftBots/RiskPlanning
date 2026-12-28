"""
	BufferedKDTreeFinder

An append-only Euclidean index. A KD-tree covers a prefix of the points, and
queries scan the remaining insertions directly until the next rebuild. It comes
after `rebuild_batch` insertions, or later in a large tree: a rebuild of n points
costs about n log n and p waiting points cost p per query, which balances at p
of the order of sqrt(n).
Nearest-neighbor ties use the lowest point id. Radius queries return ids in
ascending order.
"""
mutable struct BufferedKDTreeFinder{N,T,K<:KDTree{SVector{N,T},Euclidean}} <: NeighborFinder{N,T}
	tree::K
	points::Vector{SVector{N,T}}
	indexed_count::Int
	rebuild_batch::Int
end

"""
	make_buffered_kdtree_finder(states, workspace; rebuild_batch=256)

Create a buffered KD-tree for finite floating-point coordinates. `rebuild_batch` is
the smallest number of insertions between two rebuilds. New points
must be appended with consecutive ids. The workspace is unused.
"""
function make_buffered_kdtree_finder(
	states::AbstractVector{SVector{N,T}}, workspace; rebuild_batch::Int=256,
) where {N,T<:AbstractFloat}
	rebuild_batch > 0 || throw(ArgumentError("rebuild_batch must be positive"))
	all(point -> all(isfinite, point), states) || throw(ArgumentError("points must be finite"))
	points = collect(states)
	tree = KDTree(points; parallel=false)
	return BufferedKDTreeFinder(tree, points, length(points), rebuild_batch)
end

function update_finder!(
	finder::BufferedKDTreeFinder{N,T}, new_state::SVector{N,T}, new_idx::Int, all_states,
) where {N,T}
	new_idx == length(finder.points) + 1 || throw(ArgumentError("expected the next consecutive point id"))
	all(isfinite, new_state) || throw(ArgumentError("points must be finite"))
	push!(finder.points, new_state)
	if new_idx - finder.indexed_count >= max(finder.rebuild_batch, 8isqrt(finder.indexed_count))
		try
			finder.tree = KDTree(finder.points; parallel=false)
		catch
			pop!(finder.points)
			rethrow()
		end
		finder.indexed_count = new_idx
	end
	return finder
end

function _nearest_indexed(finder::BufferedKDTreeFinder{N,T}, query::SVector{N,T}) where {N,T}
	count = finder.indexed_count
	count == 0 && return -1, T(Inf)
	count == 1 && return 1, sum(abs2, finder.points[1] - query)

	best, distance = nn(finder.tree, query)
	best_squared = sum(abs2, finder.points[best] - query)
	radius = nextfloat(distance)
	if inrangecount(finder.tree, query, radius) > 1
		# The tree can return any subset of tied neighbors. Include them all before
		# applying the same id tie-break as the pending-point scan.
		for id in inrange(finder.tree, query, radius)
			squared = sum(abs2, finder.points[id] - query)
			if squared < best_squared || (squared == best_squared && id < best)
				best, best_squared = id, squared
			end
		end
	end
	return best, best_squared
end

function find_nearest_neighbor(
	finder::BufferedKDTreeFinder{N,T}, query::SVector{N,T}, all_states,
) where {N,T}
	all(isfinite, query) || throw(ArgumentError("query must be finite"))
	best, best_squared = _nearest_indexed(finder, query)
	for id in (finder.indexed_count + 1):length(finder.points)
		squared = sum(abs2, finder.points[id] - query)
		if squared < best_squared || (squared == best_squared && (best == -1 || id < best))
			best, best_squared = id, squared
		end
	end
	return best, sqrt(best_squared)
end

function find_neighbors_in_range!(
	results::Vector{Int}, finder::BufferedKDTreeFinder{N,T}, query::SVector{N,T}, radius::Real, all_states,
) where {N,T}
	all(isfinite, query) || throw(ArgumentError("query must be finite"))
	radius >= 0 || throw(ArgumentError("radius must be nonnegative"))
	empty!(results)
	query_radius = float(radius)
	if finder.indexed_count > 0
		inrange!(results, finder.tree, query, query_radius)
		sort!(results; alg=Base.Sort.QuickSort)
	end
	radius_squared = query_radius^2
	for id in (finder.indexed_count + 1):length(finder.points)
		sum(abs2, finder.points[id] - query) <= radius_squared && push!(results, id)
	end
	return nothing
end
