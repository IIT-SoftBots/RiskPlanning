"A cell of a growing KD-tree: a leaf with `count` points in block `link` if `axis` is 0, else two cells, `link` and `link + 1`."
struct KDCell{T}
	split::T
	axis::Int32
	link::Int32
	count::Int32
end

"""
	GrowingKDTreeFinder

A Euclidean KD-tree that takes one point at a time and is never rebuilt. Points live in leaves of at most `leaf_size`
points. A full leaf is cut in two at the median of its points, across their longest side. An insertion touches one leaf,
so it costs O(log n) as long as the tree stays balanced.

It does when the points come in random order, as the samples of a planner do. Points that arrive sorted along a line give
a deep tree: every query stays correct but becomes slower. Points cannot be removed. Nearest-neighbour ties use the lowest
id. Range queries return the ids in no particular order.
"""
struct GrowingKDTreeFinder{N, T} <: NeighborFinder{N, T}
	cells::Vector{KDCell{T}}
	points::Vector{SVector{N, T}} # block b holds the points (b - 1) * leaf_size + 1 to b * leaf_size
	ids::Vector{Int}
	leaf_size::Int
end

"""
	make_growing_kdtree_finder(states, workspace; leaf_size = 32)

Create a `GrowingKDTreeFinder` with `states`. The workspace is unused.
"""
function make_growing_kdtree_finder(states::AbstractVector{SVector{N, T}}, workspace; leaf_size::Int = 32) where {N, T <: AbstractFloat}
	leaf_size >= 2 || throw(ArgumentError("leaf_size must be at least 2"))
	finder = GrowingKDTreeFinder{N, T}(KDCell{T}[], SVector{N, T}[], Int[], leaf_size)
	push!(finder.cells, KDCell{T}(0, 0, _new_block!(finder), 0))
	for (i, state) in enumerate(states)
		update_finder!(finder, state, i, states)
	end
	return finder
end

"Room for one more leaf. Returns the number of its block."
function _new_block!(finder::GrowingKDTreeFinder)
	n = length(finder.ids) + finder.leaf_size
	resize!(finder.points, n)
	resize!(finder.ids, n)
	return n ÷ finder.leaf_size
end

function update_finder!(finder::GrowingKDTreeFinder{N, T}, new_state::SVector{N, T}, new_idx::Int, all_states) where {N, T}
	all(isfinite, new_state) || throw(ArgumentError("points must be finite"))
	(; cells, points, ids, leaf_size) = finder
	i = 1
	@inbounds while true
		cell = cells[i]
		if cell.axis != 0
			i = Int(cell.link + (new_state[cell.axis] >= cell.split))
		elseif cell.count == leaf_size
			_split_leaf!(finder, i)
		else
			slot = (cell.link - 1) * leaf_size + cell.count + 1
			points[slot], ids[slot] = new_state, new_idx
			cells[i] = KDCell{T}(cell.split, cell.axis, cell.link, cell.count + 1)
			return finder
		end
	end
end

"""
Cut a full leaf in two. No point on the left lies above the cut and none on the right below it. Points on the cut may be on
both sides, so a leaf of identical points can be split too.
"""
function _split_leaf!(finder::GrowingKDTreeFinder, i::Int)
	(; cells, points, ids, leaf_size) = finder
	block = Int(cells[i].link)
	first_slot = (block - 1) * leaf_size + 1
	slots = first_slot:(first_slot + leaf_size - 1)
	leaf = view(points, slots)
	Node = eltype(cells)
	axis = argmax(reduce((a, b) -> max.(a, b), leaf) - reduce((a, b) -> min.(a, b), leaf))
	_sort_slots!(points, ids, slots, axis)

	half = leaf_size ÷ 2
	below, above = points[first_slot + half - 1][axis], points[first_slot + half][axis]
	new_block = _new_block!(finder)
	target = (new_block - 1) * leaf_size
	for k in 1:(leaf_size - half)
		points[target + k], ids[target + k] = points[first_slot + half + k - 1], ids[first_slot + half + k - 1]
	end
	cells[i] = Node(below + (above - below) / 2, axis, length(cells) + 1, 0)
	push!(cells, Node(0, 0, block, half), Node(0, 0, new_block, leaf_size - half))
	return nothing
end

"Insertion sort of a few points and their ids along an axis."
function _sort_slots!(points, ids, slots, axis::Int)
	@inbounds for j in (first(slots) + 1):last(slots)
		point, id = points[j], ids[j]
		k = j - 1
		while k >= first(slots) && points[k][axis] > point[axis]
			points[k + 1], ids[k + 1] = points[k], ids[k]
			k -= 1
		end
		points[k + 1], ids[k + 1] = point, id
	end
	return nothing
end

# Both searches go down the side of the query first. `offset` is the vector from the query to the cell, so crossing a cut
# changes one coordinate of it. No coordinate is longer than that of a point in the cell, also after rounding, so no point
# on the border of a search is lost.

function find_nearest_neighbor(finder::GrowingKDTreeFinder{N, T}, state::SVector{N, T}, all_states) where {N, T}
	best, distance_squared = _nearest(finder, 1, state, zero(state), -1, T(Inf))
	return best, sqrt(distance_squared)
end

function _nearest(finder::GrowingKDTreeFinder{N, T}, i::Int, q::SVector{N, T}, offset::SVector{N, T}, best::Int, best_squared::T) where {N, T}
	@inbounds cell = finder.cells[i]
	if cell.axis == 0
		start = (cell.link - 1) * finder.leaf_size
		@inbounds for slot in (start + 1):(start + cell.count)
			squared = sum(abs2, finder.points[slot] - q)
			if squared < best_squared || (squared == best_squared && finder.ids[slot] < best)
				best, best_squared = finder.ids[slot], squared
			end
		end
		return best, best_squared
	end
	near, far, beyond = _sides(cell, q, offset)
	best, best_squared = _nearest(finder, near, q, offset, best, best_squared)
	sum(abs2, beyond) <= best_squared || return best, best_squared
	return _nearest(finder, far, q, beyond, best, best_squared)
end

function find_neighbors_in_range!(results::Vector{Int}, finder::GrowingKDTreeFinder{N, T}, state::SVector{N, T}, radius::Real, all_states) where {N, T}
	empty!(results)
	_in_range!(results, finder, 1, state, zero(state), T(radius)^2)
	return nothing
end

function _in_range!(results, finder::GrowingKDTreeFinder{N, T}, i::Int, q::SVector{N, T}, offset::SVector{N, T}, radius_squared::T) where {N, T}
	@inbounds cell = finder.cells[i]
	if cell.axis == 0
		start = (cell.link - 1) * finder.leaf_size
		@inbounds for slot in (start + 1):(start + cell.count)
			sum(abs2, finder.points[slot] - q) <= radius_squared && push!(results, finder.ids[slot])
		end
		return nothing
	end
	near, far, beyond = _sides(cell, q, offset)
	_in_range!(results, finder, near, q, offset, radius_squared)
	sum(abs2, beyond) <= radius_squared && _in_range!(results, finder, far, q, beyond, radius_squared)
	return nothing
end

"The child on the side of `q`, the one across the cut, and the offset from `q` to the latter."
@inline function _sides(cell::KDCell{T}, q::SVector{N, T}, offset::SVector{N, T}) where {N, T}
	@inbounds begin
		to_cut = cell.split - q[cell.axis]
		right = to_cut <= 0
		beyond = setindex(offset, to_cut, cell.axis)
	end
	return Int(cell.link + right), Int(cell.link + !right), beyond
end
