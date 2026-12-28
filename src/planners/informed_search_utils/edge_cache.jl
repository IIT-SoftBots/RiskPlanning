struct CachedEdge{T}
	status::UInt8
	cost::T
end

const EDGE_VALID = UInt8(1)
const EDGE_COLLISION_INVALID = UInt8(2)
const EDGE_COST_REJECTED = UInt8(3)

@inline function edge_is_invalid(edge_cache::Dict{BatchEdge,CachedEdge{T}}, edge::BatchEdge) where {T}
	entry = get(edge_cache, edge, nothing)
	return entry !== nothing && entry.status != EDGE_VALID
end

@inline function cached_edge_cost(edge_cache::Dict{BatchEdge,CachedEdge{T}}, edge::BatchEdge) where {T}
	entry = get(edge_cache, edge, nothing)
	entry === nothing && return nothing
	entry.status == EDGE_VALID || return nothing
	return entry.cost
end

@inline function cache_valid_edge!(edge_cache::Dict{BatchEdge,CachedEdge{T}}, edge::BatchEdge, cost::T) where {T}
	edge_cache[edge] = CachedEdge{T}(EDGE_VALID, cost)
	return nothing
end

"Mark an edge as invalid, with the reason."
cache_invalid_edge!(edge_cache::Dict{BatchEdge,CachedEdge{T}}, edge::BatchEdge, status::UInt8) where {T} =
	(edge_cache[edge] = CachedEdge{T}(status, T(Inf)); nothing)

"Forget the edges with an end that is no longer in use."
function prune_edges!(edges::Dict{BatchEdge}, state::BatchInformedSearchState)
	node_in_use(idx) = 1 <= idx <= state.node_count && state.node_active[idx]
	sample_in_use(idx) = 1 <= idx <= length(state.sample_active) && state.sample_active[idx]
	for edge in collect(keys(edges))
		node_in_use(edge.parent) && (edge.target_is_tree ? node_in_use(edge.target) : sample_in_use(edge.target)) || delete!(edges, edge)
	end
	return nothing
end
