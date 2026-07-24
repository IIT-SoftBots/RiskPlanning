struct CachedEdge{T}
	status::UInt8
	cost::T
end

const EDGE_VALID = UInt8(1)
const EDGE_INVALID = UInt8(2)

@inline function edge_is_invalid(edge_cache::Dict{BatchEdge,CachedEdge{T}}, edge::BatchEdge) where {T}
	entry = get(edge_cache, edge, nothing)
	return entry !== nothing && entry.status == EDGE_INVALID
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

@inline function cache_invalid_edge!(edge_cache::Dict{BatchEdge,CachedEdge{T}}, edge::BatchEdge) where {T}
	edge_cache[edge] = CachedEdge{T}(EDGE_INVALID, T(Inf))
	return nothing
end

function prune_edge_cache!(edge_cache::Dict{BatchEdge,CachedEdge{T}}, state::BatchInformedSearchState) where {T}
	for edge in collect(keys(edge_cache))
		parent_active = 1 <= edge.parent <= state.node_count && state.node_active[edge.parent]
		target_active = if edge.target_is_tree
			1 <= edge.target <= state.node_count && state.node_active[edge.target]
		else
			1 <= edge.target <= length(state.sample_active) && state.sample_active[edge.target]
		end
		(parent_active && target_active) || delete!(edge_cache, edge)
	end
	return nothing
end
