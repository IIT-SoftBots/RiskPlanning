# Data of the reverse search: costs, parents and children of every node and sample, and its queue.

mutable struct AITReverseBuffers
	tree_neighbors::Vector{Int}
	sample_neighbors::Vector{Int}
	tree_scratch::Vector{Int}
	sample_scratch::Vector{Int}
	branch_stack::Vector{AITVertexKey}
	branch_vertices::Vector{AITVertexKey}
	tree_visited::BitVector
	sample_visited::BitVector
	visited_vertices::Vector{AITVertexKey}
end

function AITReverseBuffers()
	buffers = AITReverseBuffers(
		Int[], Int[], Int[], Int[], AITVertexKey[], AITVertexKey[],
		BitVector(), BitVector(), AITVertexKey[],
	)
	sizehint!(buffers.tree_neighbors, 256)
	sizehint!(buffers.sample_neighbors, 256)
	sizehint!(buffers.tree_scratch, 256)
	sizehint!(buffers.sample_scratch, 256)
	sizehint!(buffers.branch_stack, 256)
	sizehint!(buffers.branch_vertices, 256)
	sizehint!(buffers.visited_vertices, 256)
	return buffers
end

function reset_reverse_visited!(buffers::AITReverseBuffers, rs)
	for key in buffers.visited_vertices
		visited = key[1] ? buffers.tree_visited : buffers.sample_visited
		key[2] <= length(visited) && (visited[key[2]] = false)
	end
	empty!(buffers.visited_vertices)
	old_tree_length = length(buffers.tree_visited)
	old_sample_length = length(buffers.sample_visited)
	resize!(buffers.tree_visited, length(rs.node_g))
	resize!(buffers.sample_visited, length(rs.sample_g))
	old_tree_length < length(buffers.tree_visited) &&
		fill!(view(buffers.tree_visited, (old_tree_length + 1):length(buffers.tree_visited)), false)
	old_sample_length < length(buffers.sample_visited) &&
		fill!(view(buffers.sample_visited, (old_sample_length + 1):length(buffers.sample_visited)), false)
	return nothing
end

@inline function mark_reverse_visited!(buffers::AITReverseBuffers, key::AITVertexKey)
	visited = key[1] ? buffers.tree_visited : buffers.sample_visited
	1 <= key[2] <= length(visited) || return false
	visited[key[2]] && return false
	visited[key[2]] = true
	push!(buffers.visited_vertices, key)
	return true
end

mutable struct AITReverseState{T}
	node_g::Vector{T}
	node_rhs::Vector{T}
	node_parent_is_tree::Vector{Bool}
	node_parent_idx::Vector{Int}
	node_children::Vector{Vector{AITVertexKey}}
	sample_g::Vector{T}
	sample_rhs::Vector{T}
	sample_parent_is_tree::Vector{Bool}
	sample_parent_idx::Vector{Int}
	sample_children::Vector{Vector{AITVertexKey}}
	queue::PriorityQueue{AITVertexKey,Tuple{T,T}}
	edge_estimates::Dict{Tuple{AITVertexKey,AITVertexKey},T}
	initialized::Bool
	last_connection_radius::T
	last_node_count::Int
	last_sample_count::Int
end

function AITReverseState(::Type{T}, max_nodes::Int) where {T}
	return AITReverseState(
		fill(T(Inf), max_nodes),
		fill(T(Inf), max_nodes),
		fill(false, max_nodes),
		fill(0, max_nodes),
		[AITVertexKey[] for _ in 1:max_nodes],
		T[],
		T[],
		Bool[],
		Int[],
		Vector{AITVertexKey}[],
		PriorityQueue{AITVertexKey,Tuple{T,T}}(),
		Dict{Tuple{AITVertexKey,AITVertexKey},T}(),
		false,
		T(Inf),
		0,
		0,
	)
end

@inline function reverse_edge_estimate!(rs::AITReverseState, state, problem, a::AITVertexKey, b::AITVertexKey, use_h::Bool)
	pair = isless(b, a) ? (b, a) : (a, b)
	return cached_edge_cost_lower_bound!(
		rs.edge_estimates,
		pair,
		problem,
		vertex_state(state, a),
		vertex_state(state, b),
		use_h,
	)
end

function prune_reverse_edge_estimates!(rs::AITReverseState, state)
	for pair in collect(keys(rs.edge_estimates))
		(vertex_active(state, pair[1]) && vertex_active(state, pair[2])) || delete!(rs.edge_estimates, pair)
	end
	return nothing
end

@inline reverse_g(rs::AITReverseState, key::AITVertexKey) = key[1] ? rs.node_g[key[2]] : rs.sample_g[key[2]]
@inline reverse_rhs(rs::AITReverseState, key::AITVertexKey) = key[1] ? rs.node_rhs[key[2]] : rs.sample_rhs[key[2]]
@inline reverse_key_in_bounds(rs::AITReverseState, key::AITVertexKey) = key[1] ?
	(1 <= key[2] <= length(rs.node_g)) : (1 <= key[2] <= length(rs.sample_g))

@inline function reverse_parent(rs::AITReverseState, key::AITVertexKey)
	idx = key[1] ? rs.node_parent_idx[key[2]] : rs.sample_parent_idx[key[2]]
	idx == 0 && return nothing
	is_tree = key[1] ? rs.node_parent_is_tree[key[2]] : rs.sample_parent_is_tree[key[2]]
	return (is_tree, idx)
end

@inline reverse_children(rs::AITReverseState, key::AITVertexKey) = key[1] ? rs.node_children[key[2]] : rs.sample_children[key[2]]

@inline function set_reverse_g!(rs::AITReverseState, key::AITVertexKey, value)
	if key[1]
		rs.node_g[key[2]] = value
	else
		rs.sample_g[key[2]] = value
	end
	return nothing
end

@inline function set_reverse_rhs!(rs::AITReverseState, key::AITVertexKey, value)
	if key[1]
		rs.node_rhs[key[2]] = value
	else
		rs.sample_rhs[key[2]] = value
	end
	return nothing
end

function remove_reverse_child!(rs::AITReverseState, parent::AITVertexKey, child::AITVertexKey)
	children = reverse_children(rs, parent)
	idx = findfirst(==(child), children)
	idx === nothing || deleteat!(children, idx)
	return nothing
end

function add_reverse_child!(rs::AITReverseState, parent::AITVertexKey, child::AITVertexKey)
	children = reverse_children(rs, parent)
	child in children || push!(children, child)
	return nothing
end

function set_reverse_parent!(rs::AITReverseState, key::AITVertexKey, parent::AITVertexKey)
	old_parent = reverse_parent(rs, key)
	old_parent === nothing || !reverse_key_in_bounds(rs, old_parent) || remove_reverse_child!(rs, old_parent, key)
	if key[1]
		rs.node_parent_is_tree[key[2]] = parent[1]
		rs.node_parent_idx[key[2]] = parent[2]
	else
		rs.sample_parent_is_tree[key[2]] = parent[1]
		rs.sample_parent_idx[key[2]] = parent[2]
	end
	add_reverse_child!(rs, parent, key)
	return nothing
end

function reverse_would_create_cycle(
	rs::AITReverseState,
	state,
	key::AITVertexKey,
	candidate_parent::AITVertexKey,
	buffers::AITReverseBuffers,
)
	reset_reverse_visited!(buffers, rs)
	current = candidate_parent
	while true
		current == key && return true
		vertex_active(state, current) || return true
		mark_reverse_visited!(buffers, current) || return true
		parent = reverse_parent(rs, current)
		parent === nothing && return false
		current = parent
	end
end

function set_reverse_parent_checked!(
	rs::AITReverseState,
	state,
	key::AITVertexKey,
	parent::AITVertexKey,
	buffers::AITReverseBuffers,
)
	reverse_would_create_cycle(rs, state, key, parent, buffers) && return false
	set_reverse_parent!(rs, key, parent)
	return true
end

function clear_reverse_parent!(rs::AITReverseState, key::AITVertexKey)
	old_parent = reverse_parent(rs, key)
	old_parent === nothing || !reverse_key_in_bounds(rs, old_parent) || remove_reverse_child!(rs, old_parent, key)
	if key[1]
		rs.node_parent_is_tree[key[2]] = false
		rs.node_parent_idx[key[2]] = 0
	else
		rs.sample_parent_is_tree[key[2]] = false
		rs.sample_parent_idx[key[2]] = 0
	end
	return nothing
end

function ensure_reverse_samples!(rs::AITReverseState{T}, n_samples::Int) where {T}
	old_len = length(rs.sample_g)
	old_len >= n_samples && return (old_len + 1):old_len
	resize!(rs.sample_g, n_samples)
	resize!(rs.sample_rhs, n_samples)
	resize!(rs.sample_parent_is_tree, n_samples)
	resize!(rs.sample_parent_idx, n_samples)
	resize!(rs.sample_children, n_samples)
	for idx in (old_len + 1):n_samples
		rs.sample_g[idx] = T(Inf)
		rs.sample_rhs[idx] = T(Inf)
		rs.sample_parent_is_tree[idx] = false
		rs.sample_parent_idx[idx] = 0
		rs.sample_children[idx] = AITVertexKey[]
	end
	return (old_len + 1):n_samples
end

@inline function reverse_queue_key(rs::AITReverseState{T}, state, problem, key::AITVertexKey, use_h::Bool) where {T}
	m = min(reverse_g(rs, key), reverse_rhs(rs, key))
	return (m + cost_to_come_lower_bound(problem, vertex_state(state, key), use_h), m)
end

function queue_reverse_if_needed!(rs::AITReverseState, state, problem, key::AITVertexKey, use_h::Bool)
	if !vertex_active(state, key)
		haskey(rs.queue, key) && delete!(rs.queue, key)
		return nothing
	end
	if reverse_g(rs, key) != reverse_rhs(rs, key)
		rs.queue[key] = reverse_queue_key(rs, state, problem, key, use_h)
	elseif haskey(rs.queue, key)
		delete!(rs.queue, key)
	end
	return nothing
end

@inline function reverse_estimate(rs::AITReverseState{T}, state, problem, key::AITVertexKey, use_h::Bool) where {T}
	estimate = min(reverse_g(rs, key), reverse_rhs(rs, key))
	return isfinite(estimate) ? estimate : cost_to_go_lower_bound(problem, vertex_state(state, key), use_h)
end
