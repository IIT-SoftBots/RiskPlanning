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

@inline function edge_invalid_between(edge_cache, a::AITVertexKey, b::AITVertexKey)
	if a[1] && b[1]
		return edge_is_invalid(edge_cache, BatchEdge(a[2], b[2], true)) ||
			edge_is_invalid(edge_cache, BatchEdge(b[2], a[2], true))
	elseif a[1] && !b[1]
		return edge_is_invalid(edge_cache, BatchEdge(a[2], b[2], false))
	elseif !a[1] && b[1]
		return edge_is_invalid(edge_cache, BatchEdge(b[2], a[2], false))
	end
	return false
end

@inline function reverse_parent_is_stale(rs::AITReverseState{T}, state, edge_cache, key::AITVertexKey, connection_radius::T) where {T}
	parent = reverse_parent(rs, key)
	parent === nothing && return false
	vertex_active(state, parent) || return true
	edge_invalid_between(edge_cache, key, parent) && return true
	delta = vertex_state(state, key) - vertex_state(state, parent)
	return sum(abs2, delta) > connection_radius^2 * (one(T) + sqrt(eps(T)))
end

function update_reverse_vertex!(
	rs::AITReverseState{T},
	key::AITVertexKey,
	state,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	problem,
	connection_radius::T,
	use_h::Bool,
	buffers::AITReverseBuffers,
) where {T}
	if !vertex_active(state, key)
		set_reverse_g!(rs, key, T(Inf))
		set_reverse_rhs!(rs, key, T(Inf))
		clear_reverse_parent!(rs, key)
		queue_reverse_if_needed!(rs, state, problem, key, use_h)
		return nothing
	end

	x = vertex_state(state, key)
	if x in problem.goal
		set_reverse_rhs!(rs, key, zero(T))
		clear_reverse_parent!(rs, key)
		queue_reverse_if_needed!(rs, state, problem, key, use_h)
		return nothing
	end

	best_rhs = T(Inf)
	best_parent = (false, 0)

	find_neighbors_in_range!(
		buffers.tree_scratch,
		state.finder,
		x,
		connection_radius,
		view(state.states, 1:state.node_count),
	)
	for node_idx in buffers.tree_scratch
		neighbor = (true, node_idx)
		vertex_active(state, neighbor) || continue
		neighbor == key && continue
		edge_invalid_between(edge_cache, key, neighbor) && continue
		candidate = reverse_edge_estimate!(rs, state, problem, key, neighbor, use_h) + reverse_g(rs, neighbor)
		if candidate < best_rhs
			reverse_would_create_cycle(rs, state, key, neighbor, buffers) && continue
			best_rhs = candidate
			best_parent = neighbor
		end
	end

	find_neighbors_in_range!(
		buffers.sample_scratch,
		sample_finder,
		x,
		connection_radius,
		state.samples,
	)
	for sample_idx in buffers.sample_scratch
		neighbor = (false, sample_idx)
		vertex_active(state, neighbor) || continue
		neighbor == key && continue
		edge_invalid_between(edge_cache, key, neighbor) && continue
		candidate = reverse_edge_estimate!(rs, state, problem, key, neighbor, use_h) + reverse_g(rs, neighbor)
		if candidate < best_rhs
			reverse_would_create_cycle(rs, state, key, neighbor, buffers) && continue
			best_rhs = candidate
			best_parent = neighbor
		end
	end

	set_reverse_rhs!(rs, key, best_rhs)
	best_parent[2] == 0 ? clear_reverse_parent!(rs, key) : set_reverse_parent!(rs, key, best_parent)
	queue_reverse_if_needed!(rs, state, problem, key, use_h)
	return nothing
end

function update_reverse_neighbors!(
	rs::AITReverseState{T},
	key::AITVertexKey,
	state,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	problem,
	connection_radius::T,
	use_h::Bool,
	buffers::AITReverseBuffers,
) where {T}
	vertex_active(state, key) || return nothing
	x = vertex_state(state, key)
	find_neighbors_in_range!(buffers.tree_neighbors, state.finder, x, connection_radius, view(state.states, 1:state.node_count))
	for node_idx in buffers.tree_neighbors
		neighbor = (true, node_idx)
		neighbor == key && continue
		update_reverse_vertex!(rs, neighbor, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
	end
	find_neighbors_in_range!(buffers.sample_neighbors, sample_finder, x, connection_radius, state.samples)
	for sample_idx in buffers.sample_neighbors
		neighbor = (false, sample_idx)
		neighbor == key && continue
		update_reverse_vertex!(rs, neighbor, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
	end
	return nothing
end

function invalidate_reverse_branch!(
	rs::AITReverseState{T},
	root::AITVertexKey,
	state,
	problem,
	use_h::Bool,
	buffers::AITReverseBuffers,
) where {T}
	empty!(buffers.branch_stack)
	empty!(buffers.branch_vertices)
	reset_reverse_visited!(buffers, rs)
	mark_reverse_visited!(buffers, root) || return nothing
	push!(buffers.branch_stack, root)
	while !isempty(buffers.branch_stack)
		key = pop!(buffers.branch_stack)
		push!(buffers.branch_vertices, key)
		for child in reverse_children(rs, key)
			mark_reverse_visited!(buffers, child) || continue
			push!(buffers.branch_stack, child)
		end
	end

	for key in buffers.branch_vertices
		clear_reverse_parent!(rs, key)
		set_reverse_g!(rs, key, T(Inf))
		set_reverse_rhs!(rs, key, T(Inf))
		queue_reverse_if_needed!(rs, state, problem, key, use_h)
	end
	return nothing
end

function invalidate_stale_reverse_parents!(
	rs::AITReverseState{T},
	state,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	problem,
	connection_radius::T,
	use_h::Bool,
	buffers::AITReverseBuffers,
) where {T}
	for node_idx in 1:state.node_count
		key = (true, node_idx)
		if !vertex_active(state, key)
			clear_reverse_parent!(rs, key)
			haskey(rs.queue, key) && delete!(rs.queue, key)
		elseif reverse_parent_is_stale(rs, state, edge_cache, key, connection_radius)
			invalidate_reverse_branch!(rs, key, state, problem, use_h, buffers)
			for branch_key in buffers.branch_vertices
				vertex_active(state, branch_key) || continue
				update_reverse_vertex!(rs, branch_key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
			end
		end
	end
	for sample_idx in eachindex(rs.sample_g)
		key = (false, sample_idx)
		if !vertex_active(state, key)
			clear_reverse_parent!(rs, key)
			haskey(rs.queue, key) && delete!(rs.queue, key)
		elseif reverse_parent_is_stale(rs, state, edge_cache, key, connection_radius)
			invalidate_reverse_branch!(rs, key, state, problem, use_h, buffers)
			for branch_key in buffers.branch_vertices
				vertex_active(state, branch_key) || continue
				update_reverse_vertex!(rs, branch_key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
			end
		end
	end
	return nothing
end

function invalidate_reverse_edge!(
	rs::AITReverseState{T},
	state,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	edge::BatchEdge,
	problem,
	connection_radius::T,
	use_h::Bool,
	buffers::AITReverseBuffers,
	max_expansions::Int,
	invalid_status::UInt8,
) where {T}
	if invalid_status == EDGE_COST_REJECTED
		cache_cost_rejected_edge!(edge_cache, edge)
	else
		cache_collision_invalid_edge!(edge_cache, edge)
	end
	parent_key = (true, edge.parent)
	target_key = (edge.target_is_tree, edge.target)
	invalidated_branch = false

	if reverse_parent(rs, parent_key) == target_key
		invalidate_reverse_branch!(rs, parent_key, state, problem, use_h, buffers)
		for key in buffers.branch_vertices
			vertex_active(state, key) || continue
			update_reverse_vertex!(rs, key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
		end
		invalidated_branch = true
	end
	if reverse_parent(rs, target_key) == parent_key
		invalidate_reverse_branch!(rs, target_key, state, problem, use_h, buffers)
		for key in buffers.branch_vertices
			vertex_active(state, key) || continue
			update_reverse_vertex!(rs, key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
		end
		invalidated_branch = true
	end

	if !invalidated_branch
		update_reverse_vertex!(rs, parent_key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
		update_reverse_vertex!(rs, target_key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
	end

	update_reverse_neighbors!(rs, parent_key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
	update_reverse_neighbors!(rs, target_key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
	repair_reverse_search!(rs, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers, max_expansions)
	return nothing
end

function transfer_sample_reverse_state!(
	rs::AITReverseState{T},
	state,
	sample_idx::Int,
	node_idx::Int,
	buffers::AITReverseBuffers,
) where {T}
	sample_key = (false, sample_idx)
	node_key = (true, node_idx)
	old_parent = reverse_parent(rs, sample_key)
	sample_children = copy(rs.sample_children[sample_idx])

	clear_reverse_parent!(rs, sample_key)
	rs.node_g[node_idx] = rs.sample_g[sample_idx]
	rs.node_rhs[node_idx] = rs.sample_rhs[sample_idx]
	old_parent === nothing || set_reverse_parent_checked!(rs, state, node_key, old_parent, buffers)
	for child in sample_children
		reverse_parent(rs, child) == sample_key || continue
		if !set_reverse_parent_checked!(rs, state, child, node_key, buffers)
			clear_reverse_parent!(rs, child)
		end
	end

	empty!(rs.sample_children[sample_idx])
	rs.sample_g[sample_idx] = T(Inf)
	rs.sample_rhs[sample_idx] = T(Inf)
	rs.sample_parent_is_tree[sample_idx] = false
	rs.sample_parent_idx[sample_idx] = 0
	haskey(rs.queue, sample_key) && delete!(rs.queue, sample_key)
	return nothing
end

function repair_reverse_search!(
	rs::AITReverseState{T},
	state,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	problem,
	connection_radius::T,
	use_h::Bool,
	buffers::AITReverseBuffers,
	max_expansions::Int,
) where {T}
	expansions = 0
	while !isempty(rs.queue)
		max_expansions > 0 && expansions >= max_expansions && break
		key = popfirst!(rs.queue).first
		vertex_active(state, key) || continue
		expansions += 1

		if reverse_g(rs, key) > reverse_rhs(rs, key)
			set_reverse_g!(rs, key, reverse_rhs(rs, key))
			update_reverse_neighbors!(rs, key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
		else
			set_reverse_g!(rs, key, T(Inf))
			update_reverse_vertex!(rs, key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
			update_reverse_neighbors!(rs, key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
		end
	end
	return expansions
end

function full_refresh_reverse_search!(
	rs::AITReverseState{T},
	state,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	problem,
	connection_radius::T,
	use_h::Bool,
	buffers::AITReverseBuffers,
	max_expansions::Int,
) where {T}
	for node_idx in 1:state.node_count
		update_reverse_vertex!(rs, (true, node_idx), state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
	end
	for sample_idx in eachindex(state.samples)
		update_reverse_vertex!(rs, (false, sample_idx), state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
	end
	repair_reverse_search!(rs, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers, max_expansions)
	return nothing
end

function refresh_reverse_search!(
	rs::AITReverseState{T},
	state,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	problem,
	connection_radius::T,
	use_h::Bool,
	buffers::AITReverseBuffers,
	max_expansions::Int,
) where {T}
	prune_reverse_edge_estimates!(rs, state)
	new_sample_indices = ensure_reverse_samples!(rs, length(state.samples))
	if !rs.initialized
		full_refresh_reverse_search!(rs, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers, max_expansions)
		rs.initialized = true
		rs.last_connection_radius = connection_radius
		rs.last_node_count = state.node_count
		rs.last_sample_count = length(state.samples)
		return nothing
	end

	radius_tol = max(one(T), rs.last_connection_radius) * sqrt(eps(T))
	if connection_radius > rs.last_connection_radius + radius_tol
		full_refresh_reverse_search!(rs, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers, max_expansions)
	else
		invalidate_stale_reverse_parents!(rs, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
		for node_idx in (rs.last_node_count + 1):state.node_count
			key = (true, node_idx)
			update_reverse_vertex!(rs, key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
			update_reverse_neighbors!(rs, key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
		end
		for sample_idx in new_sample_indices
			key = (false, sample_idx)
			update_reverse_vertex!(rs, key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
			update_reverse_neighbors!(rs, key, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers)
		end
		repair_reverse_search!(rs, state, sample_finder, edge_cache, problem, connection_radius, use_h, buffers, max_expansions)
	end

	rs.last_connection_radius = connection_radius
	rs.last_node_count = state.node_count
	rs.last_sample_count = length(state.samples)
	return nothing
end
