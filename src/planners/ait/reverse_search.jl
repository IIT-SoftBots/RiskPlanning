# The reverse search: cost to the goal over all nodes and samples, collision checks postponed, repaired as in LPA*.

"What the reverse search sees of the forward search, with its own buffers."
struct ReverseGraph{T, S, F, PR}
	state::S
	sample_finder::F
	edge_cache::Dict{BatchEdge, CachedEdge{T}}
	problem::PR
	radius::T
	use_heuristic::Bool
	buffers::AITReverseBuffers
	max_expansions::Int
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

@inline function reverse_parent_is_stale(rs::AITReverseState{T}, key::AITVertexKey, graph::ReverseGraph) where {T}
	(; state) = graph
	parent = reverse_parent(rs, key)
	parent === nothing && return false
	vertex_active(state, parent) || return true
	edge_invalid_between(graph.edge_cache, key, parent) && return true
	delta = vertex_state(state, key) - vertex_state(state, parent)
	return sum(abs2, delta) > graph.radius^2 * (one(T) + sqrt(eps(T)))
end

queue_reverse_if_needed!(rs::AITReverseState, key::AITVertexKey, graph::ReverseGraph) =
	queue_reverse_if_needed!(rs, graph.state, graph.problem, key, graph.use_heuristic)

"Nodes and samples around `x`, in two buffers."
function find_reverse_neighbors!(nodes, samples, x, graph::ReverseGraph)
	(; state) = graph
	find_neighbors_in_range!(nodes, state.finder, x, graph.radius, view(state.states, 1:state.node_count))
	find_neighbors_in_range!(samples, graph.sample_finder, x, graph.radius, state.samples)
	return nothing
end

"Recompute the one-step cost to the goal of a vertex and its best parent."
function update_reverse_vertex!(rs::AITReverseState{T}, key::AITVertexKey, graph::ReverseGraph) where {T}
	(; state, problem, buffers) = graph
	if !vertex_active(state, key)
		set_reverse_g!(rs, key, T(Inf))
		set_reverse_rhs!(rs, key, T(Inf))
		clear_reverse_parent!(rs, key)
	elseif vertex_state(state, key) in problem.goal
		set_reverse_rhs!(rs, key, zero(T))
		clear_reverse_parent!(rs, key)
	else
		find_reverse_neighbors!(buffers.tree_scratch, buffers.sample_scratch, vertex_state(state, key), graph)
		best = best_reverse_parent(rs, key, true, buffers.tree_scratch, graph, (T(Inf), (false, 0)))
		rhs, parent = best_reverse_parent(rs, key, false, buffers.sample_scratch, graph, best)
		set_reverse_rhs!(rs, key, rhs)
		parent[2] == 0 ? clear_reverse_parent!(rs, key) : set_reverse_parent!(rs, key, parent)
	end
	queue_reverse_if_needed!(rs, key, graph)
	return nothing
end

"Improve `(cost, parent)` with the candidates among the nodes or the samples."
function best_reverse_parent(rs::AITReverseState, key::AITVertexKey, is_node::Bool, candidates, graph::ReverseGraph, (rhs, parent))
	(; state) = graph
	for idx in candidates
		neighbor = (is_node, idx)
		(vertex_active(state, neighbor) && neighbor != key) || continue
		edge_invalid_between(graph.edge_cache, key, neighbor) && continue
		cost = reverse_edge_estimate!(rs, state, graph.problem, key, neighbor, graph.use_heuristic) + reverse_g(rs, neighbor)
		cost < rhs || continue
		reverse_would_create_cycle(rs, state, key, neighbor, graph.buffers) && continue
		rhs, parent = cost, neighbor
	end
	return rhs, parent
end

function update_reverse_neighbors!(rs::AITReverseState, key::AITVertexKey, graph::ReverseGraph)
	(; state, buffers) = graph
	vertex_active(state, key) || return nothing
	find_reverse_neighbors!(buffers.tree_neighbors, buffers.sample_neighbors, vertex_state(state, key), graph)
	for (is_node, neighbors) in ((true, buffers.tree_neighbors), (false, buffers.sample_neighbors)), idx in neighbors
		(is_node, idx) == key || update_reverse_vertex!(rs, (is_node, idx), graph)
	end
	return nothing
end

"Cut a vertex and everything that reaches the goal through it off the reverse tree. The buffers keep the list."
function invalidate_reverse_branch!(rs::AITReverseState{T}, root::AITVertexKey, state, problem, use_h::Bool, buffers::AITReverseBuffers) where {T}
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

"Cut a branch off and connect its vertices again."
function rebuild_reverse_branch!(rs::AITReverseState, root::AITVertexKey, graph::ReverseGraph)
	(; state, buffers) = graph
	invalidate_reverse_branch!(rs, root, state, graph.problem, graph.use_heuristic, buffers)
	for key in buffers.branch_vertices
		vertex_active(state, key) && update_reverse_vertex!(rs, key, graph)
	end
	return nothing
end

function invalidate_stale_reverse_parents!(rs::AITReverseState, graph::ReverseGraph)
	for (is_node, indices) in ((true, 1:graph.state.node_count), (false, 1:length(rs.sample_g))), idx in indices
		key = (is_node, idx)
		if !vertex_active(graph.state, key)
			clear_reverse_parent!(rs, key)
			haskey(rs.queue, key) && delete!(rs.queue, key)
		elseif reverse_parent_is_stale(rs, key, graph)
			rebuild_reverse_branch!(rs, key, graph)
		end
	end
	return nothing
end

"Repair the reverse tree after an edge of the forward search was found to collide or to cost too much."
function repair_after_rejection!(rs::AITReverseState, edge::BatchEdge, graph::ReverseGraph)
	parent_key, target_key = (true, edge.parent), (edge.target_is_tree, edge.target)
	rebuilt = false
	for (key, other) in ((parent_key, target_key), (target_key, parent_key))
		reverse_parent(rs, key) == other || continue
		rebuild_reverse_branch!(rs, key, graph)
		rebuilt = true
	end
	if !rebuilt
		update_reverse_vertex!(rs, parent_key, graph)
		update_reverse_vertex!(rs, target_key, graph)
	end
	update_reverse_neighbors!(rs, parent_key, graph)
	update_reverse_neighbors!(rs, target_key, graph)
	repair_reverse_search!(rs, graph)
	return nothing
end

"Hand the reverse costs, the parent and the children of a sample over to the node that it has become."
function transfer_sample_reverse_state!(rs::AITReverseState{T}, state, sample_idx::Int, node_idx::Int, buffers::AITReverseBuffers) where {T}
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
		set_reverse_parent_checked!(rs, state, child, node_key, buffers) || clear_reverse_parent!(rs, child)
	end

	empty!(rs.sample_children[sample_idx])
	rs.sample_g[sample_idx] = T(Inf)
	rs.sample_rhs[sample_idx] = T(Inf)
	rs.sample_parent_is_tree[sample_idx] = false
	rs.sample_parent_idx[sample_idx] = 0
	haskey(rs.queue, sample_key) && delete!(rs.queue, sample_key)
	return nothing
end

"Settle queued vertices, at most `max_expansions` of them if that is positive."
function repair_reverse_search!(rs::AITReverseState{T}, graph::ReverseGraph) where {T}
	expansions = 0
	while !isempty(rs.queue)
		graph.max_expansions > 0 && expansions >= graph.max_expansions && break
		key = popfirst!(rs.queue).first
		vertex_active(graph.state, key) || continue
		expansions += 1
		if reverse_g(rs, key) > reverse_rhs(rs, key)
			set_reverse_g!(rs, key, reverse_rhs(rs, key))
		else
			set_reverse_g!(rs, key, T(Inf))
			update_reverse_vertex!(rs, key, graph)
		end
		update_reverse_neighbors!(rs, key, graph)
	end
	return expansions
end

"Bring the reverse search up to date with a new batch: from scratch if the radius has grown, otherwise only where needed."
function refresh_reverse_search!(rs::AITReverseState{T}, graph::ReverseGraph) where {T}
	(; state, radius) = graph
	prune_reverse_edge_estimates!(rs, state)
	new_samples = ensure_reverse_samples!(rs, length(state.samples))
	tolerance = max(one(T), rs.last_connection_radius) * sqrt(eps(T))
	if !rs.initialized || radius > rs.last_connection_radius + tolerance
		for (is_node, indices) in ((true, 1:state.node_count), (false, 1:length(state.samples))), idx in indices
			update_reverse_vertex!(rs, (is_node, idx), graph)
		end
	else
		invalidate_stale_reverse_parents!(rs, graph)
		for (is_node, indices) in ((true, (rs.last_node_count + 1):state.node_count), (false, new_samples)), idx in indices
			update_reverse_vertex!(rs, (is_node, idx), graph)
			update_reverse_neighbors!(rs, (is_node, idx), graph)
		end
	end
	repair_reverse_search!(rs, graph)
	rs.initialized = true
	rs.last_connection_radius = radius
	rs.last_node_count = state.node_count
	rs.last_sample_count = length(state.samples)
	return nothing
end
