active_sample_count(state::BatchInformedSearchState) = count(identity, state.sample_active)
active_node_count(state::BatchInformedSearchState) = count(identity, view(state.node_active, 1:state.node_count))

function mark_ancestors_to_keep!(keep::Vector{Bool}, tree::PlanningTree, node_idx::Int)
	curr = node_idx
	while curr != 0
		keep[curr] = true
		curr = tree_get_parent(tree, curr)
	end
	return nothing
end

function prune_informed_graph!(
	state::BatchInformedSearchState,
	sample_finder,
	problem::PlanningProblem,
	best_cost::T,
	use_h::Bool,
) where {T}
	isfinite(best_cost) || return (nodes_pruned = 0, samples_pruned = 0)

	keep_nodes = fill(false, state.node_count)
	best_goal_idx, _ = find_best_goal_node_cost(state, problem.goal)
	best_goal_idx != -1 && mark_ancestors_to_keep!(keep_nodes, state.tree, best_goal_idx)

	for node_idx in 1:state.node_count
		state.node_active[node_idx] || continue
		x = state.states[node_idx]
		lower_bound = state.costs[node_idx] + cost_to_go_lower_bound(problem, x, use_h)
		lower_bound < best_cost && mark_ancestors_to_keep!(keep_nodes, state.tree, node_idx)
	end

	nodes_pruned = 0
	for node_idx in 1:state.node_count
		if state.node_active[node_idx] && !keep_nodes[node_idx]
			state.node_active[node_idx] = false
			nodes_pruned += 1
		end
	end

	samples_pruned = 0
	for sample_idx in eachindex(state.samples)
		state.sample_active[sample_idx] || continue
		x = state.samples[sample_idx]
		lower_bound = cost_to_come_lower_bound(problem, x, use_h) + cost_to_go_lower_bound(problem, x, use_h)
		if lower_bound >= best_cost
			consume_sample!(sample_finder, state, sample_idx)
			samples_pruned += 1
		end
	end

	return (nodes_pruned = nodes_pruned, samples_pruned = samples_pruned)
end
