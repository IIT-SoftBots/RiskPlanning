function record_first_solution!(
	first_solution_info_ref::Base.RefValue,
	state::BatchInformedSearchState{N,T},
	goal_idx::Int,
	start_time,
) where {N,T}
	first_solution_info_ref[] !== nothing && return false
	path, _ = backtrack_path(state.tree, state.states, goal_idx)
	first_solution_info_ref[] = FirstSolutionInfo(
		path,
		state.costs[goal_idx],
		calculate_path_length(path),
		time() - start_time,
		state.node_count,
	)
	return true
end
