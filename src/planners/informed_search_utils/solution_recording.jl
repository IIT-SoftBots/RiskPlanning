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

function record_first_solution!(info, history, state, goal, goal_idx, samples, start_time, log_frequency)
	info[] !== nothing && return nothing
	state.states[goal_idx] in goal || return nothing
	record_first_solution!(info, state, goal_idx, start_time)
	if log_frequency > 0
		fsi = info[]
		push!(history, (samples, fsi.time_found, fsi.cost))
	end
	return nothing
end

function record_improvement!(history, log_frequency, samples, start_time, best_cost)
	if log_frequency > 0 && isfinite(best_cost) && (isempty(history) || best_cost < history[end][3])
		push!(history, (samples, time() - start_time, best_cost))
	end
	return nothing
end
