"What every run of a planner keeps besides its search: a time budget and a record of the solutions."
module SearchRuns

using ..PlanningCore
using ..SolutionUtils
using StaticArrays
using TimerOutputs: TimerOutput, disable_timer!

export SearchBudget, elapsed, exhausted
export SolutionRecorder, record_first!, record_improvement!, conclude

"Time limit of a run, counted from its creation."
struct SearchBudget
	start::Float64
	limit::Float64
end
SearchBudget(limit::Real) = SearchBudget(time(), limit)
elapsed(b::SearchBudget) = time() - b.start
exhausted(b::SearchBudget) = elapsed(b) > b.limit

"""
	SolutionRecorder(problem, budget, log_frequency)

First solution of a run, and the history `(samples, time, cost)` of its best cost if `log_frequency` is positive.
"""
mutable struct SolutionRecorder{N, T}
	const budget::SearchBudget
	const log_frequency::Int
	const history::Vector{Tuple{Int, Float64, T}}
	first_solution::Union{Nothing, FirstSolutionInfo{N, T, Vector{SVector{N, T}}}}
end
SolutionRecorder(::PlanningProblem{N, T}, budget::SearchBudget, log_frequency::Int) where {N, T} =
	SolutionRecorder{N, T}(budget, log_frequency, Tuple{Int, Float64, T}[], nothing)

"Keep the path to node `idx` if it is the first one that ends in the goal region."
function record_first!(r::SolutionRecorder, state, goal, idx::Int, samples::Int)
	r.first_solution === nothing || return nothing
	state.states[idx] in goal || return nothing
	path, _ = backtrack_path(state.tree, state.states, idx)
	info = FirstSolutionInfo(path, state.costs[idx], calculate_path_length(path), elapsed(r.budget), state.node_count)
	r.first_solution = info
	r.log_frequency > 0 && push!(r.history, (samples, info.time_found, info.cost))
	return nothing
end

"Add the best cost to the history if it has improved."
function record_improvement!(r::SolutionRecorder, samples::Int, best_cost)
	if r.log_frequency > 0 && isfinite(best_cost) && (isempty(r.history) || best_cost < r.history[end][3])
		push!(r.history, (samples, elapsed(r.budget), best_cost))
	end
	return nothing
end

"""
	conclude(state, problem, recorder, status, samples; timer, instrument, finder_name)

Stop the clock, add the final cost to the history and extract the solution. A timer that the planner made is closed; one
that the caller passed stays open.
"""
function conclude(state, problem::PlanningProblem, r::SolutionRecorder, status::Symbol, samples::Int; timer, instrument, finder_name)
	planning_time = elapsed(r.budget)
	if r.log_frequency > 0
		_, best_cost = find_best_goal_node_cost(state, problem.goal)
		isfinite(best_cost) && push!(r.history, (samples, planning_time, best_cost))
	end
	timer === nothing || instrument isa TimerOutput || disable_timer!(timer)
	return extract_solution(state, problem, planning_time, timer, r.first_solution, finder_name, status, r.history)
end

end # module SearchRuns
