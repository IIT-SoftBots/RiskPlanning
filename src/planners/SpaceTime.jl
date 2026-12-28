"""
Planning in space-time on a random graph. Every edge goes forward in time, so the graph has no cycles and one sweep
over the vertices in order of time gives the best path in the graph: no priority queue and no rewiring.
"""
module SpaceTimePlanner

using ..Geometry
using ..Dynamics
using ..CollisionChecking
using ..PlanningCore
using ..RadiusSchedules
using ..PathObjectives
using ..EntryCountCosts: EntryCountCost
using ..PathRefinement
using ..SceneProblems
using ..SceneProblems: search_problem, sliding_region, solved, failed
using ..SolutionUtils: backtrack_path, is_successful
using LinearAlgebra
using NearestNeighbors
using OhMyThreads
using Random
using StaticArrays

export SpaceTimeGraph

"""
	SpaceTimeGraph(; n_samples = 3000, reach = nothing, reach_schedule = constant_radius_fn, goal_fraction = 0.02, seed = nothing)

Planner for a cost that depends on the time of travel. Samples `n_samples` states `(x, y, t)` in the workspace, a
fraction of them at the centre of the goal, and connects two states if the second can be reached from the first within
the speed limit and within `reach` seconds, the search radius (by default that of the problem). With
`reach_schedule = OptimalRadius()` it shrinks with `n_samples`, and the plans still converge to the best one. Every state
needs some ten possible parents (`expected_parents`); with too few the plans zigzag.
"""
Base.@kwdef struct SpaceTimeGraph{F <: Function} <: AbstractPlanner
	n_samples::Int = 3000
	reach::Union{Nothing, Float64} = nothing
	reach_schedule::F = constant_radius_fn
	goal_fraction::Float64 = 0.02
	seed::Union{Nothing, Int} = nothing
end

"""
	plan!(planner::SpaceTimeGraph, problem::PlanningProblem; objective = EdgeCosts()) -> PlannerSolution

With `objective = SoftRiskLimit(...)` or `WeightedTime(...)` the edges cost their expected entries alone. One sweep is
enough and gives the best path in the graph: all paths to a state arrive at the same time, so the one with the least risk is
the best of them for every objective that does not fall with the risk. Only the choice among the arrivals at the goal
changes. The `cost` of the solution is then the value of the objective, and `costs_to_come` are expected entries.
"""
function PlanningCore.plan!(planner::SpaceTimeGraph, problem::PlanningProblem{3, T}, finder_factory = nothing; objective::AbstractPathObjective = EdgeCosts()) where {T}
	_check_cost(objective, problem.bvp.cost)
	start_time = time()
	states = _sample_states(planner, problem)
	costs, best = _sweep(_incoming_edges(states, problem, problem.bvp.constraints.vmax, _reach(planner, problem)))
	tree, kept, kept_costs = _reached_tree(states, costs, best)
	return _solution(planner, problem, objective, tree, kept, kept_costs, time() - start_time)
end

"""
	plan!(planner::SpaceTimeGraph, problem::SceneProblem; refine = true) -> SceneSolution

Search the graph for the objective of the problem and improve the path with L-BFGS unless `refine = false`.
"""
function PlanningCore.plan!(planner::SpaceTimeGraph, problem::SceneProblem; refine::Bool = true)
	search = search_problem(problem, something(planner.reach, 2.0))
	parents = expected_parents(planner, search)
	parents < 10 && @warn "Each state has only about $(round(parents; digits = 1)) possible parents, so the plan will zigzag. Use a larger reach or more samples."
	graph = plan!(planner, search; problem.objective)
	is_successful(graph) || return failed(graph, graph.planning_time)
	states, refinement_time = graph.path, 0.0
	if refine
		refinement_time = @elapsed states, _ = refine_path(EntryCountCost(problem.scene), graph.path, problem.vmax; problem.objective,
			workspace = sliding_region(problem), problem.horizon)
	end
	return solved(problem, space_time_path(states), graph, graph.planning_time, refinement_time)
end

function _reach(planner::SpaceTimeGraph, problem::PlanningProblem{3})
	n = planner.n_samples
	return planner.reach_schedule(something(planner.reach, problem.bvp.constraints.reach), n, n, 3) # space and time are sampled
end
"Number of samples in the cone of states from which one can be reached: volume of the cone times density of the samples."
function expected_parents(planner::SpaceTimeGraph, problem::PlanningProblem{3})
	h = _reach(planner, problem)
	cone = π * (problem.bvp.constraints.vmax * h)^2 * h / 3
	return planner.n_samples * cone / prod(problem.workspace.hi - problem.workspace.lo)
end

_check_cost(objective, cost) = nothing
_check_cost(::Union{SoftRiskLimit, WeightedTime}, cost::EntryCountCost) =
	iszero(cost.λ) || throw(ArgumentError("this objective counts the time itself: use EntryCountCost(scene) without λ"))

"The start and random states in free space, in order of time. A fraction of them lies at the goal position."
function _sample_states(planner::SpaceTimeGraph, problem::PlanningProblem{3, T}) where {T}
	rng = planner.seed === nothing ? Xoshiro() : Xoshiro(planner.seed)
	W, goal = problem.workspace, problem.goal.region.c
	states = [problem.start]
	sizehint!(states, planner.n_samples + 1)
	for i in 1:planner.n_samples
		u = W.lo + (W.hi - W.lo) .* rand(rng, SVector{3, T})
		x = i <= planner.goal_fraction * planner.n_samples ? SVector(goal[1], goal[2], u[3]) : u
		is_free_state(problem.checker, x) && push!(states, x)
	end
	sort!(view(states, 2:length(states)); by = x -> x[3])
	return states
end

"For each state the edges `(parent, cost)` that lead to it within the speed limit and the reach. States are processed in parallel."
function _incoming_edges(states::Vector{SVector{3, T}}, problem, vmax, back) where {T}
	# possible parents lie in a cone of height `back` behind a state: search the ball around it, in units of time
	scale = SVector(1 / vmax, 1 / vmax, one(T))
	index = KDTree([x .* scale for x in states])
	return tmap(eachindex(states)) do j
		x = states[j]
		c = (x - SVector(zero(T), zero(T), back / 2)) .* scale
		out = Tuple{Int, T}[]
		for i in inrange(index, c, back * sqrt(T(5)) / 2)
			d = x - states[i]
			0 < d[3] <= back && d[1]^2 + d[2]^2 <= (vmax * d[3])^2 || continue
			is_free_motion(problem.checker, states[i], x) || continue
			push!(out, (i, problem.bvp.cost(states[i], x)))
		end
		out
	end
end

"Cost of the best path from the first state to every state, and its last parent. Parents come first in the order of time."
function _sweep(incoming::Vector{Vector{Tuple{Int, T}}}) where {T}
	costs, best = fill(T(Inf), length(incoming)), zeros(Int, length(incoming))
	costs[1] = zero(T)
	for j in 2:length(incoming), (i, c) in incoming[j]
		if costs[i] + c < costs[j]
			costs[j], best[j] = costs[i] + c, i
		end
	end
	return costs, best
end

"The reached part of the graph as a tree, with its states and costs."
function _reached_tree(states, costs::Vector{T}, best) where {T}
	tree = PlanningTree(length(states))
	id = zeros(Int, length(states))
	id[1] = 1
	kept, kept_costs = [states[1]], [zero(T)]
	for j in 2:length(states)
		isfinite(costs[j]) || continue
		id[j] = tree_add_node!(tree, id[best[j]])
		push!(kept, states[j])
		push!(kept_costs, costs[j])
	end
	return tree, kept, kept_costs
end

"Best path of the tree to the goal position, at any time."
function _solution(planner::SpaceTimeGraph, problem::PlanningProblem{3, T}, objective, tree, states, costs, elapsed) where {T}
	goal = problem.goal.region
	at_goal = [k for k in eachindex(states) if hypot(states[k][1] - goal.c[1], states[k][2] - goal.c[2]) <= goal.r]
	history = Tuple{Int, T, T}[]
	if isempty(at_goal)
		return PlannerSolution(:failed, SVector{3, T}[], T(Inf), T(Inf), tree, states, Int[], costs, elapsed, nothing, "SpaceTimeGraph", nothing, history)
	end
	value(k) = path_value(objective, costs[k], states[k][3] - problem.start[3])
	k = argmin(value, at_goal)
	path, indices = backtrack_path(tree, states, k)
	len = sum(hypot(b[1] - a[1], b[2] - a[2]) for (a, b) in zip(path, path[2:end]))
	push!(history, (planner.n_samples, elapsed, value(k)))
	return PlannerSolution(:success, path, value(k), len, tree, states, indices, costs, elapsed, nothing, "SpaceTimeGraph", nothing, history)
end

end # module SpaceTimePlanner
