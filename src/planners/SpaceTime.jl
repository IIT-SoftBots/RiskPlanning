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
using ..SceneProblems: search_problem, sliding_region, top_speed, solved, failed
using ..SolutionUtils: backtrack_path, is_successful
using LinearAlgebra
using NearestNeighbors
using OhMyThreads
using Random
using StaticArrays

export SpaceTimeGraph, SpaceTimeSampler

"""
	SpaceTimeSampler(; goal_bias = 0.02, heading_spread = 5π / 9, any_heading = 0.2)

How `SpaceTimeGraph` draws its states: uniform in the room and in time, a share `goal_bias` of them at the goal. For a robot
that turns, headings are within `heading_spread` of the way to the goal; a share `any_heading` of them is any heading, so that
no path is excluded.
"""
Base.@kwdef struct SpaceTimeSampler
	goal_bias::Float64 = 0.02
	heading_spread::Float64 = 5π / 9
	any_heading::Float64 = 0.2
end

"""
	SpaceTimeGraph(; n_samples = 3000, reach = nothing, reach_schedule = constant_radius_fn, sampler = SpaceTimeSampler(), seed = nothing, lazy = true, prune = true)

Planner for a cost that depends on the time of travel. The `sampler` draws
`n_samples` states `(x, y, t)` in the workspace, some of them at the goal, and connects two states if the second can be reached from the first within
the speed limit and within `reach` seconds, the search radius (by default that of the problem). With
`reach_schedule = OptimalRadius()` it shrinks with `n_samples`, and the plans still converge to the best one. Every state
needs some ten possible parents (`expected_parents`); with too few the plans zigzag.

With `lazy = true` an edge is priced only if it can still improve its state: parents that cannot be reached from the
start are skipped, and the others are tried from the cheapest cost to come. The costs are those of `lazy = false`, which
prices every edge first; only among parents that tie exactly may the choice differ.

With `prune = true` states that cannot be part of the best plan are left out before their edges are priced. A state has a
fixed time, so a straight drive at `vmax` tells how early it can reach the goal: too late for the horizon, or too late to
beat a first plan that is found on a quarter of the states. The plan is the same; the tree has fewer branches.
"""
Base.@kwdef struct SpaceTimeGraph{F <: Function} <: AbstractPlanner
	n_samples::Int = 3000
	reach::Union{Nothing, Float64} = nothing
	reach_schedule::F = constant_radius_fn
	sampler::SpaceTimeSampler = SpaceTimeSampler()
	seed::Union{Nothing, Int} = nothing
	lazy::Bool = true
	prune::Bool = true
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
	vmax, back = problem.bvp.constraints.vmax, _reach(planner, problem)
	sweep = planner.lazy ? _lazy_sweep : _eager_sweep
	if planner.prune
		in_time = Pruning(states, problem, objective, T(Inf))
		states = [x for x in states if _useful(in_time, x, zero(T))]
		parents = _candidate_parents(states, problem, vmax, back)
		pruning = Pruning(states, problem, objective, _first_value(sweep, states, parents, problem, in_time))
	else
		parents, pruning = _candidate_parents(states, problem, vmax, back), nothing
	end
	costs, best = sweep(states, parents, problem.bvp.cost, pruning)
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
		refinement_time = @elapsed states, _ = refine_path(EntryCountCost(problem.scene), graph.path, top_speed(problem); problem.objective,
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
		x = i <= planner.sampler.goal_bias * planner.n_samples ? SVector(goal[1], goal[2], u[3]) : u
		is_free_state(problem.checker, x) && push!(states, x)
	end
	sort!(view(states, 2:length(states)); by = x -> x[3])
	return states
end

"For each state the earlier states that reach it within the speed limit, the reach and free space, in parallel."
function _candidate_parents(states::Vector{SVector{3, T}}, problem, vmax, back) where {T}
	# possible parents lie in a cone of height `back` behind a state: search the ball around it, in units of time
	scale = SVector(1 / vmax, 1 / vmax, one(T))
	index = KDTree([x .* scale for x in states])
	return tmap(eachindex(states)) do j
		x = states[j]
		c = (x - SVector(zero(T), zero(T), back / 2)) .* scale
		out = Int[]
		for i in inrange(index, c, back * sqrt(T(5)) / 2)
			d = x - states[i]
			0 < d[3] <= back && d[1]^2 + d[2]^2 <= (vmax * d[3])^2 || continue
			is_free_motion(problem.checker, states[i], x) || continue
			push!(out, i)
		end
		out
	end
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

_at_goal(problem, x) = (goal = problem.goal.region; hypot(x[1] - goal.c[1], x[2] - goal.c[2]) <= goal.r)

"Best path of the tree to the goal position, at any time."
function _solution(planner::SpaceTimeGraph, problem::PlanningProblem{3, T}, objective, tree, states, costs, elapsed) where {T}
	at_goal = [k for k in eachindex(states) if _at_goal(problem, states[k])]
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

include("spacetime/pruning.jl")
include("spacetime/sweeps.jl")

end # module SpaceTimePlanner
