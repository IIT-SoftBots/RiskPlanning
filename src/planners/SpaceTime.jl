"""
Planning in space-time on a random graph. Every edge goes forward in time, so the graph has no cycles and one sweep
over the vertices in order of time gives the best path in the graph: no priority queue and no rewiring.

States are `(x, y, t)` for a robot that slides and `(x, y, θ, t)` for a bicycle. The time is always the last number, and the
sweeps and the pruning do not care about the others.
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
using ..SceneProblems: TieBreaker, search_problem, sliding_region, body_fits, touches, top_speed, solved, failed
using ..BicycleEdges
using ..BicycleEdges: carried_price
using ..Scenes: nominal_position
using ..ErrorModels: BicycleError
using ..SolutionUtils: backtrack_path, is_successful
using LinearAlgebra
using NearestNeighbors
using OhMyThreads
using Random
using StaticArrays

export SpaceTimeGraph, SpaceTimeSampler

"""
	SpaceTimeSampler(; goal_bias = 0.02, heading_spread = 5π / 9, any_heading = 0.2, straight = 0.2)

How `SpaceTimeGraph` draws its states: uniform in the room and in time, a share `goal_bias` of them at the goal. For a robot
that turns, headings are within `heading_spread` of the way to the goal; a share `any_heading` of them is any heading, so that
no path is excluded. A share `straight` of its states lies straight ahead of another one or straight behind it, with the same
heading and a time that fits: two random poses are never exactly in line, so without them no edge would be a straight drive.
"""
Base.@kwdef struct SpaceTimeSampler
	goal_bias::Float64 = 0.02
	heading_spread::Float64 = 5π / 9
	any_heading::Float64 = 0.2
	straight::Float64 = 0.2
end

"""
	SpaceTimeGraph(; n_samples = 3000, reach = nothing, reach_schedule = constant_radius_fn, sampler = SpaceTimeSampler(), seed = nothing,
		lazy = true, prune = true, ways = 1)

Planner for a cost that depends on the time of travel. The `sampler` draws
`n_samples` states `(x, y, t)` in the workspace, some of them at the goal, and connects two states if the second can be reached from the first within
the speed limit and within `reach` seconds, the search radius (by default that of the problem). With
`reach_schedule = OptimalRadius()` it shrinks with `n_samples`, and the plans still converge to the best one. Every state
needs some ten possible parents (`expected_parents`); with too few the plans zigzag.

With `lazy = true` an edge is priced only if it can still improve its state: parents that cannot be reached from the
start are skipped, and the others are tried from the cheapest cost to come. The costs are those of `lazy = false`, which
prices every edge first; only among parents that tie exactly may the choice differ.

With `prune = true` states that cannot be part of the best plan are left out before their edges are priced. A state has a
fixed time, so a straight drive at top speed tells how early it can reach the goal: too late for the horizon, or too late to
beat a first plan that is found on a quarter of the states. The plan is the same; the tree has fewer branches.

With `ways > 1` every state keeps its best path for up to that many ways around the obstacles, and the best of these ways are
all refined, in parallel. The refinement cannot change sides, and the way that looks best in the graph is often not the best
one in the end. This prices more edges. It is always lazy.

For a bicycle the edges are arcs, with a straight piece between them where `straight = true` and it fits, else biarcs. They are
driven at the constant speed that arrives on time. `turning` is a price on the curvature (see `BicycleEdge`), and `uncertainty` says what the price of an edge assumes:
- `:settled` gives every edge the uncertainty that the feedback settles at, for its speed and curvature. Then the
  cost of an edge does not depend on the path before it, and the sweep finds the best path of the graph for these costs.
- `:carried` propagates the real uncertainty of the best path to each state. It is also right without feedback, but it may miss
  the best path, because a path that arrives with more risk and less uncertainty is dropped.
"""
Base.@kwdef struct SpaceTimeGraph{F <: Function} <: AbstractPlanner
	n_samples::Int = 3000
	reach::Union{Nothing, Float64} = nothing
	reach_schedule::F = constant_radius_fn
	sampler::SpaceTimeSampler = SpaceTimeSampler()
	seed::Union{Nothing, Int} = nothing
	lazy::Bool = true
	prune::Bool = true
	ways::Int = 1
	uncertainty::Symbol = :settled
	turning::Float64 = 0.0
	straight::Bool = true
end

"""
	plan!(planner::SpaceTimeGraph, problem::PlanningProblem; objective = EdgeCosts()) -> PlannerSolution

With `objective = SoftRiskLimit(...)` or `WeightedTime(...)` the edges cost their expected entries alone. One sweep is
enough and gives the best path in the graph: all paths to a state arrive at the same time, so the one with the least risk is
the best of them for every objective that does not fall with the risk. Only the choice among the arrivals at the goal
changes. The `cost` of the solution is then the value of the objective, and `costs_to_come` are expected entries.
"""
function PlanningCore.plan!(planner::SpaceTimeGraph, problem::PlanningProblem{N, T}, finder_factory = nothing; objective::AbstractPathObjective = EdgeCosts()) where {N, T}
	_check_cost(objective, problem.bvp.cost)
	start_time = time()
	return first(_plan_on(planner, problem, objective, _sample_states(planner, problem), start_time))
end
"""
The solution of the graph on the `states`, which are in order of time and begin with the start, and the paths to refine as
`(states, value)`, the best first: one for each way around the obstacles, or only the best if `planner.ways` is 1.
"""
function _plan_on(planner::SpaceTimeGraph, problem::PlanningProblem{N, T}, objective, states, start_time) where {N, T}
	vmax, back = problem.bvp.constraints.vmax, _reach(planner, problem)
	sweep = planner.lazy ? _lazy_sweep : _eager_sweep
	if planner.prune
		in_time = Pruning(states, problem, objective, T(Inf))
		states = [x for x in states if _useful(in_time, x, zero(T))]
		parents = _candidate_parents(states, problem, vmax, back)
		first_plan = _first_plan(sweep, states, parents, problem, in_time)
		pruning = Pruning(states, problem, objective, first_plan.value)
	else
		parents, pruning, first_plan = _candidate_parents(states, problem, vmax, back), nothing, nothing
	end
	if planner.ways > 1
		plan, paths = _plan_ways(planner, problem, objective, states, parents, pruning, start_time)
	else
		cost = problem.bvp.cost
		start_sweep!(cost, length(states))
		costs, best = sweep(states, parents, cost, pruning)
		plan = _solution(planner, problem, objective, _reached_tree(states, costs, best)..., time() - start_time)
		paths = is_successful(plan) ? [(plan.path, plan.cost)] : typeof((plan.path, plan.cost))[]
	end
	# if the price of an edge depends on the path before it, a state may drop the path of the first plan for one that ends worse
	if first_plan !== nothing && plan.cost > first_plan.value * (1 + 1e-9)
		plan = _solution(planner, problem, objective, _reached_tree(first_plan.states, first_plan.costs, first_plan.best)..., time() - start_time)
		pushfirst!(paths, (plan.path, plan.cost))
	end
	return plan, paths
end

"""
	plan!(planner::SpaceTimeGraph, problem::SceneProblem; refine = true) -> SceneSolution

Search the graph for the objective of the problem and improve the path, unless `refine = false`: with L-BFGS for a robot that
slides, with more graphs in a narrowing band around the path for a bicycle.
"""
function PlanningCore.plan!(planner::SpaceTimeGraph, problem::SceneProblem; refine::Bool = true)
	problem.scene.robot.error isa BicycleError && return _plan_bicycle(planner, problem, refine)
	search = search_problem(problem, something(planner.reach, 2.0))
	parents = expected_parents(planner, search)
	parents < 10 && @warn "Each state has only about $(round(parents; digits = 1)) possible parents, so the plan will zigzag. Use a larger reach or more samples."
	graph, paths = _plan_on(planner, search, problem.objective, _sample_states(planner, search), time())
	is_successful(graph) || return failed(graph, graph.planning_time)
	refinement_time = 0.0
	if refine
		cost, region = EntryCountCost(problem.scene), sliding_region(problem)
		refinement_time = @elapsed paths = tmap(((path, _),) -> refine_path(cost, path, top_speed(problem); problem.objective, workspace = region, problem.horizon), paths)
	end
	return solved(problem, [(space_time_path(states), value) for (states, value) in paths], graph, graph.planning_time, refinement_time)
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
	sort!(view(states, 2:length(states)); by = last)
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
function _solution(planner::SpaceTimeGraph, problem::PlanningProblem{N, T}, objective, tree, states, costs, elapsed) where {N, T}
	at_goal = [k for k in eachindex(states) if _at_goal(problem, states[k])]
	history = Tuple{Int, T, T}[]
	if isempty(at_goal)
		return PlannerSolution(:failed, SVector{N, T}[], T(Inf), T(Inf), tree, states, Int[], costs, elapsed, nothing, "SpaceTimeGraph", nothing, history)
	end
	value(k) = path_value(objective, costs[k], states[k][end] - problem.start[end])
	k = argmin(value, at_goal)
	path, indices = backtrack_path(tree, states, k)
	len = sum(hypot(b[1] - a[1], b[2] - a[2]) for (a, b) in zip(path, path[2:end]); init = zero(T))
	push!(history, (planner.n_samples, elapsed, value(k)))
	return PlannerSolution(:success, path, value(k), len, tree, states, indices, costs, elapsed, nothing, "SpaceTimeGraph", nothing, history)
end

include("spacetime/pruning.jl")
include("spacetime/sweeps.jl")
include("spacetime/bicycle.jl")
include("spacetime/ways.jl")

end # module SpaceTimePlanner
