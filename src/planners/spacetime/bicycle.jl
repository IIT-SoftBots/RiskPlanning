# A bicycle in the space-time graph: states `(x, y, θ, t)`, edges that are biarcs.

const CarriedEdge = BicycleEdge{<:Any, <:Any, Nothing}
function start_sweep!(c::CarriedEdge, n)
	resize!(c.carried, n)
	c.carried[1] = c.problem.first_error
	return nothing
end
price(c::CarriedEdge, states, i, j) = first(carried_price(c, c.carried[i], states[i], states[j]))
settle!(c::CarriedEdge, states, i, j) = (c.carried[j] = last(carried_price(c, c.carried[i], states[i], states[j])); nothing)
independent_edges(::CarriedEdge) = false

function _plan_bicycle(planner::SpaceTimeGraph, problem::SceneProblem, refine)
	cost = BicycleEdge(problem; planner.uncertainty)
	room, goal = problem.workspace, problem.goal
	search = PlanningProblem(push(problem.start, 0.0), GoalState(SVector(goal[1], goal[2], 0.0, 0.0), 1e-9),
		AxisAlignedBox(SVector(room.lo[1], room.lo[2], -Float64(π), 0.0), SVector(room.hi[1], room.hi[2], Float64(π), problem.horizon)),
		CollisionChecker(AxisAlignedBox{4, Float64}[]),
		SteeringBVP(problem.scene.robot.error.dynamics, cost, BoundedSpeed(top_speed(problem), something(planner.reach, 3.0))))
	graph = plan!(planner, search; problem.objective)
	is_successful(graph) || return failed(graph, graph.planning_time)
	states, refinement_time = graph.path, 0.0
	if refine
		refinement_time = @elapsed states = _search_again(planner, search, problem.objective, graph)
	end
	return solved(problem, _driven(cost, states), graph, graph.planning_time, refinement_time)
end
"The path through the states of a plan."
function _driven(cost, states)
	pieces = [drive(cost, a, b) for (a, b) in zip(states, states[2:end])]
	return ArcPath(pop(states[1]), reduce(vcat, map(p -> p.speeds, pieces)), reduce(vcat, map(p -> p.arcs, pieces)))
end

"""
Improve a plan by new graphs around it, each in a narrower band than the last: states near random places of the plan, near
in pose and in time, and arrivals near its arrival.

Why not gradients. A biarc exists only if the steering allows it, and its speed follows from the time, so moving a state can
break an edge. A new graph has no such trouble. The states of the plan are always among the new ones, so the result is never
worse, and its value prunes the new graph from the start. Like the refinement of a sliding robot, it stays on its side of the
obstacles. A state keeps `most` random parents: in a narrow band nearly all of them are alike.
"""
function _search_again(planner, search, objective, graph; rounds = 4, samples = 600, most = 25)
	rng, cost = Xoshiro(something(planner.seed, rand(UInt32)) + 1), search.bvp.cost
	best, value = graph.path, graph.cost
	for round in 1:rounds
		states = _states_around(rng, search, best, samples, 0.6^(round - 1))
		parents = _candidate_parents(states, search, search.bvp.constraints.vmax, _reach(planner, search); warn = false)
		kept = Set(best)
		parents = [length(p) <= most ? p : [filter(i -> states[i] in kept, p); rand(rng, p, most)] for p in parents]
		start_sweep!(cost, length(states))
		costs, chosen = _lazy_sweep(states, map(unique!, parents), cost, Pruning(states, search, objective, value))
		again = _solution(planner, search, objective, _reached_tree(states, costs, chosen)..., 0.0)
		if is_successful(again) && again.cost < value
			best, value = again.path, again.cost
		end
	end
	return best
end
function _states_around(rng, search, plan, samples, width)
	cost, goal, horizon = search.bvp.cost, search.goal.region.c, search.workspace.hi[4]
	path, arrival = _driven(cost, plan), plan[end]
	states = copy(plan)
	for k in 1:samples
		noise = width * SVector(0.5, 0.5, 0.3, 0.5) .* randn(rng, SVector{4, Float64})
		x = if k <= samples ÷ 12 # arrivals
			SVector(goal[1], goal[2], arrival[3] + noise[3], arrival[4] + noise[4])
		else
			t = duration(path) * rand(rng)
			push(state_at(path, t)[1], t) + noise
		end
		0 < x[4] <= horizon && body_fits(cost.problem, pop(x)) && push!(states, x)
	end
	sort!(view(states, 2:length(states)); by = last)
	return states
end

_reach(planner::SpaceTimeGraph, problem::PlanningProblem{4}) =
	planner.reach_schedule(problem.bvp.constraints.reach, planner.n_samples, planner.n_samples, 4)

"""
The start and random poses at random times, in order of time, for which the body is in the room. A fraction of them lies at
the goal position. See `SpaceTimeSampler` for the headings.
"""
function _sample_states(planner::SpaceTimeGraph, problem::PlanningProblem{4, T}) where {T}
	rng = planner.seed === nothing ? Xoshiro() : Xoshiro(planner.seed)
	scene_problem, sampler = problem.bvp.cost.problem, planner.sampler
	W, goal, start = problem.workspace, problem.goal.region.c, problem.start
	forward = atan(goal[2] - start[2], goal[1] - start[1])
	states = [start]
	sizehint!(states, planner.n_samples + 1)
	for i in 1:planner.n_samples
		u = W.lo + (W.hi - W.lo) .* rand(rng, SVector{4, T})
		θ = forward + (2rand(rng, T) - 1) * T(rand(rng) < sampler.any_heading ? π : sampler.heading_spread)
		x = i <= sampler.goal_bias * planner.n_samples ? SVector(goal[1], goal[2], θ, u[4]) : SVector(u[1], u[2], θ, u[4])
		body_fits(scene_problem, pop(x)) && push!(states, x)
	end
	sort!(view(states, 2:length(states)); by = last)
	return states
end

"For each state the earlier states from which it can be driven to in time, in parallel. The room is checked with the price."
function _candidate_parents(states::Vector{SVector{4, T}}, problem, vmax, back; warn = true) where {T}
	scale = SVector(1 / vmax, 1 / vmax, one(T))
	flat(x) = SVector(x[1], x[2], x[4]) .* scale
	index = KDTree(map(flat, states))
	bicycle, slowest = problem.bvp.dynamics, problem.bvp.cost.problem.scene.robot.speeds[1]
	parents = tmap(eachindex(states)) do j
		x = states[j]
		out = Int[]
		for i in inrange(index, flat(x) - SVector(zero(T), zero(T), back / 2), back * sqrt(T(5)) / 2)
			0 < x[4] - states[i][4] <= back || continue
			drive(bicycle, states[i], x, slowest, vmax) === nothing || push!(out, i)
		end
		out
	end
	average = sum(length, parents) / length(parents)
	warn && average < 10 && @warn "Each state has only about $(round(average; digits = 1)) possible parents, so the plan may be poor. Use a larger reach or more samples."
	return parents
end
