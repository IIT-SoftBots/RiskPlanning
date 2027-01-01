# Several ways around the obstacles in one sweep.
#
# Why. The refinement cannot move a path over an obstacle, so it ends on the sides that the graph chose. The cost of a rough
# path says little about the cost after refinement: in half of the 100 scenes of the note the best way was not the one that
# looked best in the graph. So every state keeps the best path for each way to it, and the best few ways are refined.
#
# What a way is. From every obstacle a ray goes down, in the direction -y, and moves with the predicted obstacle. The way of a
# path is how often it crosses each ray, to the right minus to the left. Paths with the same start and the same goal place
# and time that can be bent into each other without touching a nominal obstacle have the same numbers. Arrivals at other
# times may get other numbers although they look alike, because the obstacles have moved on: that costs a label, no more.
#
# Why the sweep is still right. The crossings of two edges in a row add up, like their costs. So the best path for a way
# consists of best paths for its parts, as long as the price of an edge does not depend on the path before it. It is exact if
# no state has to drop a way, and with `keep` labels per state it can miss ways that are poor at some state on the way.
# With `:carried` uncertainty each label has its own, so paths on different sides do not compete for a state.

"The best path to a state for one way around the obstacles: cost to come, crossings, where it came from, and its uncertainty."
struct Label{K, T, M}
	cost::T
	crossings::NTuple{K, Int8}
	state::Int
	label::Int
	memory::M
end

"Crossings of the ray below an obstacle by the straight step from `a` to `b`, in space and time: 1 to the right, -1 to the left."
@inline function _crossing(motion, a, b)
	p = SVector(a[1], a[2]) - nominal_position(motion, a[end])
	q = SVector(b[1], b[2]) - nominal_position(motion, b[end])
	(p[1] < 0) == (q[1] < 0) && return Int8(0)
	below = p[2] - p[1] * (q[2] - p[2]) / (q[1] - p[1]) < 0
	return below ? Int8(q[1] >= 0 ? 1 : -1) : Int8(0)
end
"The crossings of one edge, for each obstacle."
_crossings(c::EntryCountCost, a, b) = map(o -> _crossing(o.motion, a, b), c.targets)
_crossings(c::TieBreaker, a, b) = _crossings(c.entries, a, b)
function _crossings(c::BicycleEdge, a, b)
	path = drive(c, a, b)
	n = max(1, ceil(Int, path_length(path.arcs) / 0.2)) # the drive is bent: steps of at most 20 cm
	points = map(k -> (t = duration(path) * k / n; x = state_at(path, t)[1]; SVector(x[1], x[2], a[end] + t)), 0:n)
	return map(c.problem.scene.obstacles) do o
		sum(k -> _crossing(o.motion, points[k], points[k + 1]), 1:n; init = Int8(0))
	end
end

"What a label remembers of its path for the price of the next edge: nothing, unless the uncertainty is carried."
first_memory(cost) = nothing
"Price of an edge after a path with this memory, and the memory at its end."
extend(cost, memory, a, b) = (cost(a, b), nothing)
first_memory(c::CarriedEdge) = c.problem.first_error
extend(c::CarriedEdge, memory, a, b) = carried_price(c, memory, a, b)

"""
The labels of every state, the best first and at most `keep`. Edges are priced only while they can still enter a label: a
state with `keep` ways stops at the first parent whose best path costs more than its last one.
"""
function _ways_sweep(states::Vector{SVector{N, T}}, parents, cost, pruning, keep) where {N, T}
	none = ntuple(_ -> Int8(0), _n_obstacles(cost))
	memory = first_memory(cost)
	L = Label{length(none), T, typeof(memory)}
	labels = [L[] for _ in states]
	push!(labels[1], L(zero(T), none, 0, 0, memory))
	parents, reached = _reached_parents(states, parents, pruning)
	_in_time_order(parents, reached) do j
		mine, x = labels[j], states[j]
		order = sort!([(labels[i][1].cost + edge_lower_bound(cost, states[i], x), i) for i in parents[j] if !isempty(labels[i])])
		for (bound, i) in order
			length(mine) == keep && bound >= mine[end].cost && break
			_extend_labels!(mine, labels[i], i, states[i], x, cost, keep)
		end
	end
	return labels
end
_n_obstacles(c::EntryCountCost) = length(c.targets)
_n_obstacles(c::TieBreaker) = _n_obstacles(c.entries)
_n_obstacles(c::BicycleEdge) = length(c.problem.scene.obstacles)
_n_obstacles(c) = throw(ArgumentError("ways > 1 needs a cost that knows the obstacles: EntryCountCost, or plan a SceneProblem"))

function _extend_labels!(mine::Vector{Label{K, T, M}}, from, i, a, x, cost, keep) where {K, T, M}
	same = independent_edges(cost)
	price, after = extend(cost, from[1].memory, a, x)
	isfinite(price) || return nothing
	step = _crossings(cost, a, x)
	for (m, l) in enumerate(from)
		if m > 1 && !same
			length(mine) == keep && l.cost >= mine[end].cost && break
			price, after = extend(cost, l.memory, a, x)
		end
		_enter!(mine, Label{K, T, M}(l.cost + price, l.crossings .+ step, i, m, after), keep)
	end
	return nothing
end
"Put a label in its place, unless its way has a better one or `keep` other ways are better."
function _enter!(labels, new, keep)
	k = findfirst(l -> l.crossings == new.crossings, labels)
	k !== nothing && labels[k].cost <= new.cost && return nothing
	k === nothing ? (length(labels) == keep && new.cost >= labels[end].cost && return nothing) : deleteat!(labels, k)
	insert!(labels, searchsortedfirst(labels, new; by = l -> l.cost), new)
	length(labels) > keep && pop!(labels)
	return nothing
end

"All labels as one tree, in which a state appears once for each of its ways."
function _label_tree(states, labels)
	first_id = cumsum([1; length.(labels)[1:(end - 1)]])
	tree = PlanningTree(sum(length, labels))
	kept, costs, crossings = [states[1]], [labels[1][1].cost], [labels[1][1].crossings]
	for j in 2:length(states), l in labels[j]
		tree_add_node!(tree, first_id[l.state] + l.label - 1)
		push!(kept, states[j])
		push!(costs, l.cost)
		push!(crossings, l.crossings)
	end
	return tree, kept, costs, crossings
end

"The solution of the graph, and its best path for each of the `planner.ways` best ways around the obstacles, as `(states, value)`."
function _plan_ways(planner, problem::PlanningProblem{N, T}, objective, states, parents, pruning, start_time; keep = planner.ways) where {N, T}
	labels = _ways_sweep(states, parents, problem.bvp.cost, pruning, keep)
	tree, kept, costs, crossings = _label_tree(states, labels)
	graph = _solution(planner, problem, objective, tree, kept, costs, time() - start_time)
	best = Dict{eltype(crossings), Tuple{T, Int}}()
	for k in eachindex(kept)
		_at_goal(problem, kept[k]) || continue
		value = path_value(objective, costs[k], kept[k][end] - problem.start[end])
		value < get(best, crossings[k], (T(Inf), 0))[1] && (best[crossings[k]] = (value, k))
	end
	chosen = first(sort!(collect(values(best))), planner.ways)
	return graph, [(backtrack_path(tree, kept, k)[1], value) for (value, k) in chosen]
end
