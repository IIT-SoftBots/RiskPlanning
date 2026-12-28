# Connecting a new node to the tree: its best parent, and the neighbours that it improves.

# A cached entry means both a cost and a successful collision check. It holds in both directions for these costs on
# straight lines and for geometric checks.
const SymmetricStraightLineCost = Union{EuclideanLength,RDProb,RDRisk,RDProbHybrid}
can_reverse_cached_edge(bvp, checker) = false
can_reverse_cached_edge(::SteeringBVP{<:SingleIntegratorDynamics,<:SymmetricStraightLineCost}, ::CollisionChecker) = true

"Cost and collision check of an edge, with the costs of the edges around the newest node."
struct EdgeEvaluator{B, C, T, TO}
	bvp::B
	checker::C
	cache::EdgeCostCache{T}
	reversible::Bool # may an edge be reused in the other direction?
	timer::TO # of the kernels
end
EdgeEvaluator(bvp, checker, cache, timer = nothing) = EdgeEvaluator(bvp, checker, cache, can_reverse_cached_edge(bvp, checker), timer)

edge_cost(e::EdgeEvaluator, from, to) = @maybe_timeit e.timer "Steer: Cost Eval" e.bvp(from, to)
is_free(e::EdgeEvaluator, from, to) = @maybe_timeit e.timer "Collision Check" is_free_motion(e.checker, from, to)
remember!(e::EdgeEvaluator, idx, cost) = e.reversible && setcost!(e.cache, idx, cost)

"""
	choose_best_parent(state, x_new, nearest_idx, candidates, edges) -> (parent_idx, cost_to_come)

Cheapest way to `x_new`. The edge from the nearest node is already known to be free.
"""
function choose_best_parent(state, x_new, nearest_idx, candidates, edges::EdgeEvaluator)
	parent_idx = nearest_idx
	cost_nearest = edge_cost(edges, state.states[nearest_idx], x_new)
	best = state.costs[nearest_idx] + cost_nearest
	remember!(edges, nearest_idx, cost_nearest)
	for idx in candidates
		idx == nearest_idx && continue
		state.costs[idx] >= best && continue # even a free edge would not help
		is_free(edges, state.states[idx], x_new) || continue
		cost = edge_cost(edges, state.states[idx], x_new)
		remember!(edges, idx, cost)
		if state.costs[idx] + cost < best
			best = state.costs[idx] + cost
			parent_idx = idx
		end
	end
	return parent_idx, best
end

"Cost of the edge from the new node to `idx`, or `nothing` if it collides."
function cost_from_new(edges::EdgeEvaluator, state, new_idx, idx)
	edges.reversible && hascost(edges.cache, idx) && return cost(edges.cache, idx)
	is_free(edges, state.states[new_idx], state.states[idx]) || return nothing
	return edge_cost(edges, state.states[new_idx], state.states[idx])
end

"""
	rewire_neighbors!(state, planner, new_idx, candidates, parent_idx, edges, budget, changed) -> status

Make the new node the parent of each candidate that it reaches at a lower cost. `changed` holds the nodes whose cost the
last rewiring changed. Stops between two rewirings when the time is over.
"""
function rewire_neighbors!(state::RRTStarState, planner::RRTStar, new_idx, candidates, parent_idx, edges::EdgeEvaluator, budget::SearchBudget, changed::Vector{Int})
	exhausted(budget) && return :timed_out_graceful
	for (k, idx) in enumerate(candidates)
		(k & 63) == 0 && exhausted(budget) && return :timed_out_graceful
		idx == parent_idx && continue
		state.costs[new_idx] >= state.costs[idx] && continue # costs are not negative
		cost_through_new = cost_from_new(edges, state, new_idx, idx)
		cost_through_new === nothing && continue
		new_cost = state.costs[new_idx] + cost_through_new
		new_cost < state.costs[idx] || continue
		# With propagation disabled, stale descendant costs can hide an ancestor.
		!planner.propagate_cost && would_create_cycle(state.tree, idx, new_idx) && continue
		@maybe_timeit edges.timer "Graph Update" rewire_with_costs!(state.tree, state.costs, idx, new_idx, new_cost, planner.propagate_cost, changed)
		exhausted(budget) && return :timed_out_graceful
	end
	return :ok
end
