# Which states can still be part of the best plan? A state has a fixed time, so the earliest arrival at the goal from it is
# known: a straight drive at the speed limit. An objective does not fall with the time or with the accumulated cost, so the
# value of that drive, as if it cost nothing more, is a lower bound on every plan through the state.
#
# Why this cannot change the plan. Every state of the best plan passes the test: its lower bound is at most the value of the
# best plan, which is at most the value of any plan already found. So only states off the best plan are dropped.
# Why it pays. A state far from the goal at a late time is as likely to be sampled as a useful one. On pedestrian scenes
# nearly half of the edges led to states that could not reach the goal before the horizon, and more to states that could not
# beat the plan that was found in the end. See DESIGN.md.

"What a state is compared with: the last arrival at the goal among the samples, and the value of a plan already found."
struct Pruning{P, O, T}
	problem::P
	objective::O
	value::T
	latest::T
end
Pruning(states::AbstractVector, problem, objective, value) =
	Pruning(problem, objective, value, maximum(x -> _at_goal(problem, x) ? x[end] : oftype(x[end], -Inf), states))

"Can a state `x` that is reached at cost `cost_to_come` be part of a plan as good as the one already found?"
function _useful(p::Pruning, x, cost_to_come)
	start, goal = p.problem.start, p.problem.goal.region
	arrival = x[end] + max(hypot(x[1] - goal.c[1], x[2] - goal.c[2]) - goal.r, 0) / p.problem.bvp.constraints.vmax
	slack = 1e-9 * (1 + arrival) # rounding must not drop a state of the best plan
	arrival <= p.latest + slack || return false
	return path_value(p.objective, cost_to_come, arrival - start[end] - slack) <= p.value * (1 + 1e-9)
end
_useful(::Nothing, x, cost_to_come) = true

"""
The best plan on every `share`-th state: the states, their costs and parents, and its value. A subset of the states has about `1 / share²` of the edges, so this costs
little, and its path is a path of the whole graph, so its value is safe to compare with. A poor first plan only prunes less.

With fixed prices the whole graph finds this plan or a better one. With `:carried` uncertainty it may not, so `plan!` falls
back on this one.
"""
function _first_plan(sweep, states, parents, problem, pruning; share = 4)
	chosen = 1:share:length(states)
	some = [[(i - 1) ÷ share + 1 for i in parents[j] if (i - 1) % share == 0] for j in chosen]
	start_sweep!(problem.bvp.cost, length(chosen))
	costs, best = sweep(states[chosen], some, problem.bvp.cost, pruning)
	value = minimum(zip(chosen, costs)) do (j, c)
		isfinite(c) && _at_goal(problem, states[j]) ? path_value(pruning.objective, c, states[j][end] - problem.start[end]) : oftype(c, Inf)
	end
	return (; states = states[chosen], costs, best, value)
end
