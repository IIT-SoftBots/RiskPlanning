use_euclidean_heuristic(problem::PlanningProblem, requested::Bool) = requested && problem.bvp.cost isa EuclideanLength

@inline function edge_lower_bound(x_from::SVector{N,T}, x_to::SVector{N,T}, use_heuristic::Bool) where {N,T}
	return use_heuristic ? norm(x_to - x_from) : zero(T)
end

@inline function cost_to_go_lower_bound(goal::GoalState, x::SVector{N,T}, use_heuristic::Bool) where {N,T}
	if !use_heuristic
		return zero(T)
	end
	return max(norm(x - goal.region.c) - goal.region.r, zero(T))
end

@inline unit_ball_measure(dim::Int) = pi^(dim / 2) / gamma(dim / 2 + 1)
@inline workspace_measure(workspace) = prod(workspace.hi - workspace.lo)

"""
	bit_ait_rgg_radius_fn(eta, n_total, n_current, dim, measure)

Radius-disc random-geometric-graph schedule used by BIT*/AIT* theory. See:
BIT*: https://arxiv.org/abs/1405.5848
AIT*: https://arxiv.org/abs/2002.06599
"""
function bit_ait_rgg_radius_fn(eta, n_total, n_current, dim, measure)
	T = typeof(float(eta))
	q = max(n_current, 2)
	zeta = unit_ball_measure(dim)
	return T(eta) * T(2) * (one(T) + one(T) / T(dim))^(one(T) / T(dim)) *
		(T(measure) / T(zeta))^(one(T) / T(dim)) * (log(T(q)) / T(q))^(one(T) / T(dim))
end

function compute_radius(radius_computer, eta, n_total::Int, n_current::Int, dim::Int, workspace)
	measure = workspace_measure(workspace)
	if applicable(radius_computer, eta, n_total, n_current, dim, measure)
		return radius_computer(eta, n_total, n_current, dim, measure)
	end
	return radius_computer(eta, n_total, n_current, dim)
end
