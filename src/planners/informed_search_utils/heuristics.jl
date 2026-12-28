@inline optimistic_edge_cost(cost, x_from::SVector{N,T}, x_to::SVector{N,T}) where {N,T} = zero(T)
@inline optimistic_edge_cost(::EuclideanLength, x_from::SVector, x_to::SVector) = norm(x_to - x_from)
@inline optimistic_edge_cost(cost::RDProbHybrid, x_from::SVector, x_to::SVector) = cost(x_from, x_to)

uses_optimistic_edge_cache(cost) = false
uses_optimistic_edge_cache(::RDProbHybrid) = true
optimistic_edge_cost_is_exact(cost) = false
optimistic_edge_cost_is_exact(::Union{EuclideanLength,RDProbHybrid}) = true

within_edge_cost_budget(cost, edge_cost, budget) = edge_cost <= budget
within_edge_cost_budget(::EuclideanLength, edge_cost, budget) = true

@inline static_point_cost_lower_bound(cost, x_from::SVector{N,T}, x_to::SVector{N,T}) where {N,T} = zero(T)
@inline static_point_cost_lower_bound(::EuclideanLength, x_from::SVector, x_to::SVector) = norm(x_to - x_from)
@inline static_point_cost_lower_bound(cost::RDProbHybrid, x_from::SVector, x_to::SVector) = cost.λ * norm(x_to - x_from)

@inline static_goal_cost_lower_bound(cost, goal::GoalState, x::SVector{N,T}) where {N,T} = zero(T)
@inline function static_goal_cost_lower_bound(::EuclideanLength, goal::GoalState, x::SVector{N,T}) where {N,T}
	return max(norm(x - goal.region.c) - goal.region.r, zero(T))
end
@inline function static_goal_cost_lower_bound(cost::RDProbHybrid, goal::GoalState, x::SVector{N,T}) where {N,T}
	return cost.λ * max(norm(x - goal.region.c) - goal.region.r, zero(T))
end

@inline function edge_cost_lower_bound(problem::PlanningProblem, x_from, x_to, requested::Bool)
	return requested ? optimistic_edge_cost(problem.bvp.cost, x_from, x_to) : zero(eltype(x_from))
end

@inline function cached_edge_cost_lower_bound!(cache, key, problem::PlanningProblem, x_from, x_to, requested::Bool)
	if requested && uses_optimistic_edge_cache(problem.bvp.cost)
		return get!(cache, key) do
			optimistic_edge_cost(problem.bvp.cost, x_from, x_to)
		end
	end
	return edge_cost_lower_bound(problem, x_from, x_to, requested)
end

@inline function cost_to_come_lower_bound(problem::PlanningProblem, x, requested::Bool)
	return requested ? static_point_cost_lower_bound(problem.bvp.cost, problem.start, x) : zero(eltype(x))
end

@inline function cost_to_go_lower_bound(problem::PlanningProblem, x, requested::Bool)
	return requested ? static_goal_cost_lower_bound(problem.bvp.cost, problem.goal, x) : zero(eltype(x))
end

supports_informed_sampling(problem::PlanningProblem, requested::Bool) =
	requested && supports_informed_sampling(problem.bvp.cost)
supports_informed_sampling(cost) = false
supports_informed_sampling(::EuclideanLength) = true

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
