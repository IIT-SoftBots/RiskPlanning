module InformedSearchUtils

using StaticArrays
using LinearAlgebra
using SpecialFunctions: gamma
using ..CollisionChecking
using ..PlanningCore
using ..NeighborFinders
using ..RiskCostsDefinitions
using ..SamplingUtils
using ..SolutionUtils

export BatchInformedSearchState, BatchEdge
export make_batch_state, add_batch_node!, rewire_batch_node!, would_create_cycle
export sample_batch!, make_sample_finder, index_sample_batch!, consume_sample!
export bit_ait_rgg_radius_fn, compute_radius, active_sample_count, prune_informed_graph!
export CachedEdge, edge_is_invalid, cached_edge_cost, cache_valid_edge!, cache_invalid_edge!, prune_edge_cache!
export edge_lower_bound, cost_to_go_lower_bound, use_euclidean_heuristic
export record_first_solution!

mutable struct BatchInformedSearchState{N,T,F<:NeighborFinder{N,T}}
	tree::PlanningTree
	states::Vector{SVector{N,T}}
	costs::Vector{T}
	finder::F
	node_count::Int
	node_active::Vector{Bool}
	samples::Vector{SVector{N,T}}
	sample_active::Vector{Bool}
end

struct BatchEdge
	parent::Int
	target::Int
	target_is_tree::Bool
end

function make_batch_state(
	problem::PlanningProblem{N,T},
	max_nodes::Int,
	finder_factory,
) where {N,T}
	states = Vector{SVector{N,T}}(undef, max_nodes)
	states[1] = problem.start
	costs = Vector{T}(undef, max_nodes)
	costs[1] = zero(T)
	node_active = fill(false, max_nodes)
	node_active[1] = true
	tree = PlanningTree(max_nodes)
	finder = finder_factory(view(states, 1:1), problem.workspace)
	state = BatchInformedSearchState(
		tree,
		states,
		costs,
		finder,
		1,
		node_active,
		SVector{N,T}[],
		Bool[],
	)
	return state, string(nameof(typeof(finder)))
end

function add_batch_node!(state::BatchInformedSearchState, new_state, parent_idx::Int, cost_to_come)
	new_idx = tree_add_node!(state.tree, parent_idx)
	state.node_count = state.tree.node_count
	state.states[new_idx] = new_state
	state.costs[new_idx] = cost_to_come
	state.node_active[new_idx] = true
	state.finder = update_finder!(state.finder, new_state, new_idx, state.states)
	return new_idx
end

struct CachedEdge{T}
	status::UInt8
	cost::T
end

const EDGE_VALID = UInt8(1)
const EDGE_INVALID = UInt8(2)

@inline function edge_is_invalid(edge_cache::Dict{BatchEdge,CachedEdge{T}}, edge::BatchEdge) where {T}
	entry = get(edge_cache, edge, nothing)
	return entry !== nothing && entry.status == EDGE_INVALID
end

@inline function cached_edge_cost(edge_cache::Dict{BatchEdge,CachedEdge{T}}, edge::BatchEdge) where {T}
	entry = get(edge_cache, edge, nothing)
	entry === nothing && return nothing
	entry.status == EDGE_VALID || return nothing
	return entry.cost
end

@inline function cache_valid_edge!(edge_cache::Dict{BatchEdge,CachedEdge{T}}, edge::BatchEdge, cost::T) where {T}
	edge_cache[edge] = CachedEdge{T}(EDGE_VALID, cost)
	return nothing
end

@inline function cache_invalid_edge!(edge_cache::Dict{BatchEdge,CachedEdge{T}}, edge::BatchEdge) where {T}
	edge_cache[edge] = CachedEdge{T}(EDGE_INVALID, T(Inf))
	return nothing
end

function prune_edge_cache!(edge_cache::Dict{BatchEdge,CachedEdge{T}}, state::BatchInformedSearchState) where {T}
	for edge in collect(keys(edge_cache))
		parent_active = 1 <= edge.parent <= state.node_count && state.node_active[edge.parent]
		target_active = if edge.target_is_tree
			1 <= edge.target <= state.node_count && state.node_active[edge.target]
		else
			1 <= edge.target <= length(state.sample_active) && state.sample_active[edge.target]
		end
		(parent_active && target_active) || delete!(edge_cache, edge)
	end
	return nothing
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

active_sample_count(state::BatchInformedSearchState) = count(identity, state.sample_active)

function mark_ancestors_to_keep!(keep::Vector{Bool}, tree::PlanningTree, node_idx::Int)
	curr = node_idx
	while curr != 0
		keep[curr] = true
		curr = tree_get_parent(tree, curr)
	end
	return nothing
end

function prune_informed_graph!(
	state::BatchInformedSearchState,
	sample_finder,
	problem::PlanningProblem,
	best_cost::T,
	use_h::Bool,
) where {T}
	isfinite(best_cost) || return (nodes_pruned = 0, samples_pruned = 0)

	keep_nodes = fill(false, state.node_count)
	best_goal_idx, _ = find_best_goal_node_cost(state, problem.goal)
	best_goal_idx != -1 && mark_ancestors_to_keep!(keep_nodes, state.tree, best_goal_idx)

	for node_idx in 1:state.node_count
		state.node_active[node_idx] || continue
		x = state.states[node_idx]
		lower_bound = state.costs[node_idx] + cost_to_go_lower_bound(problem.goal, x, use_h)
		lower_bound < best_cost && mark_ancestors_to_keep!(keep_nodes, state.tree, node_idx)
	end

	nodes_pruned = 0
	for node_idx in 1:state.node_count
		if state.node_active[node_idx] && !keep_nodes[node_idx]
			state.node_active[node_idx] = false
			nodes_pruned += 1
		end
	end

	samples_pruned = 0
	for sample_idx in eachindex(state.samples)
		state.sample_active[sample_idx] || continue
		x = state.samples[sample_idx]
		lower_bound = edge_lower_bound(problem.start, x, use_h) + cost_to_go_lower_bound(problem.goal, x, use_h)
		if lower_bound >= best_cost
			consume_sample!(sample_finder, state, sample_idx)
			samples_pruned += 1
		end
	end

	return (nodes_pruned = nodes_pruned, samples_pruned = samples_pruned)
end

function would_create_cycle(tree::PlanningTree, node_idx::Int, new_parent_idx::Int)
	curr = new_parent_idx
	while curr != 0
		curr == node_idx && return true
		curr = tree_get_parent(tree, curr)
	end
	return false
end

function propagate_cost_delta!(state::BatchInformedSearchState, start_idx::Int, cost_delta, qbuf::Vector{Int})
	empty!(qbuf)
	push!(qbuf, start_idx)
	front = 1
	while front <= length(qbuf)
		curr = qbuf[front]
		front += 1
		@inbounds for child in tree_get_children(state.tree, curr)
			state.costs[child] -= cost_delta
			push!(qbuf, child)
		end
	end
	return nothing
end

function rewire_batch_node!(
	state::BatchInformedSearchState,
	node_idx::Int,
	new_parent_idx::Int,
	new_cost,
	propagate_cost::Bool,
	qbuf::Vector{Int},
)
	cost_delta = state.costs[node_idx] - new_cost
	tree_rewire!(state.tree, node_idx, new_parent_idx)
	state.costs[node_idx] = new_cost
	propagate_cost && propagate_cost_delta!(state, node_idx, cost_delta, qbuf)
	return nothing
end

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

@inline function sample_unit_ball(::Type{SVector{N,T}}) where {N,T}
	while true
		x = SVector{N,T}(ntuple(_ -> T(2) * rand(T) - one(T), Val(N)))
		sum(abs2, x) <= one(T) && return x
	end
end

function phs_basis(e1::SVector{N,T}) where {N,T}
	basis = Vector{SVector{N,T}}(undef, N)
	basis[1] = e1
	count = 1
	for axis_idx in 1:N
		v = SVector{N,T}(ntuple(i -> i == axis_idx ? one(T) : zero(T), Val(N)))
		for i in 1:count
			v -= dot(v, basis[i]) * basis[i]
		end
		v_norm = norm(v)
		if v_norm > sqrt(eps(T))
			count += 1
			basis[count] = v / v_norm
			count == N && break
		end
	end
	return basis
end

@inline _is_sample_state_free(checker::CollisionChecker, x) = is_free_state(checker, x)
@inline _is_sample_state_free(checker::ChanceConstraintChecker, x) = is_free_state(checker.deterministic_checker, x)

function sample_euclidean_informed_state(
	state::BatchInformedSearchState,
	sampler::AbstractSampler,
	problem::PlanningProblem{N,T},
	best_cost::T;
	max_attempts::Int = 100,
) where {N,T}
	if !isfinite(best_cost)
		return sample(sampler, state, problem)
	end

	goal_center = problem.goal.region.c
	goal_radius = problem.goal.region.r
	c_max = best_cost + goal_radius
	c_min = norm(goal_center - problem.start)

	if !(isfinite(c_max) && c_max > zero(T)) || c_max < c_min
		return sample(sampler, state, problem)
	end

	center = (problem.start + goal_center) / T(2)
	a_major = c_max / T(2)
	a_minor = c_min <= sqrt(eps(T)) ? a_major : sqrt(max(c_max^2 - c_min^2, zero(T))) / T(2)
	basis = c_min <= sqrt(eps(T)) ? nothing : phs_basis((goal_center - problem.start) / c_min)

	for _ in 1:max_attempts
		u = sample_unit_ball(SVector{N,T})
		x = if basis === nothing
			center + a_major * u
		else
			offset = a_major * u[1] * basis[1]
			for i in 2:N
				offset += a_minor * u[i] * basis[i]
			end
			center + offset
		end

		x in problem.workspace || continue
		_is_sample_state_free(problem.checker, x) && return x
	end

	return sample(sampler, state, problem)
end

function sample_batch!(
	state::BatchInformedSearchState{N,T},
	sampler::AbstractSampler,
	problem::PlanningProblem{N,T},
	n_samples::Int;
	include_goal_sample::Bool = true,
	use_informed_sampling::Bool = false,
	best_cost::T = T(Inf),
) where {N,T}
	first_idx = length(state.samples) + 1
	remaining = n_samples

	if include_goal_sample && remaining > 0
		push!(state.samples, rand(problem.goal))
		push!(state.sample_active, true)
		remaining -= 1
	end

	for _ in 1:remaining
		x = if use_informed_sampling
			sample_euclidean_informed_state(state, sampler, problem, best_cost)
		else
			sample(sampler, state, problem)
		end
		push!(state.samples, x)
		push!(state.sample_active, true)
	end

	return first_idx:length(state.samples)
end

function make_sample_finder(::BatchInformedSearchState{N,T}, workspace) where {N,T}
	return make_bucket_ntree_finder(SVector{N,T}[], workspace)
end

function index_sample_batch!(sample_finder, state::BatchInformedSearchState, sample_indices)
	for sample_idx in sample_indices
		update_finder!(sample_finder, state.samples[sample_idx], sample_idx, state.samples)
	end
	return sample_finder
end

function consume_sample!(sample_finder, state::BatchInformedSearchState, sample_idx::Int)
	state.sample_active[sample_idx] || return false
	state.sample_active[sample_idx] = false
	return delete_from_finder!(sample_finder, state.samples[sample_idx], sample_idx, state.samples)
end

function record_first_solution!(
	first_solution_info_ref::Base.RefValue,
	state::BatchInformedSearchState{N,T},
	goal_idx::Int,
	start_time,
) where {N,T}
	first_solution_info_ref[] !== nothing && return false
	path, _ = backtrack_path(state.tree, state.states, goal_idx)
	first_solution_info_ref[] = FirstSolutionInfo(
		path,
		state.costs[goal_idx],
		calculate_path_length(path),
		time() - start_time,
		state.node_count,
	)
	return true
end

end
