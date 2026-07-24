module InformedSearchUtils

using StaticArrays
using LinearAlgebra
using ..CollisionChecking
using ..PlanningCore
using ..NeighborFinders
using ..RiskCostsDefinitions
using ..SamplingUtils
using ..SolutionUtils

export BatchInformedSearchState, BatchEdge
export make_batch_state, add_batch_node!, rewire_batch_node!, would_create_cycle
export sample_batch!, make_sample_finder, index_sample_batch!, consume_sample!
export edge_lower_bound, cost_to_go_lower_bound, use_euclidean_heuristic
export record_first_solution!

mutable struct BatchInformedSearchState{N,T,F<:NeighborFinder{N,T}}
	tree::PlanningTree
	states::Vector{SVector{N,T}}
	costs::Vector{T}
	finder::F
	node_count::Int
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
	tree = PlanningTree(max_nodes)
	finder = finder_factory(view(states, 1:1), problem.workspace)
	state = BatchInformedSearchState(
		tree,
		states,
		costs,
		finder,
		1,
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
	state.finder = update_finder!(state.finder, new_state, new_idx, state.states)
	return new_idx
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
