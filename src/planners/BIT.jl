module BITPlanner

using StaticArrays
using LinearAlgebra
using DataStructures
using TimerOutputs
using TimerOutputs: TimerOutput
using ..CollisionChecking
using ..PlanningCore
using ..NeighborFinders
using ..RiskCostsDefinitions: EuclideanLength
using ..SamplingUtils
using ..SolutionUtils
using ..TimingMacros
using ..InformedSearchUtils

export BITStar, bit_constant_radius_fn, bit_rgg_radius_fn

bit_constant_radius_fn(gamma, n_total, n_current, dim) = gamma
bit_rgg_radius_fn = bit_ait_rgg_radius_fn

# BIG TODO: OMPL-style BIT*/AIT* tuning points intentionally left out of this
# vanilla implementation:
# Paper reference: https://arxiv.org/abs/1405.5848
# OMPL reference: https://ompl.kavrakilab.org/classompl_1_1geometric_1_1BITstar.html
# - Add true k-nearest BIT* mode. OMPL defaults to k-nearest; this code still
#   uses the existing radius-disc connection model.
# - Add sample recycling/drop policies beyond conservative graph pruning.
# - Add just-in-time sampling, where a batch is declared but samples are only
#   materialized when a vertex expansion asks for nearby samples.
# - Add graph pruning thresholds, dropping/recycling unconnected samples on prune,
#   and pruned-measure updates for radius constants under Euclidean path length.
# - Expand the directed edge cache into a full OMPL-style whitelist/blacklist with
#   stricter queue-order invalidation rules.
# - Replace the conservative spherical-goal PHS with OMPL's union of PHSs over
#   sampled concrete goal states when we need closer OMPL parity.
# - Add objective-specific informed samplers and admissible heuristics for RD/risk
#   objectives; keep zero bounds until those are mathematically valid.
# - AIT* still needs reverse LPA*-style search, adaptive cost-to-go values,
#   reverse-branch invalidation after collision failures, and bidirectional queues.

"""
	BITStar <: AbstractPlanner

Batch Informed Trees (BIT*) planner using the package's existing planning problem,
tree, neighbor finder, collision checker, BVP cost, and solution structures.

For Euclidean-length problems, BIT* uses Euclidean edge and goal lower bounds for
queue ordering and pruning. For risk-cost problems, these bounds safely fall back
to zero, avoiding invalid pruning when Euclidean distance is not an admissible
lower bound for the active cost.
"""
struct BITStar{T,S<:AbstractSampler,F<:Function} <: AbstractPlanner
	sampler::S
	propagate_cost::Bool
	search_radius_factor::T
	cost_steer_threshold::T
	n_samples::Int
	batch_size::Int
	max_time::T
	radius_computer::F
	max_neighbors::Int
	include_goal_sample::Bool
	use_heuristic::Bool
	informed_sampling::Bool
	use_graph_pruning::Bool
	convergence_log_frequency::Int
end

function BITStar(;
	n_samples = 1000,
	batch_size = 100,
	search_radius_factor = 1.1,
	cost_steer_threshold = 1.0,
	sampler = UniformSampler(goal_bias = 0.0),
	propagate_cost = true,
	max_time = 30.0,
	radius_computer = bit_rgg_radius_fn,
	max_neighbors = -1,
	include_goal_sample = true,
	use_heuristic = true,
	informed_sampling = true,
	use_graph_pruning = true,
	convergence_log_frequency = -1,
)
	n_samples >= 0 || throw(ArgumentError("n_samples must be nonnegative"))
	batch_size > 0 || throw(ArgumentError("batch_size must be positive"))
	max_time >= 0 || throw(ArgumentError("max_time must be nonnegative"))
	(max_neighbors == -1 || max_neighbors > 0) ||
		throw(ArgumentError("max_neighbors must be -1 or positive"))
	return BITStar(
		sampler,
		propagate_cost,
		search_radius_factor,
		cost_steer_threshold,
		n_samples,
		batch_size,
		max_time,
		radius_computer,
		max_neighbors,
		include_goal_sample,
		use_heuristic,
		informed_sampling,
		use_graph_pruning,
		convergence_log_frequency,
	)
end

@inline function best_queue_priority(pq::PriorityQueue{K,T}) where {K,T}
	isempty(pq) && return T(Inf)
	return peek(pq)[2]
end

@inline function enqueue_best!(pq::PriorityQueue{K,T}, key::K, priority::T) where {K,T}
	if haskey(pq, key)
		priority < pq[key] && (pq[key] = priority)
	else
		enqueue!(pq, key => priority)
	end
	return nothing
end

function PlanningCore.plan!(
	planner::BITStar,
	problem::PlanningProblem{N,T,GS,WS,CC,BVP},
	finder_factory = make_ntree_finder;
	instrument::Union{Bool,TimerOutput} = false,
) where {N,T,GS,WS,CC,BVP}
	to = if instrument isa TimerOutput
		instrument
	elseif instrument === true
		TimerOutput()
	else
		nothing
	end

	start_time = time()
	max_nodes = planner.n_samples + 1
	state, finder_name = make_batch_state(problem, max_nodes, finder_factory)
	on_planner_init!(planner.sampler, state, problem)

	first_solution_info_ref = Ref{Union{Nothing,FirstSolutionInfo{N,T,Vector{SVector{N,T}}}}}(nothing)
	convergence_history = Tuple{Int,Float64,T}[]
	qbuf = Int[]
	sizehint!(qbuf, 256)
	sample_neighbor_buffer = Int[]
	tree_neighbor_buffer = Int[]
	candidate_buffer = BatchCandidate{T}[]
	sizehint!(sample_neighbor_buffer, 256)
	sizehint!(tree_neighbor_buffer, 256)
	sizehint!(candidate_buffer, 256)

	final_status = :failed
	samples_generated = 0
	use_h = planner.use_heuristic
	sample_finder = make_sample_finder(state, problem.workspace)
	edge_cache = Dict{BatchEdge,CachedEdge{T}}()
	edge_estimate_cache = Dict{BatchEdge,T}()
	vertex_queue = PriorityQueue{Int,T}()
	edge_queue = PriorityQueue{BatchEdge,T}()

	@maybe_timeit to "Main Loop" while samples_generated < planner.n_samples
		if (time() - start_time) > planner.max_time
			final_status = :timed_out_graceful
			break
		end

		batch_count = min(planner.batch_size, planner.n_samples - samples_generated)
		_, best_cost = find_best_goal_node_cost(state, problem.goal)
		new_sample_indices = @maybe_timeit to "Sample Batch" sample_batch!(
			state,
			planner.sampler,
			problem,
			batch_count;
			include_goal_sample = planner.include_goal_sample,
			use_informed_sampling = supports_informed_sampling(problem, use_h && planner.informed_sampling),
			best_cost = T(best_cost),
		)
		samples_generated += batch_count
		@maybe_timeit to "Index Sample Batch" index_sample_batch!(
			sample_finder,
			state,
			new_sample_indices,
		)

		_, best_cost = find_best_goal_node_cost(state, problem.goal)
		if planner.use_graph_pruning
			@maybe_timeit to "Graph Pruning" prune_informed_graph!(state, sample_finder, problem, T(best_cost), use_h)
			@maybe_timeit to "Prune Edge Cache" prune_edge_cache!(edge_cache, state)
			_, best_cost = find_best_goal_node_cost(state, problem.goal)
		end
		prune_edge_estimate_cache!(edge_estimate_cache, state)

		connection_radius = compute_radius(
			planner.radius_computer,
			planner.search_radius_factor,
			planner.n_samples,
			max(active_node_count(state) + active_sample_count(state), 2),
			N,
			problem.workspace,
		)
		connection_radius = min(T(connection_radius), problem.bvp.constraints.b)

		empty!(vertex_queue)
		empty!(edge_queue)

		for node_idx in 1:state.node_count
			state.node_active[node_idx] || continue
			priority = state.costs[node_idx] + cost_to_go_lower_bound(problem, state.states[node_idx], use_h)
			priority < best_cost && enqueue!(vertex_queue, node_idx => priority)
		end

		iteration_counter = 0
		while !isempty(vertex_queue) || !isempty(edge_queue)
			iteration_counter += 1
			if (iteration_counter & 63) == 0 && (time() - start_time) > planner.max_time
				final_status = :timed_out_graceful
				break
			end

			if isempty(edge_queue) || best_queue_priority(vertex_queue) <= best_queue_priority(edge_queue)
				node_idx = dequeue!(vertex_queue)
				@maybe_timeit to "Expand Vertex" expand_vertex!(
					edge_queue,
					state,
					node_idx,
					problem,
					connection_radius,
					best_cost,
					planner.max_neighbors,
					use_h,
					sample_finder,
					edge_cache,
					edge_estimate_cache,
					sample_neighbor_buffer,
					tree_neighbor_buffer,
					candidate_buffer,
				)
			else
				edge = dequeue!(edge_queue)
				accepted_idx = @maybe_timeit to "Process Edge" process_edge!(
					state,
					sample_finder,
					edge_cache,
					edge_estimate_cache,
					planner,
					edge,
					problem,
					best_cost,
					first_solution_info_ref,
					convergence_history,
					start_time,
					samples_generated,
					qbuf,
					to,
					use_h,
				)

				if accepted_idx != -1
					_, best_cost = find_best_goal_node_cost(state, problem.goal)
					affected_nodes = isempty(qbuf) ? (accepted_idx:accepted_idx) : qbuf
					for affected_idx in affected_nodes
						state.node_active[affected_idx] || continue
						node_priority = state.costs[affected_idx] +
							cost_to_go_lower_bound(problem, state.states[affected_idx], use_h)
						node_priority < best_cost && enqueue_best!(vertex_queue, affected_idx, node_priority)
					end
					if planner.convergence_log_frequency > 0 && isfinite(best_cost) &&
						(isempty(convergence_history) || best_cost < convergence_history[end][3])
						push!(convergence_history, (samples_generated, time() - start_time, best_cost))
					end
				end
			end
		end

		final_status != :failed && break
	end

	planning_time = time() - start_time
	if planner.convergence_log_frequency > 0
		_, final_best_cost = find_best_goal_node_cost(state, problem.goal)
		isfinite(final_best_cost) && push!(convergence_history, (samples_generated, planning_time, final_best_cost))
	end

	if instrument === true
		disable_timer!(to)
	end

	return extract_solution(
		state,
		problem,
		planning_time,
		to,
		first_solution_info_ref[],
		finder_name,
		final_status,
		convergence_history,
	)
end

function expand_vertex!(
	edge_queue::PriorityQueue{BatchEdge,T},
	state,
	node_idx::Int,
	problem,
	connection_radius::T,
	best_cost::T,
	max_neighbors::Int,
	use_h::Bool,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	edge_estimate_cache::Dict{BatchEdge,T},
	sample_neighbor_buffer::Vector{Int},
	tree_neighbor_buffer::Vector{Int},
	candidate_buffer::Vector{BatchCandidate{T}},
) where {T}
	state.node_active[node_idx] || return nothing
	x_parent = state.states[node_idx]
	limited = max_neighbors > 0
	limited && empty!(candidate_buffer)

	if sample_finder !== nothing
		find_neighbors_in_range!(
			sample_neighbor_buffer,
			sample_finder,
			x_parent,
			connection_radius,
			state.samples,
		)
		for sample_idx in sample_neighbor_buffer
			state.sample_active[sample_idx] || continue
			edge = BatchEdge(node_idx, sample_idx, false)
			edge_is_invalid(edge_cache, edge) && continue
			x_target = state.samples[sample_idx]
			edge_lb = cached_edge_cost_lower_bound!(edge_estimate_cache, edge, problem, x_parent, x_target, use_h)
			priority = state.costs[node_idx] +
				edge_lb +
				cost_to_go_lower_bound(problem, x_target, use_h)
			priority < best_cost || continue
			if limited
				push!(candidate_buffer, BatchCandidate(sum(abs2, x_target - x_parent), priority, edge))
			else
				enqueue_best!(edge_queue, edge, priority)
			end
		end
	end

	find_neighbors_in_range!(
		tree_neighbor_buffer,
		state.finder,
		x_parent,
		connection_radius,
		view(state.states, 1:state.node_count),
	)
	for target_idx in tree_neighbor_buffer
		state.node_active[target_idx] || continue
		target_idx == 1 && continue
		target_idx == node_idx && continue
		would_create_cycle(state.tree, target_idx, node_idx) && continue
		edge = BatchEdge(node_idx, target_idx, true)
		edge_is_invalid(edge_cache, edge) && continue
		x_target = state.states[target_idx]
		edge_lb = cached_edge_cost_lower_bound!(edge_estimate_cache, edge, problem, x_parent, x_target, use_h)
		state.costs[node_idx] + edge_lb < state.costs[target_idx] || continue
		priority = state.costs[node_idx] + edge_lb + cost_to_go_lower_bound(problem, x_target, use_h)
		priority < best_cost || continue
		if limited
			push!(candidate_buffer, BatchCandidate(sum(abs2, x_target - x_parent), priority, edge))
		else
			enqueue_best!(edge_queue, edge, priority)
		end
	end
	if limited
		sort!(candidate_buffer; by = candidate -> (
			candidate.distance_squared,
			!candidate.edge.target_is_tree,
			candidate.edge.target,
		))
		for idx in 1:min(max_neighbors, length(candidate_buffer))
			candidate = candidate_buffer[idx]
			enqueue_best!(edge_queue, candidate.edge, candidate.priority)
		end
	end

	return nothing
end

function process_edge!(
	state,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	edge_estimate_cache::Dict{BatchEdge,T},
	planner::BITStar,
	edge::BatchEdge,
	problem,
	best_cost::T,
	first_solution_info_ref,
	convergence_history,
	start_time,
	samples_generated::Int,
	qbuf::Vector{Int},
	to::Union{Nothing,TimerOutput},
	use_h::Bool,
) where {T}
	parent_idx = edge.parent
	state.node_active[parent_idx] || return -1
	edge_is_invalid(edge_cache, edge) && return -1
	x_parent = state.states[parent_idx]
	x_target = edge.target_is_tree ? state.states[edge.target] : state.samples[edge.target]
	target_current_cost = edge.target_is_tree ? state.costs[edge.target] : T(Inf)

	if edge.target_is_tree
		state.node_active[edge.target] || return -1
		edge.target == parent_idx && return -1
		would_create_cycle(state.tree, edge.target, parent_idx) && return -1
	else
		state.sample_active[edge.target] || return -1
	end

	edge_lb = cached_edge_cost_lower_bound!(edge_estimate_cache, edge, problem, x_parent, x_target, use_h)
	h_target = cost_to_go_lower_bound(problem, x_target, use_h)
	state.costs[parent_idx] + edge_lb < target_current_cost || return -1
	state.costs[parent_idx] + edge_lb + h_target < best_cost || return -1

	cached_cost = cached_edge_cost(edge_cache, edge)
	edge_cost = if cached_cost === nothing
		computed_cost = if use_h && optimistic_edge_cost_is_exact(problem.bvp.cost)
			edge_lb
		else
			@maybe_timeit to "Steer: Cost Eval" problem.bvp(x_parent, x_target)
		end
		if !(problem.bvp.cost isa EuclideanLength || computed_cost <= planner.cost_steer_threshold)
			cache_cost_rejected_edge!(edge_cache, edge)
			return -1
		end
		computed_cost
	else
		cached_cost
	end
	new_cost = state.costs[parent_idx] + edge_cost
	new_cost < target_current_cost || return -1
	new_cost + h_target < best_cost || return -1

	if cached_cost === nothing
		free = @maybe_timeit to "Collision Check" is_free_motion(problem.checker, x_parent, x_target)
		if !free
			cache_collision_invalid_edge!(edge_cache, edge)
			return -1
		end
		cache_valid_edge!(edge_cache, edge, edge_cost)
	end

	accepted_idx = if edge.target_is_tree
		rewire_batch_node!(state, edge.target, parent_idx, new_cost, planner.propagate_cost, qbuf)
		edge.target
	else
		empty!(qbuf)
		consume_sample!(sample_finder, state, edge.target)
		new_idx = add_batch_node!(state, x_target, parent_idx, new_cost)
		cache_valid_edge!(edge_cache, BatchEdge(parent_idx, new_idx, true), edge_cost)
		delete!(edge_cache, edge)
		if haskey(edge_estimate_cache, edge)
			edge_estimate_cache[BatchEdge(parent_idx, new_idx, true)] = pop!(edge_estimate_cache, edge)
		end
		on_node_added!(planner.sampler, new_idx, parent_idx, state, problem)
		new_idx
	end

	if state.states[accepted_idx] in problem.goal
		new_first = record_first_solution!(first_solution_info_ref, state, accepted_idx, start_time)
		if new_first && planner.convergence_log_frequency > 0
			fsi = first_solution_info_ref[]
			push!(convergence_history, (samples_generated, fsi.time_found, fsi.cost))
		end
	end

	return accepted_idx
end

end
