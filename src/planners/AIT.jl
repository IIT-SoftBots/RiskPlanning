module AITPlanner

using StaticArrays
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

export AITStar, ait_constant_radius_fn, ait_rgg_radius_fn

ait_constant_radius_fn(gamma, n_total, n_current, dim) = gamma
ait_rgg_radius_fn = bit_ait_rgg_radius_fn

# BIG TODO: OMPL-style AIT*/BIT* tuning points intentionally left out of this
# vanilla implementation:
# - Paper reference: https://arxiv.org/abs/2002.06599
# - OMPL reference: https://ompl.kavrakilab.org/classompl_1_1geometric_1_1AITstar.html
# - Add true k-nearest mode. OMPL defaults to k-nearest; this implementation uses
#   the existing radius-disc connection model for parity with the current RRT*/BIT*.
# - Add graph pruning thresholds, sample recycling/drop policies, pruned-measure
#   updates for Euclidean path length, and strict queue ordering knobs.
# - Add just-in-time sampling so batches are materialized only when expansions
#   request nearby states.
# - Replace the conservative spherical-goal PHS with OMPL's union of PHSs over
#   sampled concrete goal states when closer OMPL parity is required.
# - Add objective-specific informed samplers and admissible RD/risk heuristics.
#   Until then, non-Euclidean objectives keep zero lower bounds for safe pruning.

"""
	AITStar <: AbstractPlanner

Vanilla Adaptively Informed Trees (AIT*) planner. It shares the package's tree,
state, sampler, collision, BVP, and solution structures with RRT*/BIT*.

The forward search is BIT*-like, but edge ordering uses a reverse, collision-lazy
cost-to-go estimate computed over the current implicit radius graph. Safe pruning
still uses the static admissible lower bound, so RD/risk objectives fall back to
zero-pruning bounds until a valid objective-specific heuristic is available.
"""
struct AITStar{T,S<:AbstractSampler,F<:Function} <: AbstractPlanner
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
	reverse_search_expansions::Int
	convergence_log_frequency::Int
end

function AITStar(;
	n_samples = 1000,
	batch_size = 100,
	search_radius_factor = 1.1,
	cost_steer_threshold = 1.0,
	sampler = UniformSampler(goal_bias = 0.0),
	propagate_cost = true,
	max_time = 30.0,
	radius_computer = ait_rgg_radius_fn,
	max_neighbors = -1,
	include_goal_sample = true,
	use_heuristic = true,
	informed_sampling = true,
	use_graph_pruning = true,
	reverse_search_expansions = 32,
	convergence_log_frequency = -1,
)
	n_samples >= 0 || throw(ArgumentError("n_samples must be nonnegative"))
	batch_size > 0 || throw(ArgumentError("batch_size must be positive"))
	max_time >= 0 || throw(ArgumentError("max_time must be nonnegative"))
	(max_neighbors == -1 || max_neighbors > 0) ||
		throw(ArgumentError("max_neighbors must be -1 or positive"))
	return AITStar(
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
		reverse_search_expansions,
		convergence_log_frequency,
	)
end

const AITVertexKey = Tuple{Bool,Int} # (is_tree_vertex, index)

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

@inline vertex_state(state, key::AITVertexKey) = key[1] ? state.states[key[2]] : state.samples[key[2]]

@inline function vertex_active(state, key::AITVertexKey)
	return key[1] ?
		(1 <= key[2] <= state.node_count && state.node_active[key[2]]) :
		(1 <= key[2] <= length(state.sample_active) && state.sample_active[key[2]])
end

function rebuild_ait_vertex_queue!(vertex_queue, state, problem, reverse_state, best_cost, use_h)
	empty!(vertex_queue)
	for node_idx in 1:state.node_count
		state.node_active[node_idx] || continue
		x = state.states[node_idx]
		static_priority = state.costs[node_idx] + cost_to_go_lower_bound(problem, x, use_h)
		static_priority < best_cost || continue
		adaptive_priority = state.costs[node_idx] +
			reverse_estimate(reverse_state, state, problem, (true, node_idx), use_h)
		enqueue!(vertex_queue, node_idx => adaptive_priority)
	end
	return nothing
end

include("informed_search_utils/ait_reverse_search.jl")

function PlanningCore.plan!(
	planner::AITStar,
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
	sample_neighbor_buffer = Int[]
	tree_neighbor_buffer = Int[]
	sizehint!(qbuf, 256)
	sizehint!(sample_neighbor_buffer, 256)
	sizehint!(tree_neighbor_buffer, 256)
	reverse_state = AITReverseState(T, max_nodes)
	reverse_buffers = AITReverseBuffers()
	edge_cache = Dict{BatchEdge,CachedEdge{T}}()

	final_status = :failed
	samples_generated = 0
	use_h = planner.use_heuristic
	sample_finder = make_sample_finder(state, problem.workspace)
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
		@maybe_timeit to "Index Sample Batch" index_sample_batch!(sample_finder, state, new_sample_indices)

		_, best_cost = find_best_goal_node_cost(state, problem.goal)
		if planner.use_graph_pruning
			@maybe_timeit to "Graph Pruning" prune_informed_graph!(state, sample_finder, problem, T(best_cost), use_h)
			@maybe_timeit to "Prune Edge Cache" prune_edge_cache!(edge_cache, state)
			_, best_cost = find_best_goal_node_cost(state, problem.goal)
		end

		connection_radius = compute_radius(
			planner.radius_computer,
			planner.search_radius_factor,
			planner.n_samples,
			max(active_node_count(state) + active_sample_count(state), 2),
			N,
			problem.workspace,
		)
		connection_radius = min(T(connection_radius), problem.bvp.constraints.b)

		@maybe_timeit to "Reverse Search" refresh_reverse_search!(
			reverse_state,
			state,
			sample_finder,
			edge_cache,
			problem,
			connection_radius,
			use_h,
			reverse_buffers,
			planner.reverse_search_expansions,
		)

		empty!(edge_queue)
		rebuild_ait_vertex_queue!(vertex_queue, state, problem, reverse_state, best_cost, use_h)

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
					reverse_state,
					edge_cache,
					sample_neighbor_buffer,
					tree_neighbor_buffer,
				)
			else
				edge = dequeue!(edge_queue)
				accepted_idx = @maybe_timeit to "Process Edge" process_edge!(
					state,
					sample_finder,
					edge_cache,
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
					reverse_state,
					connection_radius,
					reverse_buffers,
				)

				if accepted_idx != -1 && accepted_idx != -2
					_, best_cost = find_best_goal_node_cost(state, problem.goal)
					affected_nodes = isempty(qbuf) ? (accepted_idx:accepted_idx) : qbuf
					for affected_idx in affected_nodes
						state.node_active[affected_idx] || continue
						x = state.states[affected_idx]
						static_priority = state.costs[affected_idx] + cost_to_go_lower_bound(problem, x, use_h)
						if static_priority < best_cost
							adaptive_priority = state.costs[affected_idx] +
								reverse_estimate(reverse_state, state, problem, (true, affected_idx), use_h)
							enqueue_best!(vertex_queue, affected_idx, adaptive_priority)
						end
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
	reverse_state::AITReverseState{T},
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	sample_neighbor_buffer::Vector{Int},
	tree_neighbor_buffer::Vector{Int},
) where {T}
	state.node_active[node_idx] || return nothing
	x_parent = state.states[node_idx]
	queued = 0

	find_neighbors_in_range!(sample_neighbor_buffer, sample_finder, x_parent, connection_radius, state.samples)
	for sample_idx in sample_neighbor_buffer
		state.sample_active[sample_idx] || continue
		edge = BatchEdge(node_idx, sample_idx, false)
		edge_is_invalid(edge_cache, edge) && continue
		x_target = state.samples[sample_idx]
		edge_lb = edge_cost_lower_bound(problem, x_parent, x_target, use_h)
		static_priority = state.costs[node_idx] + edge_lb + cost_to_go_lower_bound(problem, x_target, use_h)
		static_priority < best_cost || continue
		adaptive_priority = state.costs[node_idx] + edge_lb +
			reverse_estimate(reverse_state, state, problem, (false, sample_idx), use_h)
		enqueue_best!(edge_queue, edge, adaptive_priority)
		queued += 1
		max_neighbors > 0 && queued >= max_neighbors && return nothing
	end

	find_neighbors_in_range!(tree_neighbor_buffer, state.finder, x_parent, connection_radius, view(state.states, 1:state.node_count))
	for target_idx in tree_neighbor_buffer
		state.node_active[target_idx] || continue
		target_idx == 1 && continue
		target_idx == node_idx && continue
		would_create_cycle(state.tree, target_idx, node_idx) && continue
		edge = BatchEdge(node_idx, target_idx, true)
		edge_is_invalid(edge_cache, edge) && continue
		x_target = state.states[target_idx]
		edge_lb = edge_cost_lower_bound(problem, x_parent, x_target, use_h)
		state.costs[node_idx] + edge_lb < state.costs[target_idx] || continue
		static_priority = state.costs[node_idx] + edge_lb + cost_to_go_lower_bound(problem, x_target, use_h)
		static_priority < best_cost || continue
		adaptive_priority = state.costs[node_idx] + edge_lb +
			reverse_estimate(reverse_state, state, problem, (true, target_idx), use_h)
		enqueue_best!(edge_queue, edge, adaptive_priority)
		queued += 1
		max_neighbors > 0 && queued >= max_neighbors && return nothing
	end

	return nothing
end

function process_edge!(
	state,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	planner::AITStar,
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
	reverse_state::AITReverseState{T},
	connection_radius::T,
	reverse_buffers::AITReverseBuffers,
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

	edge_lb = edge_cost_lower_bound(problem, x_parent, x_target, use_h)
	h_target_static = cost_to_go_lower_bound(problem, x_target, use_h)
	state.costs[parent_idx] + edge_lb < target_current_cost || return -1
	state.costs[parent_idx] + edge_lb + h_target_static < best_cost || return -1

	cached_cost = cached_edge_cost(edge_cache, edge)
	edge_cost = if cached_cost === nothing
		computed_cost = if use_h && optimistic_edge_cost_is_exact(problem.bvp.cost)
			edge_lb
		else
			@maybe_timeit to "Steer: Cost Eval" problem.bvp(x_parent, x_target)
		end
		if !(problem.bvp.cost isa EuclideanLength || computed_cost <= planner.cost_steer_threshold)
			invalidate_reverse_edge!(
				reverse_state,
				state,
				sample_finder,
				edge_cache,
				edge,
				problem,
				connection_radius,
				use_h,
				reverse_buffers,
				planner.reverse_search_expansions,
				EDGE_COST_REJECTED,
			)
			return -2
		end
		computed_cost
	else
		cached_cost
	end
	new_cost = state.costs[parent_idx] + edge_cost
	new_cost < target_current_cost || return -1
	new_cost + h_target_static < best_cost || return -1

	if cached_cost === nothing
		free = @maybe_timeit to "Collision Check" is_free_motion(problem.checker, x_parent, x_target)
		if !free
			invalidate_reverse_edge!(
				reverse_state,
				state,
				sample_finder,
				edge_cache,
				edge,
				problem,
				connection_radius,
				use_h,
				reverse_buffers,
				planner.reverse_search_expansions,
				EDGE_COLLISION_INVALID,
			)
			return -2
		end
		cache_valid_edge!(edge_cache, edge, edge_cost)
	end

	accepted_idx = if edge.target_is_tree
		rewire_batch_node!(state, edge.target, parent_idx, new_cost, planner.propagate_cost, qbuf)
		edge.target
	else
		sample_idx = edge.target
		empty!(qbuf)
		consume_sample!(sample_finder, state, edge.target)
		new_idx = add_batch_node!(state, x_target, parent_idx, new_cost)
		cache_valid_edge!(edge_cache, BatchEdge(parent_idx, new_idx, true), edge_cost)
		delete!(edge_cache, edge)
		transfer_sample_reverse_state!(reverse_state, state, sample_idx, new_idx, reverse_buffers)
		update_reverse_vertex!(
			reverse_state,
			(true, new_idx),
			state,
			sample_finder,
			edge_cache,
			problem,
			connection_radius,
			use_h,
			reverse_buffers,
		)
		repair_reverse_search!(
			reverse_state,
			state,
			sample_finder,
			edge_cache,
			problem,
			connection_radius,
			use_h,
			reverse_buffers,
			planner.reverse_search_expansions,
		)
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
