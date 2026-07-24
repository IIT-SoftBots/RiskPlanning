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
# - Replace the full per-batch reverse Dijkstra pass with LPA*-style incremental
#   reverse repair, including reverse-branch invalidation after collision failures.
# - Use the persistent edge cache to repair only the affected reverse-search branch.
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
	reverse_search_expansions = -1,
	convergence_log_frequency = -1,
)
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
	return key[1] ? (1 <= key[2] <= state.node_count && state.node_active[key[2]]) : state.sample_active[key[2]]
end

@inline function reverse_value(
	state,
	problem,
	node_h::Vector{T},
	sample_h::Vector{T},
	x,
	is_tree::Bool,
	idx::Int,
	use_h::Bool,
) where {T}
	h = is_tree ? node_h[idx] : sample_h[idx]
	return isfinite(h) ? h : cost_to_go_lower_bound(problem.goal, x, use_h)
end

function set_reverse_value!(
	node_h::Vector{T},
	sample_h::Vector{T},
	pq::PriorityQueue{AITVertexKey,T},
	key::AITVertexKey,
	new_cost::T,
) where {T}
	if key[1]
		new_cost < node_h[key[2]] || return nothing
		node_h[key[2]] = new_cost
	else
		new_cost < sample_h[key[2]] || return nothing
		sample_h[key[2]] = new_cost
	end
	enqueue_best!(pq, key, new_cost)
	return nothing
end

function compute_reverse_heuristics!(
	node_h::Vector{T},
	sample_h::Vector{T},
	state,
	sample_finder,
	edge_cache::Dict{BatchEdge,CachedEdge{T}},
	problem,
	connection_radius::T,
	use_h::Bool,
	tree_neighbor_buffer::Vector{Int},
	sample_neighbor_buffer::Vector{Int},
	max_expansions::Int,
) where {T}
	fill!(view(node_h, 1:state.node_count), T(Inf))
	resize!(sample_h, length(state.samples))
	fill!(sample_h, T(Inf))

	pq = PriorityQueue{AITVertexKey,T}()
	for node_idx in 1:state.node_count
		if state.node_active[node_idx] && state.states[node_idx] in problem.goal
			set_reverse_value!(node_h, sample_h, pq, (true, node_idx), zero(T))
		end
	end
	for sample_idx in eachindex(state.samples)
		if state.sample_active[sample_idx] && state.samples[sample_idx] in problem.goal
			set_reverse_value!(node_h, sample_h, pq, (false, sample_idx), zero(T))
		end
	end

	expansions = 0
	while !isempty(pq)
		max_expansions > 0 && expansions >= max_expansions && break
		key = dequeue!(pq)
		vertex_active(state, key) || continue
		expansions += 1

		x = vertex_state(state, key)
		current_h = key[1] ? node_h[key[2]] : sample_h[key[2]]

		find_neighbors_in_range!(
			tree_neighbor_buffer,
			state.finder,
			x,
			connection_radius,
			view(state.states, 1:state.node_count),
		)
		for node_idx in tree_neighbor_buffer
			state.node_active[node_idx] || continue
			key[1] && node_idx == key[2] && continue
			reverse_edge = BatchEdge(node_idx, key[2], key[1])
			edge_is_invalid(edge_cache, reverse_edge) && continue
			x_neighbor = state.states[node_idx]
			new_h = current_h + edge_lower_bound(x_neighbor, x, use_h)
			set_reverse_value!(node_h, sample_h, pq, (true, node_idx), new_h)
		end

		find_neighbors_in_range!(
			sample_neighbor_buffer,
			sample_finder,
			x,
			connection_radius,
			state.samples,
		)
		for sample_idx in sample_neighbor_buffer
			state.sample_active[sample_idx] || continue
			!key[1] && sample_idx == key[2] && continue
			if key[1]
				reverse_edge = BatchEdge(key[2], sample_idx, false)
				edge_is_invalid(edge_cache, reverse_edge) && continue
			end
			x_neighbor = state.samples[sample_idx]
			new_h = current_h + edge_lower_bound(x_neighbor, x, use_h)
			set_reverse_value!(node_h, sample_h, pq, (false, sample_idx), new_h)
		end
	end

	return nothing
end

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
	node_h = fill(T(Inf), max_nodes)
	sample_h = T[]
	edge_cache = Dict{BatchEdge,CachedEdge{T}}()

	final_status = :failed
	samples_generated = 0
	use_h = use_euclidean_heuristic(problem, planner.use_heuristic)
	sample_finder = make_sample_finder(state, problem.workspace)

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
			use_informed_sampling = use_h && planner.informed_sampling,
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
			max(state.node_count + active_sample_count(state), 2),
			N,
			problem.workspace,
		)
		connection_radius = min(T(connection_radius), problem.bvp.constraints.b)

		@maybe_timeit to "Reverse Search" compute_reverse_heuristics!(
			node_h,
			sample_h,
			state,
			sample_finder,
			edge_cache,
			problem,
			connection_radius,
			use_h,
			tree_neighbor_buffer,
			sample_neighbor_buffer,
			planner.reverse_search_expansions,
		)

		vertex_queue = PriorityQueue{Int,T}()
		edge_queue = PriorityQueue{BatchEdge,T}()
		for node_idx in 1:state.node_count
			state.node_active[node_idx] || continue
			x = state.states[node_idx]
			static_priority = state.costs[node_idx] + cost_to_go_lower_bound(problem.goal, x, use_h)
			static_priority < best_cost || continue
			adaptive_priority = state.costs[node_idx] + reverse_value(state, problem, node_h, sample_h, x, true, node_idx, use_h)
			enqueue!(vertex_queue, node_idx => adaptive_priority)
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
					node_h,
					sample_h,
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
					qbuf,
					to,
					use_h,
					node_h,
					sample_h,
				)

				if accepted_idx != -1
					_, best_cost = find_best_goal_node_cost(state, problem.goal)
					x = state.states[accepted_idx]
					static_priority = state.costs[accepted_idx] + cost_to_go_lower_bound(problem.goal, x, use_h)
					if static_priority < best_cost
						adaptive_priority = state.costs[accepted_idx] +
							reverse_value(state, problem, node_h, sample_h, x, true, accepted_idx, use_h)
						enqueue_best!(vertex_queue, accepted_idx, adaptive_priority)
					end
					if planner.convergence_log_frequency > 0 && isfinite(best_cost)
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
	node_h::Vector{T},
	sample_h::Vector{T},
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
		edge_lb = edge_lower_bound(x_parent, x_target, use_h)
		static_priority = state.costs[node_idx] + edge_lb + cost_to_go_lower_bound(problem.goal, x_target, use_h)
		static_priority < best_cost || continue
		adaptive_priority = state.costs[node_idx] + edge_lb +
			reverse_value(state, problem, node_h, sample_h, x_target, false, sample_idx, use_h)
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
		edge_lb = edge_lower_bound(x_parent, x_target, use_h)
		state.costs[node_idx] + edge_lb < state.costs[target_idx] || continue
		static_priority = state.costs[node_idx] + edge_lb + cost_to_go_lower_bound(problem.goal, x_target, use_h)
		static_priority < best_cost || continue
		adaptive_priority = state.costs[node_idx] + edge_lb +
			reverse_value(state, problem, node_h, sample_h, x_target, true, target_idx, use_h)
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
	qbuf::Vector{Int},
	to::Union{Nothing,TimerOutput},
	use_h::Bool,
	node_h::Vector{T},
	sample_h::Vector{T},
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

	edge_lb = edge_lower_bound(x_parent, x_target, use_h)
	h_target_static = cost_to_go_lower_bound(problem.goal, x_target, use_h)
	state.costs[parent_idx] + edge_lb < target_current_cost || return -1
	state.costs[parent_idx] + edge_lb + h_target_static < best_cost || return -1

	cached_cost = cached_edge_cost(edge_cache, edge)
	edge_cost = if cached_cost === nothing
		computed_cost = @maybe_timeit to "Steer: Cost Eval" problem.bvp(x_parent, x_target)
		if !(problem.bvp.cost isa EuclideanLength || computed_cost <= planner.cost_steer_threshold)
			cache_invalid_edge!(edge_cache, edge)
			return -1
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
			cache_invalid_edge!(edge_cache, edge)
			return -1
		end
		cache_valid_edge!(edge_cache, edge, edge_cost)
	end

	accepted_idx = if edge.target_is_tree
		rewire_batch_node!(state, edge.target, parent_idx, new_cost, planner.propagate_cost, qbuf)
		edge.target
	else
		sample_reverse_h = sample_h[edge.target]
		consume_sample!(sample_finder, state, edge.target)
		new_idx = add_batch_node!(state, x_target, parent_idx, new_cost)
		node_h[new_idx] = sample_reverse_h
		on_node_added!(planner.sampler, new_idx, parent_idx, state, problem)
		new_idx
	end

	if state.states[accepted_idx] in problem.goal
		new_first = record_first_solution!(first_solution_info_ref, state, accepted_idx, start_time)
		if new_first && planner.convergence_log_frequency > 0
			fsi = first_solution_info_ref[]
			push!(convergence_history, (state.node_count - 1, fsi.time_found, fsi.cost))
		end
	end

	return accepted_idx
end

end
