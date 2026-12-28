# The search that BIT* and AIT* have in common: batches of samples, a queue of vertices to expand and a queue of edges to try.

"""
	SearchGuide

What BIT* and AIT* do differently: how they estimate the cost to the goal, and what they learn from each edge. A guide
implements

- `prepare!(guide, search)`: a batch has been added and the queues are about to be filled.
- `estimate_edge(guide, search, edge, x_from, x_to)`: lower bound on the cost of an edge.
- `estimate_to_go(guide, search, is_node, idx, x)`: estimated cost to the goal, which orders the queues.
- `reject_edge!(guide, search, edge, status)`: an edge collides or costs too much.
- `sample_joined!(guide, search, edge, node_edge)`: the sample that `edge` leads to is now the node of `node_edge`.
- `offer_edge!(guide, search, edge, distance_squared, priority)`: an edge may enter the queue. Returns `false` if no more
  edges of this vertex are wanted. `start_offers!` and `finish_offers!` enclose the offers of one vertex.
"""
abstract type SearchGuide end
function estimate_edge end
function estimate_to_go end
function reject_edge! end
function offer_edge! end
prepare!(::SearchGuide, search) = nothing
sample_joined!(::SearchGuide, search, edge, node_edge) = nothing
start_offers!(::SearchGuide, search) = nothing
finish_offers!(::SearchGuide, search) = nothing

"One run of a batch search, with the queues, caches and buffers that its steps share."
mutable struct BatchSearch{T, P <: AbstractPlanner, PR <: PlanningProblem, S <: BatchInformedSearchState, F, G <: SearchGuide, VQ, EQ, R <: SolutionRecorder, TO}
	const planner::P
	const problem::PR
	const state::S
	const sample_finder::F
	const guide::G
	const edge_cache::Dict{BatchEdge, CachedEdge{T}}
	const vertex_queue::VQ
	const edge_queue::EQ
	const near_samples::Vector{Int}
	const near_nodes::Vector{Int}
	const near_goal::Vector{Int}
	const changed::Vector{Int} # nodes whose cost the last rewiring changed
	const budget::SearchBudget
	const recorder::R
	const timers::TO
	best_cost::T
	radius::T
	samples::Int
end

"Options that BIT* and AIT* share must make sense."
function check_batch_options(; n_samples, batch_size, max_time, max_neighbors)
	n_samples >= 0 || throw(ArgumentError("n_samples must be nonnegative"))
	batch_size > 0 || throw(ArgumentError("batch_size must be positive"))
	max_time >= 0 || throw(ArgumentError("max_time must be nonnegative"))
	(max_neighbors == -1 || max_neighbors > 0) || throw(ArgumentError("max_neighbors must be -1 or positive"))
	return nothing
end

"Run a batch search with the guide of the planner."
function run_batch_search(planner, problem::PlanningProblem{N, T}, guide::SearchGuide, finder_factory, instrument) where {N, T}
	timers = planner_timers(instrument)
	timer = timers.phases
	budget = SearchBudget(planner.max_time)
	recorder = SolutionRecorder(problem, budget, planner.convergence_log_frequency)
	state, finder_name = make_batch_state(problem, planner.n_samples + 1, finder_factory)
	on_planner_init!(planner.sampler, state, problem)
	search = BatchSearch(
		planner, problem, state, make_sample_finder(state, problem.workspace), guide,
		Dict{BatchEdge, CachedEdge{T}}(), PriorityQueue{Int, T}(), PriorityQueue{BatchEdge, T}(),
		Int[], Int[], Int[], Int[], budget, recorder, timers, T(Inf), zero(T), 0,
	)
	status = @maybe_timeit timer "Main Loop" search_batches!(search)
	return conclude(state, problem, recorder, status, search.samples; timer, instrument, finder_name)
end

"Add batches and search each one until its queues are empty, the samples are used up or the time is over."
function search_batches!(search::BatchSearch)
	while search.samples < search.planner.n_samples
		exhausted(search.budget) && return :timed_out_graceful
		add_batch!(search)
		prepare!(search.guide, search)
		fill_vertex_queue!(search)
		search_batch!(search) || return :timed_out_graceful
	end
	return :failed
end

"Sample a batch, prune what cannot improve the best solution, and set the connection radius."
function add_batch!(search::BatchSearch{T}) where {T}
	(; planner, problem, state, sample_finder) = search
	timer = search.timers.phases
	use_h = planner.use_heuristic
	n = min(planner.batch_size, planner.n_samples - search.samples)
	update_best_cost!(search)
	new_samples = @maybe_timeit timer "Sample Batch" sample_batch!(
		state, planner.sampler, problem, n;
		include_goal_sample = planner.include_goal_sample,
		use_informed_sampling = supports_informed_sampling(problem, use_h && planner.informed_sampling),
		best_cost = search.best_cost,
	)
	search.samples += n
	@maybe_timeit timer "Index Sample Batch" index_sample_batch!(sample_finder, state, new_samples)
	if planner.use_graph_pruning
		@maybe_timeit timer "Graph Pruning" prune_informed_graph!(state, sample_finder, problem, search.best_cost, use_h)
		@maybe_timeit timer "Prune Edge Cache" prune_edges!(search.edge_cache, state)
		update_best_cost!(search)
	end
	search.radius = connection_radius(search)
	return nothing
end

update_best_cost!(search::BatchSearch) = search.best_cost = find_best_goal_node_cost(search.state, search.problem.goal, search.near_goal)[2]

function connection_radius(search::BatchSearch{T}) where {T}
	(; planner, problem, state) = search
	n = max(active_node_count(state) + active_sample_count(state), 2)
	radius = compute_radius(planner.radius_computer, planner.search_radius_factor, planner.n_samples, n, length(problem.start), problem.workspace)
	return min(T(radius), problem.bvp.constraints.b)
end

"Priority of a node in the queue, or `nothing` if no path through it can beat the best solution."
function node_priority(search::BatchSearch, idx::Int)
	(; problem, state) = search
	x, g = state.states[idx], state.costs[idx]
	g + cost_to_go_lower_bound(problem, x, search.planner.use_heuristic) < search.best_cost || return nothing
	return g + estimate_to_go(search.guide, search, true, idx, x)
end

function fill_vertex_queue!(search::BatchSearch)
	empty!(search.vertex_queue)
	empty!(search.edge_queue)
	for idx in 1:search.state.node_count
		search.state.node_active[idx] || continue
		priority = node_priority(search, idx)
		priority === nothing || push!(search.vertex_queue, idx => priority)
	end
	return nothing
end

"Expand vertices and try edges, the most promising first. Returns `false` when the time is over."
function search_batch!(search::BatchSearch)
	(; vertex_queue, edge_queue) = search
	timer = search.timers.phases
	iteration = 0
	while !isempty(vertex_queue) || !isempty(edge_queue)
		iteration += 1
		(iteration & 63) == 0 && exhausted(search.budget) && return false
		if isempty(edge_queue) || best_queue_priority(vertex_queue) <= best_queue_priority(edge_queue)
			idx = popfirst!(vertex_queue).first
			@maybe_timeit timer "Expand Vertex" expand_vertex!(search, idx)
		else
			edge = popfirst!(edge_queue).first
			accepted = @maybe_timeit timer "Process Edge" process_edge!(search, edge)
			accepted > 0 && requeue!(search, accepted)
		end
	end
	return true
end

"After an edge has joined the tree: queue the nodes that became cheaper and record a better solution."
function requeue!(search::BatchSearch, accepted::Int)
	update_best_cost!(search)
	for idx in (isempty(search.changed) ? (accepted:accepted) : search.changed)
		search.state.node_active[idx] || continue
		priority = node_priority(search, idx)
		priority === nothing || enqueue_best!(search.vertex_queue, idx, priority)
	end
	record_improvement!(search.recorder, search.samples, search.best_cost)
	return nothing
end

# --- Expanding a vertex ---

"Offer the edges from a node to the samples and nodes around it."
function expand_vertex!(search::BatchSearch, idx::Int)
	(; state, near_samples, near_nodes) = search
	state.node_active[idx] || return nothing
	x = state.states[idx]
	start_offers!(search.guide, search)
	find_neighbors_in_range!(near_samples, search.sample_finder, x, search.radius, state.samples)
	for target in near_samples
		state.sample_active[target] || continue
		consider_edge!(search, BatchEdge(idx, target, false), x, state.samples[target]) || return nothing
	end
	find_neighbors_in_range!(near_nodes, state.finder, x, search.radius, view(state.states, 1:state.node_count))
	for target in near_nodes
		(state.node_active[target] && target != 1 && target != idx) || continue
		would_create_cycle(state.tree, target, idx) && continue
		consider_edge!(search, BatchEdge(idx, target, true), x, state.states[target]) || return nothing
	end
	finish_offers!(search.guide, search)
	return nothing
end

"Offer an edge if it could improve its target and the best solution. Returns `false` if the guide wants no more edges."
function consider_edge!(search::BatchSearch, edge::BatchEdge, x_from, x_to)
	(; problem, state, guide) = search
	edge_is_invalid(search.edge_cache, edge) && return true
	reached = state.costs[edge.parent] + estimate_edge(guide, search, edge, x_from, x_to)
	edge.target_is_tree && !(reached < state.costs[edge.target]) && return true
	reached + cost_to_go_lower_bound(problem, x_to, search.planner.use_heuristic) < search.best_cost || return true
	priority = reached + estimate_to_go(guide, search, edge.target_is_tree, edge.target, x_to)
	return offer_edge!(guide, search, edge, sum(abs2, x_to - x_from), priority)
end

# --- Trying an edge ---

"Evaluate an edge and add it to the tree if it helps. Returns the node that it leads to, or 0."
function process_edge!(search::BatchSearch{T}, edge::BatchEdge) where {T}
	(; problem, state) = search
	edge_is_open(search, edge) || return 0
	x_from = state.states[edge.parent]
	x_to = edge.target_is_tree ? state.states[edge.target] : state.samples[edge.target]
	current_cost = edge.target_is_tree ? state.costs[edge.target] : T(Inf)
	to_go = cost_to_go_lower_bound(problem, x_to, search.planner.use_heuristic)
	helps(edge_cost) = (new_cost = state.costs[edge.parent] + edge_cost; new_cost < current_cost && new_cost + to_go < search.best_cost)

	estimate = estimate_edge(search.guide, search, edge, x_from, x_to)
	helps(estimate) || return 0
	known_cost = cached_edge_cost(search.edge_cache, edge)
	edge_cost = known_cost === nothing ? exact_edge_cost(search, x_from, x_to, estimate) : known_cost
	if known_cost === nothing && !within_edge_cost_budget(problem.bvp.cost, edge_cost, search.planner.cost_steer_threshold)
		reject_edge!(search.guide, search, edge, EDGE_COST_REJECTED)
		return 0
	end
	helps(edge_cost) || return 0
	if known_cost === nothing
		if !(@maybe_timeit search.timers.kernels "Collision Check" is_free_motion(problem.checker, x_from, x_to))
			reject_edge!(search.guide, search, edge, EDGE_COLLISION_INVALID)
			return 0
		end
		cache_valid_edge!(search.edge_cache, edge, edge_cost)
	end
	accepted = join_tree!(search, edge, x_to, edge_cost)
	record_first!(search.recorder, state, problem.goal, accepted, search.samples)
	return accepted
end

"Are both ends of the edge still in use, and would it keep the tree free of cycles?"
function edge_is_open(search::BatchSearch, edge::BatchEdge)
	(; state) = search
	state.node_active[edge.parent] || return false
	edge_is_invalid(search.edge_cache, edge) && return false
	edge.target_is_tree || return state.sample_active[edge.target]
	return state.node_active[edge.target] && edge.target != edge.parent && !would_create_cycle(state.tree, edge.target, edge.parent)
end

"Cost of an edge, which the estimate already is for some objectives."
function exact_edge_cost(search::BatchSearch, x_from, x_to, estimate)
	search.planner.use_heuristic && optimistic_edge_cost_is_exact(search.problem.bvp.cost) && return estimate
	return @maybe_timeit search.timers.kernels "Steer: Cost Eval" search.problem.bvp(x_from, x_to)
end

"Rewire the target node, or turn the target sample into a node. Returns the index of the node."
function join_tree!(search::BatchSearch, edge::BatchEdge, x_to, edge_cost)
	(; planner, state, edge_cache, changed) = search
	new_cost = state.costs[edge.parent] + edge_cost
	if edge.target_is_tree
		rewire_with_costs!(state.tree, state.costs, edge.target, edge.parent, new_cost, planner.propagate_cost, changed)
		return edge.target
	end
	empty!(changed)
	consume_sample!(search.sample_finder, state, edge.target)
	new_idx = add_batch_node!(state, x_to, edge.parent, new_cost)
	node_edge = BatchEdge(edge.parent, new_idx, true)
	cache_valid_edge!(edge_cache, node_edge, edge_cost)
	delete!(edge_cache, edge)
	sample_joined!(search.guide, search, edge, node_edge)
	on_node_added!(planner.sampler, new_idx, edge.parent, state, search.problem)
	return new_idx
end
