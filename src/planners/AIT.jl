"AIT*: a batch search ordered by a reverse search that learns from rejected edges."
module AITPlanner

using DataStructures: PriorityQueue
using TimerOutputs
using TimerOutputs: TimerOutput
using ..InformedSearchUtils
using ..InformedSearchUtils: InformedSearchUtils as Batch
using ..NeighborFinders
using ..PlanningCore
using ..RadiusSchedules
using ..SamplingUtils
using ..TimingMacros

export AITStar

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
	check_batch_options(; n_samples, batch_size, max_time, max_neighbors)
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

@inline vertex_state(state, key::AITVertexKey) = key[1] ? state.states[key[2]] : state.samples[key[2]]

@inline function vertex_active(state, key::AITVertexKey)
	return key[1] ?
		(1 <= key[2] <= state.node_count && state.node_active[key[2]]) :
		(1 <= key[2] <= length(state.sample_active) && state.sample_active[key[2]])
end

include("ait/reverse_state.jl")
include("ait/reverse_search.jl")

PlanningCore.plan!(planner::AITStar, problem::PlanningProblem{N, T}, finder_factory = make_ntree_finder; instrument::Union{Bool, TimerOutput} = false) where {N, T} =
	run_batch_search(planner, problem, ReverseGuide(AITReverseState(T, planner.n_samples + 1), AITReverseBuffers(), Ref(0)), finder_factory, instrument)

"Cost to the goal from a reverse search on the same graph, repaired whenever an edge is rejected."
struct ReverseGuide{T} <: SearchGuide
	reverse::AITReverseState{T}
	buffers::AITReverseBuffers
	offered::Base.RefValue{Int}
end

reverse_graph(guide::ReverseGuide, search) = ReverseGraph(
	search.state, search.sample_finder, search.edge_cache, search.problem, search.radius,
	search.planner.use_heuristic, guide.buffers, search.planner.reverse_search_expansions,
)

function Batch.prepare!(guide::ReverseGuide, search)
	@maybe_timeit search.timer "Reverse Search" refresh_reverse_search!(guide.reverse, reverse_graph(guide, search))
	return nothing
end
Batch.estimate_edge(::ReverseGuide, search, edge, x_from, x_to) = edge_cost_lower_bound(search.problem, x_from, x_to, search.planner.use_heuristic)
Batch.estimate_to_go(guide::ReverseGuide, search, is_node, idx, x) =
	reverse_estimate(guide.reverse, search.state, search.problem, (is_node, idx), search.planner.use_heuristic)
function Batch.reject_edge!(guide::ReverseGuide, search, edge, status)
	cache_invalid_edge!(search.edge_cache, edge, status)
	return repair_after_rejection!(guide.reverse, edge, reverse_graph(guide, search))
end
function Batch.sample_joined!(guide::ReverseGuide, search, edge, node_edge)
	graph = reverse_graph(guide, search)
	transfer_sample_reverse_state!(guide.reverse, search.state, edge.target, node_edge.target, guide.buffers)
	update_reverse_vertex!(guide.reverse, (true, node_edge.target), graph)
	repair_reverse_search!(guide.reverse, graph)
	return nothing
end

# If the neighbours are limited, the first ones found are taken.
Batch.start_offers!(guide::ReverseGuide, search) = guide.offered[] = 0
function Batch.offer_edge!(guide::ReverseGuide, search, edge, distance_squared, priority)
	enqueue_best!(search.edge_queue, edge, priority)
	guide.offered[] += 1
	limit = search.planner.max_neighbors
	return limit <= 0 || guide.offered[] < limit
end

end # module AITPlanner
