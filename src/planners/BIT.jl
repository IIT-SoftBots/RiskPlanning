"BIT*: a batch search ordered by static lower bounds."
module BITPlanner

using TimerOutputs: TimerOutput
using ..InformedSearchUtils
using ..InformedSearchUtils: InformedSearchUtils as Batch
using ..NeighborFinders
using ..PlanningCore
using ..RadiusSchedules
using ..SamplingUtils

export BITStar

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
	check_batch_options(; n_samples, batch_size, max_time, max_neighbors)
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

PlanningCore.plan!(planner::BITStar, problem::PlanningProblem{N, T}, finder_factory = make_ntree_finder; instrument::Union{Bool, TimerOutput} = false) where {N, T} =
	run_batch_search(planner, problem, StaticGuide{T}(), finder_factory, instrument)

"Lower bounds that do not change during the search. If the neighbours are limited, the nearest ones are taken."
struct StaticGuide{T} <: SearchGuide
	estimates::Dict{BatchEdge, T}
	offers::Vector{BatchCandidate{T}}
end
StaticGuide{T}() where {T} = StaticGuide{T}(Dict{BatchEdge, T}(), BatchCandidate{T}[])

Batch.prepare!(guide::StaticGuide, search) = prune_edges!(guide.estimates, search.state)
Batch.estimate_edge(guide::StaticGuide, search, edge, x_from, x_to) =
	cached_edge_cost_lower_bound!(guide.estimates, edge, search.problem, x_from, x_to, search.planner.use_heuristic)
Batch.estimate_to_go(::StaticGuide, search, is_node, idx, x) = cost_to_go_lower_bound(search.problem, x, search.planner.use_heuristic)
Batch.reject_edge!(::StaticGuide, search, edge, status) = cache_invalid_edge!(search.edge_cache, edge, status)
function Batch.sample_joined!(guide::StaticGuide, search, edge, node_edge)
	haskey(guide.estimates, edge) && (guide.estimates[node_edge] = pop!(guide.estimates, edge))
	return nothing
end

Batch.start_offers!(guide::StaticGuide, search) = empty!(guide.offers)
function Batch.offer_edge!(guide::StaticGuide, search, edge, distance_squared, priority)
	if search.planner.max_neighbors > 0
		push!(guide.offers, BatchCandidate(distance_squared, priority, edge))
	else
		enqueue_best!(search.edge_queue, edge, priority)
	end
	return true
end
function Batch.finish_offers!(guide::StaticGuide, search)
	sort!(guide.offers; by = c -> (c.distance_squared, !c.edge.target_is_tree, c.edge.target))
	for c in Iterators.take(guide.offers, max(search.planner.max_neighbors, 0))
		enqueue_best!(search.edge_queue, c.edge, c.priority)
	end
	return nothing
end

end # module BITPlanner
