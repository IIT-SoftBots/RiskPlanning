"Batch search on an implicit random geometric graph, the common part of BIT* and AIT*."
module InformedSearchUtils

using LinearAlgebra
using StaticArrays
using DataStructures: PriorityQueue
using TimerOutputs
using ..CollisionChecking
using ..NeighborFinders
using ..PlanningCore
using ..PlanningCore: would_create_cycle, rewire_with_costs!
using ..RadiusSchedules
using ..RiskCostsDefinitions
using ..SamplingUtils
using ..SearchRuns
using ..SolutionUtils
using ..TimingMacros

export BatchInformedSearchState, BatchEdge, BatchCandidate, make_batch_state, add_batch_node!
export sample_batch!, make_sample_finder, index_sample_batch!, consume_sample!
export active_sample_count, active_node_count, prune_informed_graph!
export CachedEdge, EDGE_VALID, EDGE_COLLISION_INVALID, EDGE_COST_REJECTED
export edge_is_invalid, cached_edge_cost, cache_valid_edge!, cache_invalid_edge!, prune_edges!
export within_edge_cost_budget, edge_cost_lower_bound, cached_edge_cost_lower_bound!, optimistic_edge_cost_is_exact
export cost_to_come_lower_bound, cost_to_go_lower_bound, supports_informed_sampling
export best_queue_priority, enqueue_best!
export SearchGuide, BatchSearch, run_batch_search, check_batch_options

include("informed_search_utils/batch_state.jl")
include("informed_search_utils/edge_cache.jl")
include("informed_search_utils/heuristics.jl")
include("informed_search_utils/sampling.jl")
include("informed_search_utils/pruning.jl")
include("informed_search_utils/queues.jl")
include("informed_search_utils/batch_search.jl")

end # module InformedSearchUtils
