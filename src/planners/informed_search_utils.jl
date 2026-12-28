module InformedSearchUtils

using StaticArrays
using LinearAlgebra
using SpecialFunctions: gamma
using DataStructures: PriorityQueue
using ..CollisionChecking
using ..PlanningCore
using ..PlanningCore: would_create_cycle, rewire_with_costs!
using ..NeighborFinders
using ..RiskCostsDefinitions
using ..SamplingUtils
using ..SolutionUtils

export BatchInformedSearchState, BatchEdge, BatchCandidate
export make_batch_state, add_batch_node!, rewire_batch_node!, would_create_cycle
export sample_batch!, make_sample_finder, index_sample_batch!, consume_sample!
export bit_ait_rgg_radius_fn, compute_radius, active_sample_count, active_node_count, prune_informed_graph!
export CachedEdge, EDGE_VALID, EDGE_COLLISION_INVALID, EDGE_COST_REJECTED
export edge_is_invalid, cached_edge_cost, cache_valid_edge!, cache_invalid_edge!
export cache_collision_invalid_edge!, cache_cost_rejected_edge!, prune_edge_cache!
export prune_edge_estimate_cache!
export within_edge_cost_budget, edge_cost_lower_bound, cached_edge_cost_lower_bound!, optimistic_edge_cost_is_exact
export cost_to_come_lower_bound, cost_to_go_lower_bound, supports_informed_sampling
export record_first_solution!, record_improvement!
export best_queue_priority, enqueue_best!

include("informed_search_utils/batch_state.jl")
include("informed_search_utils/edge_cache.jl")
include("informed_search_utils/heuristics.jl")
include("informed_search_utils/sampling.jl")
include("informed_search_utils/pruning.jl")
include("informed_search_utils/solution_recording.jl")
include("informed_search_utils/queues.jl")

end
