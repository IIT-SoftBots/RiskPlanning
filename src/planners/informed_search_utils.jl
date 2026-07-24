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

include("informed_search_utils/batch_state.jl")
include("informed_search_utils/edge_cache.jl")
include("informed_search_utils/heuristics.jl")
include("informed_search_utils/sampling.jl")
include("informed_search_utils/pruning.jl")
include("informed_search_utils/solution_recording.jl")

end
