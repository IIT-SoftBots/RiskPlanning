module CCRRTStarPlanner

using StaticArrays
using Graphs
using LinearAlgebra

# Import necessary components from your existing project structure
using ..Dynamics
using ..CollisionChecking
using ..PlanningCore
using ..NeighborFinders
using ..SamplingUtils
using ..SolutionUtils

export CCRRTStar

# --- Planner Definition ---

"""
    CCRRTStar <: AbstractPlanner

The Chance-Constrained RRT* algorithm.

This planner extends the RRT* framework by incorporating a hard probabilistic
feasibility constraint. A new node or a rewired connection is only accepted if
the path to it is probabilistically safe, as determined by a `ChanceConstraintChecker`.

Optimization (finding the shortest path) is performed using Euclidean distance
as the cost metric, but only among the set of probabilistically feasible paths.

# Fields
- `sampler`: The sampling strategy.
- `n_samples`: The maximum number of samples to generate.
- `max_time`: A timeout for the planning process.
- `search_radius_factor`: A multiplier for the Euclidean search radius.
- `safety_threshold`: The maximum acceptable collision probability (δ). A new edge is
  pruned if its endpoint's collision probability exceeds this value.
- `propagate_cost`: Whether to propagate cost updates during rewiring.
"""
struct CCRRTStar{T, S <: AbstractSampler} <: AbstractPlanner
    sampler::S
    n_samples::Int
    max_time::T
    search_radius_factor::T
    propagate_cost::Bool
end

function CCRRTStar(; 
    n_samples=5000, 
    max_time=30.0, 
    sampler=UniformSampler(), 
    search_radius_factor=1.5,
    propagate_cost=true
)
    return CCRRTStar(sampler, n_samples, max_time, search_radius_factor, propagate_cost)
end

# The internal state is identical to RRTStar's #TODO we should just have RRTStarState then
mutable struct CCRRTStarState{N, T, F <: NeighborFinder{N, T}}
    graph::SimpleDiGraph{Int}
    states::Vector{SVector{N, T}}
    costs::Vector{T} # For CC-RRT*, this will store Euclidean path length
    finder::F
    node_count::Int
end


# --- Main Planning Function ---

function PlanningCore.plan!(
    planner::CCRRTStar, 
    problem::PlanningProblem{N,T,GS,WS,CC,BVP}, 
    finder_factory = make_ntree_finder
) where {N,T,GS,WS,CC<:ChanceConstraintChecker,BVP} # Constrained to the right checker

    start_time = time()
    final_status = :failed

    # --- Initialization ---
    max_nodes = planner.n_samples + 1
    states_vec = Vector{SVector{N, T}}(undef, max_nodes)
    states_vec[1] = problem.start
    costs_vec = Vector{T}(undef, max_nodes)
    costs_vec[1] = zero(T)

    initial_finder = finder_factory(view(states_vec, 1:1), problem.workspace)
    finder_name = string(nameof(typeof(initial_finder)))

    state = CCRRTStarState(
        SimpleDiGraph(1), states_vec, costs_vec, initial_finder, 1
    )
    
    on_planner_init!(planner.sampler, state, problem)

    bvp = problem.bvp
    steering_dist = bvp.constraints.b
    euclidean_search_radius = planner.search_radius_factor
    candidate_indices_buffer = Int[]
    sizehint!(candidate_indices_buffer, 50)   

    # --- Main Loop ---
    for i in 1:planner.n_samples
        (time() - start_time) > planner.max_time && (final_status = :timed_out_graceful; break)

        x_rand = sample(planner.sampler, state, problem)
        nearest_idx, _ = find_nearest_neighbor(state.finder, x_rand, view(state.states, 1:state.node_count))
        nearest_idx == -1 && continue
        x_nearest = state.states[nearest_idx]

        # Simple Euclidean steering, not cost-based
        dist = norm(x_nearest - x_rand)
        x_new = dist > steering_dist ? x_nearest + (x_rand - x_nearest) * (steering_dist / dist) : x_rand
        
        norm(x_new - x_nearest) < 1e-6 && continue

        # --- CORE CC-RRT* LOGIC: Feasibility check before connecting ---
        # 1. Deterministic collision check
        is_det_free = is_free_motion(problem.checker.deterministic_checker, x_nearest, x_new)
        
        # 2. Probabilistic feasibility check (only if deterministic check passes)
        is_prob_feasible = is_det_free && is_probabilistically_feasible(problem.checker, x_new)
        
        if is_prob_feasible
            # This segment is a candidate for connection. Now apply RRT* logic.
            find_neighbors_in_range!(
                candidate_indices_buffer, state.finder, x_new, euclidean_search_radius,
                view(state.states, 1:state.node_count)
            )

            parent_idx, min_cost_to_new = _choose_best_parent_cc(
                state, x_new, nearest_idx, candidate_indices_buffer, problem
            )

            # A parent_idx of -1 indicates no feasible parent was found
            if parent_idx != -1
                new_idx = _add_node_cc!(state, x_new, parent_idx, min_cost_to_new)
                on_node_added!(planner.sampler, new_idx, parent_idx, state, problem)
                
                _rewire_neighbors_cc!(
                    state, planner, new_idx, candidate_indices_buffer, parent_idx, problem
                )
            end
        end
    end

    planning_time = time() - start_time


    T_type = eltype(problem.start)
    
    # Provide a correctly typed empty vector for the convergence history
    empty_history = Tuple{Int, T_type, T_type}[]

    return extract_solution(state, problem, planning_time, nothing, nothing, finder_name, final_status, empty_history)
end


# --- CC-RRT* Specific Helper Functions ---

function _add_node_cc!(state::CCRRTStarState, new_state, parent_idx, cost_to_come)
    state.node_count += 1
    new_idx = state.node_count
    state.states[new_idx] = new_state
    state.costs[new_idx] = cost_to_come
    add_vertex!(state.graph)
    add_edge!(state.graph, parent_idx, new_idx)
    state.finder = update_finder!(state.finder, new_state, new_idx, state.states)
    return new_idx
end

function _choose_best_parent_cc(state, x_new, nearest_idx, candidates, problem)
    min_cost_to_new = typemax(eltype(state.costs))
    best_parent_idx = -1 # Sentinel for no feasible parent

    # Include the `nearest` node in the set of candidates for parentage
    all_candidates = union(candidates, [nearest_idx])

    for idx in all_candidates
        x_neighbor = state.states[idx]
        
        # Check both feasibility constraints for the edge from neighbor to x_new
        is_det_free = is_free_motion(problem.checker.deterministic_checker, x_neighbor, x_new)
        is_prob_feasible = is_det_free && is_probabilistically_feasible(problem.checker, x_new)

        if is_prob_feasible
            # If feasible, check if it offers a lower cost path
            cost_from_neighbor = problem.bvp.cost(x_neighbor, x_new) # EuclideanLength
            potential_new_cost = state.costs[idx] + cost_from_neighbor
            
            if potential_new_cost < min_cost_to_new
                min_cost_to_new = potential_new_cost
                best_parent_idx = idx
            end
        end
    end
    return best_parent_idx, min_cost_to_new
end

function _rewire_neighbors_cc!(state, planner, new_idx, candidates, parent_idx, problem)
    x_new = state.states[new_idx]

    for neighbor_idx in candidates
        (neighbor_idx == parent_idx) && continue
        
        x_neighbor = state.states[neighbor_idx]
        
        # Check both feasibility constraints for the potential new edge from x_new to the neighbor
        is_det_free = is_free_motion(problem.checker.deterministic_checker, x_new, x_neighbor)
        
        # The endpoint of this new edge is the neighbor, so we check its feasibility
        is_prob_feasible = is_det_free && is_probabilistically_feasible(problem.checker, x_neighbor)

        if is_prob_feasible
            cost_through_new = problem.bvp.cost(x_new, x_neighbor) # EuclideanLength
            
            # If rewiring offers a better path...
            if state.costs[new_idx] + cost_through_new < state.costs[neighbor_idx]
                old_parent = inneighbors(state.graph, neighbor_idx)[1]
                rem_edge!(state.graph, old_parent, neighbor_idx)
                add_edge!(state.graph, new_idx, neighbor_idx)

                # Propagate cost updates if enabled
                new_cost_for_neighbor = state.costs[new_idx] + cost_through_new
                cost_difference = state.costs[neighbor_idx] - new_cost_for_neighbor
                state.costs[neighbor_idx] = new_cost_for_neighbor

                if planner.propagate_cost
                    # BFS traversal to update costs of all descendants
                    q = [neighbor_idx]
                    while !isempty(q)
                        curr_node = popfirst!(q)
                        for child in outneighbors(state.graph, curr_node)
                            state.costs[child] -= cost_difference
                            push!(q, child)
                        end
                    end
                end
            end
        end
    end
end

end