module RRTPlanner

using StaticArrays
using Graphs
using NearestNeighbors
using LinearAlgebra
using Infiltrator
using ..Dynamics
using ..CollisionChecking
using ..RiskCostsDefinitions
using ..PlanningCore
using ..NeighborFinders
using ..RiskComputation
using ..SamplingUtils
using ..SolutionUtils

export RRTStar, constant_radius_fn, shrinking_radius_fn, linear_decay_fn, exponential_decay_fn


"""
    constant_radius_fn(gamma, n_total, n_current, dim)

A radius computer that returns a constant factor, ignoring the search progress.
This maintains the original behavior. `gamma` is used as the fixed factor.
"""
constant_radius_fn(gamma, n_total, n_current, dim) = gamma

"""
    shrinking_radius_fn(gamma, n_total, n_current, dim)

A radius computer that returns a shrinking factor based on the RRT* formula,
adapted as a heuristic for the Euclidean search space.
"""
function shrinking_radius_fn(gamma, n_total, n_current, dim)
    # Use n_current + 1 to avoid log(1) = 0 on the first iteration
    return gamma * (log(n_current + 1) / (n_current + 1))^(1/dim)
end

# These are new
"""
    linear_decay_fn(gamma, n_total, n_current, dim; min_factor=0.1)

A radius computer that decays the radius factor linearly from `gamma` at the
start of the search to `gamma * min_factor` at the end.
"""
function linear_decay_fn(gamma, n_total, n_current, dim; min_factor=0.1)
    progress = n_current / n_total
    scale = 1.0 - progress * (1.0 - min_factor)
    return gamma * scale
end

"""
    exponential_decay_fn(gamma, n_total, n_current, dim; min_factor=0.1, decay_rate=5.0)

A radius computer that decays exponentially from `gamma` towards a minimum value.
The `decay_rate` controls the speed of the decay.
"""
function exponential_decay_fn(gamma, n_total, n_current, dim; min_factor=0.1, decay_rate=5.0)
    start_factor = gamma
    end_factor = gamma * min_factor
    progress = n_current / n_total
    
    scale = end_factor + (start_factor - end_factor) * exp(-decay_rate * progress)
    return scale
end


"""
    RRTStar <: AbstractPlanner

The RRT* algorithm for optimal motion planning.

This implementation is a generic framework that can be configured with different samplers,
cost functions, and neighbor-finding strategies to solve a variety of planning problems.

# Fields
- `sampler::AbstractSampler`: The sampling strategy used to explore the state space (e.g., `UniformSampler`, `FrontierSampler`).
- `propagate_cost::Bool`: If `true`, performs full cost propagation down the tree during a rewire operation. This is necessary to guarantee asymptotic optimality but incurs a performance cost. If `false`, only the immediate rewired node's cost is updated, which is faster but forfeits the optimality guarantee.
- `search_radius_factor::Float64`: A multiplier for the steering distance (`b`) that defines the Euclidean radius for neighbor searches during the connect and rewire steps.
- `steer_threshold::Float64`: The maximum cost (e.g., risk or length) allowed for a single steer action. This constrains the growth of a single edge.
- `n_samples::Int`: The total number of samples to generate, defining the planner's runtime.
"""
struct RRTStar{T,S <: AbstractSampler, F<:Function} <: AbstractPlanner
    sampler::S
    propagate_cost::Bool
    search_radius_factor::T
    steer_threshold::T
    n_samples::Int
    max_time::T
    radius_computer::F      
    max_neighbors::Int
    convergence_log_frequency::Int
end
RRTStar(; 
n_samples = 1000, 
search_radius_factor = 1.5, 
cost_steer_threshold = 1.0, 
sampler = UniformSampler(), 
propagate_cost = true, 
max_time = 30.0,
radius_computer = constant_radius_fn,
max_neighbors = -1,
convergence_log_frequency = -1) = 
RRTStar(sampler, propagate_cost, search_radius_factor, cost_steer_threshold, n_samples, max_time, radius_computer, max_neighbors, convergence_log_frequency)

# Internal mutable state for a running planner instance
mutable struct RRTStarState{N, T, F <: NeighborFinder{N, T}}
    graph::SimpleDiGraph{Int}
    states::Vector{SVector{N, T}}
    costs::Vector{T} # Cost-to-come for each node
    finder::F
    node_count::Int
end

"""
    plan!(planner::AbstractPlanner, problem::PlanningProblem, finder_factory)

The main entry point for running a motion planner.

# Arguments
- `planner`: An instance of an `AbstractPlanner` subtype (e.g., `RRTStar`).
- `problem`: The `PlanningProblem` to be solved.
- `finder_factory`: A function that creates a `NeighborFinder`. This allows the user to select the spatial data structure at runtime. Examples: `make_kdtree_finder`, `make_quadtree_finder`.
"""

function PlanningCore.plan!(
    planner::RRTStar, 
    problem::PlanningProblem{N,T,GS,WS,CC,BVP}, 
    finder_factory = make_quadtree_finder
) where {N,T,GS,WS,CC,BVP}

    start_time = time() # Start the timer
    first_solution_info_ref = Ref{Union{FirstSolutionInfo{N,T}, Nothing}}(nothing)
    first_solution_found = false


    final_status = :failed
    max_nodes = planner.n_samples + 1
    states_vec = Vector{SVector{N, T}}(undef, max_nodes)
    states_vec[1] = problem.start
    costs_vec = Vector{T}(undef, max_nodes)
    costs_vec[1] = zero(T)

    # --- Initialization ---
    # The finder is now created here using the factory passed to the function.
    initial_states_view = view(states_vec, 1:1)
    initial_finder = finder_factory(initial_states_view, problem.workspace)

    finder_name = string(nameof(typeof(initial_finder)))

    # --- Initialization ---
    state = RRTStarState(
        SimpleDiGraph(1),
        states_vec,
        costs_vec,
        initial_finder,
        1
    )

    # This lets the sampler set up its internal state (like the PQ).
    on_planner_init!(planner.sampler, state, problem)

    bvp = problem.bvp
    steering_dist = bvp.constraints.b
    risk_radius = planner.steer_threshold
    euclidean_search_radius = planner.search_radius_factor

    convergence_history = Tuple{Float64, T}[]

    # --- Pre-allocate a buffer for neighbor searches ---
    # This vector will be reused in every iteration, regardless of the finder type.
    candidate_indices_buffer = Int[]
    sizehint!(candidate_indices_buffer, 50) # Optional: for performance


    # --- Main Loop ---
    for i in 1:planner.n_samples

        if (time() - start_time) > planner.max_time
            final_status = :timed_out_graceful
            break # Exit the loop
        end

        euclidean_search_radius = planner.radius_computer(planner.search_radius_factor, planner.n_samples, i, N)
         

        # 1. Sample
        x_rand = sample(planner.sampler,state,problem)

        # 2. Find nearest node in the tree
        nearest_idx, nearest_dist = find_nearest_neighbor(state.finder, x_rand, view(state.states, 1:state.node_count))
        # Handle case where tree is empty or nn fails
        nearest_idx == -1 && continue
        x_nearest = state.states[nearest_idx]

        # 3. Steer towards the random sample
        x_new::SVector{N,T}, _ = steer_towards(bvp, x_nearest, x_rand, steering_dist, risk_radius)
        # Skip if steer produced no meaningful movement
        norm(x_new - x_nearest) < 1.0e-6 && continue

        # 4. Check for collision on the new edge
        if is_free_motion(problem.checker, x_nearest, x_new)
            # 5. Find candidate neighbors using the UNIFIED, MODULAR interface.
            find_neighbors_in_range!(
                candidate_indices_buffer,
                state.finder,
                x_new,
                euclidean_search_radius,
                view(state.states, 1:state.node_count) # Pass states for Quadtree
            )

            if planner.max_neighbors > 0 && length(candidate_indices_buffer) > planner.max_neighbors
                # Sort by distance to find the closest neighbors. This is crucial.
                sort!(candidate_indices_buffer, by=idx -> norm(state.states[idx] - x_new))
                # Truncate the buffer to the desired size.
                resize!(candidate_indices_buffer, planner.max_neighbors)
            end

            # --- Choose Parent (Connect Step) ---
            parent_idx, min_cost_to_new = choose_best_parent(
                state, x_new, nearest_idx, candidate_indices_buffer,
                problem.bvp, problem.checker
            )
            new_idx = add_node!(state, x_new, parent_idx, min_cost_to_new)

            # Updates sampler if it uses something like a frontier
            on_node_added!(planner.sampler, new_idx, parent_idx, state, problem)

            if !first_solution_found && (x_new in problem.goal)
                # Save first solution to benchmark these
                first_path, _ = _backtrack_path(state.graph, state.states, new_idx)
                
                first_solution_info_ref[] = FirstSolutionInfo(
                    first_path,
                    min_cost_to_new,
                    calculate_path_length(first_path),
                    time() - start_time,
                    state.node_count
                )
                first_solution_found = true
                if planner.convergence_log_frequency > 0 
                    fsi = first_solution_info_ref[]
                    push!(convergence_history, (fsi.time_found, fsi.cost))
                end
            end

            rewire_status = rewire_neighbors!(
                state, planner, new_idx, candidate_indices_buffer, # Use the buffer again
                parent_idx, problem.bvp, problem.checker, start_time, planner.max_time
            )

            if rewire_status != :ok
                #@infiltrate
                final_status = rewire_status   # Either graceful or corrupted
                break
            end
        end

        if planner.convergence_log_frequency > 0 && i % planner.convergence_log_frequency == 0
            current_best_cost = _find_best_goal_node_cost(state, problem.goal)
            
            # Log only if a solution exists and it's better than the last logged cost
            if isfinite(current_best_cost) && (isempty(convergence_history) || current_best_cost < convergence_history[end][2])
                push!(convergence_history, (time() - start_time, current_best_cost))
            end
        end

    end

    planning_time = time() - start_time

    # --- FINAL LOG: Ensure the final best cost is recorded ---
    if planner.convergence_log_frequency > 0
        final_best_cost = _find_best_goal_node_cost(state, problem.goal)
        if isfinite(final_best_cost)
            push!(convergence_history, (planning_time, final_best_cost))
        end
    end

    return extract_solution(state, problem, planning_time, first_solution_info_ref[], finder_name, final_status, convergence_history)
end

function add_node!(state::RRTStarState, new_state, parent_idx, cost_to_come)
    state.node_count += 1
    new_idx = state.node_count

    state.states[new_idx] = new_state
    state.costs[new_idx] = cost_to_come

    add_vertex!(state.graph)
    add_edge!(state.graph, parent_idx, new_idx)

    # Update the finder. This mutates Quadtree or rebuilds KDTree/BruteTree.
    state.finder = update_finder!(state.finder, new_state, new_idx, state.states)

    return new_idx
end

function choose_best_parent(state, x_new, nearest_idx, candidates, bvp, checker)
    parent_idx = nearest_idx
    # This cost_of_edge assumes the steer was from nearest_idx. We need to recalculate.
    min_cost_to_new = state.costs[nearest_idx] + bvp(state.states[nearest_idx], x_new)

    for idx in candidates
        cost_from_neighbor = bvp(state.states[idx], x_new)

        if is_free_motion(checker, state.states[idx], x_new) && (state.costs[idx] + cost_from_neighbor < min_cost_to_new)
            min_cost_to_new = state.costs[idx] + cost_from_neighbor
            parent_idx = idx
        end
    end
    return parent_idx, min_cost_to_new
end

function rewire_neighbors!(state::RRTStarState, planner::RRTStar, new_idx, candidates, parent_idx, bvp, checker, start_time::T, max_time::T) where {T}
    x_new = state.states[new_idx]

    if (time() - start_time) > max_time
        return :timed_out_graceful  
    end

    for idx in candidates
        if idx == parent_idx
            continue
        end

        if (time() - start_time) > max_time
            return :timed_out_graceful 
        end

        cost_through_new = bvp(x_new, state.states[idx])

        if is_free_motion(checker, x_new, state.states[idx]) && (state.costs[new_idx] + cost_through_new < state.costs[idx])

            # This node `idx` is being rewired to have `x_new` as its parent.
            old_parent = inneighbors(state.graph, idx)[1]

            # Update graph topology
            rem_edge!(state.graph, old_parent, idx)
            add_edge!(state.graph, new_idx, idx)

            # --- Start Cost Propagation from this rewired node ---
            # The cost reduction at this node is the starting point.
            new_cost_for_idx = state.costs[new_idx] + cost_through_new
            cost_difference = state.costs[idx] - new_cost_for_idx
            state.costs[idx] = new_cost_for_idx

            # Use a queue for a Breadth-First-Search traversal of all descendants
            if planner.propagate_cost
                q = [idx]
                while !isempty(q)
                    if (time() - start_time) > max_time
                        return :timed_out_corrupted # A timeout occurred during cost propagation
                    end
                    curr_node = popfirst!(q)
                    for child in outneighbors(state.graph, curr_node)
                        # Apply the same cost reduction to the child
                        state.costs[child] -= cost_difference
                        # Add the child to the queue to continue the traversal
                        push!(q, child)
                    end
                end
            end
        end
    end
    return :ok
end


"""
Finds the best path to the goal region and returns a PlannerSolution.
"""
function extract_solution(state::RRTStarState{N, T},  problem::PlanningProblem, planning_time::T, first_solution_info::Union{FirstSolutionInfo{N,T}, Nothing}, finder_name::String, final_status::Symbol, convergence_history::Vector{Tuple{T, T}}) where {N, T}

    current_status = final_status # final_status is passed in

    # --- RECOVERY STEP ---
    if current_status == :timed_out_corrupted
        @warn "Planner timed out during a critical update. Attempting to recover state..."
        _recalculate_all_costs!(state, problem.bvp)
        current_status = :timed_out_recovered # A new status for clarity
    end

     # --- Case 1: State is corrupted. Do not process the final graph. ---
    if current_status == :timed_out_corrupted
        return PlannerSolution(
            current_status,
            [state.states[1]], T(Inf), T(Inf), # Invalid final path/cost
            state.graph,
            view(state.states, 1:state.node_count), [1],
            view(state.costs, 1:state.node_count),
            planning_time,
            finder_name,
            first_solution_info, # Preserve the valid first solution
            convergence_history
        )
    end

    # If not proceed normally
    final_states = state.states[1:state.node_count]
    final_nodes_in_goal = Int[] 
    sizehint!(final_nodes_in_goal, 20)
    find_neighbors_in_range!(
        final_nodes_in_goal, state.finder, problem.goal.region.c, 
        problem.goal.region.r, final_states
    )

    best_goal_idx = if isempty(final_nodes_in_goal)
        -1
    else
        final_nodes_in_goal[argmin(state.costs[final_nodes_in_goal])]
    end
    
    # 1. Determine status based *only* on whether a goal node was found.

    if best_goal_idx != -1
         # If a solution exists after recovery, status becomes :success_recovered
        current_status = (current_status == :timed_out_recovered) ? :success_recovered : :success
    end

    if current_status == :success || current_status == :success_recovered
        final_path, path_indices = _backtrack_path(state.graph, state.states, best_goal_idx)
        final_path_length = calculate_path_length(final_path)

        # 2. Populate the PlannerSolution, passing the `timed_out` flag through.
        return PlannerSolution(
            current_status, 
            final_path,
            state.costs[best_goal_idx],
            final_path_length,
            state.graph,
            view(state.states, 1:state.node_count),
            path_indices,
            view(state.costs, 1:state.node_count),
            planning_time,
            finder_name,
            first_solution_info,
            convergence_history
        )
    else # Case: :failed
        return PlannerSolution(
            current_status, #Either failed or graceful corruption
            [state.states[1]], T(Inf), T(Inf),
            state.graph,
            view(state.states, 1:state.node_count), [1],
            view(state.costs, 1:state.node_count),
            planning_time,
            finder_name,
            first_solution_info,
            convergence_history
        )
    end
end


"""
    _backtrack_path(graph, states, end_idx) -> (Vector{SVector}, Vector{Int})

Internal helper to reconstruct the path by backtracking from a given end node.
Returns the path (a vector of states) and the path indices.
"""
function _backtrack_path(graph::SimpleDiGraph, states::AbstractVector{SVector{N,T}}, end_idx::Int) where {N,T}
    path_indices_rev = [end_idx]
    curr = end_idx
    while curr != 1
        # Assumes a tree structure where each node has exactly one parent
        parent = inneighbors(graph, curr)[1]
        push!(path_indices_rev, parent)
        curr = parent
    end
    path_indices = reverse(path_indices_rev)
    path = states[path_indices]
    return path, path_indices
end

"""
    _find_best_goal_node_cost(state, goal) -> T

Internal helper to find the minimum cost among all nodes currently in the goal region.
Returns Inf if no nodes are in the goal.
This refactors logic from the original `extract_solution`.
"""
function _find_best_goal_node_cost(
    state::RRTStarState{N, T},
    goal::GoalState
) where {N, T}
    
    nodes_in_goal = Int[]
    sizehint!(nodes_in_goal, 20)
    
    # We must use the finder to get nodes in the goal region
    find_neighbors_in_range!(
        nodes_in_goal, state.finder, goal.region.c, 
        goal.region.r, view(state.states, 1:state.node_count)
    )
    
    if isempty(nodes_in_goal)
        return T(Inf)
    else
        return minimum(state.costs[nodes_in_goal])
    end
end


"""
    _recalculate_all_costs!(state::RRTStarState, bvp)

Performs a full traversal of the graph from the root to recalculate all
cost-to-come values. This is a recovery mechanism for corrupted states.
"""
function _recalculate_all_costs!(state::RRTStarState, bvp)
    # Use a queue for a Breadth-First-Search traversal
    q = [1] # Start with the root node
    state.costs[1] = 0.0
    visited = falses(state.node_count)
    visited[1] = true
    
    head = 1
    while head <= length(q)
        u = q[head]
        head += 1
        
        for v in outneighbors(state.graph, u)
            if !visited[v]
                edge_cost = bvp(state.states[u], state.states[v])
                state.costs[v] = state.costs[u] + edge_cost
                visited[v] = true
                push!(q, v)
            end
        end
    end
end


end # module RRTPlanner
