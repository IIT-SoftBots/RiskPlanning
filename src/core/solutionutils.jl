module SolutionUtils

using ..PlanningCore
using ..Dynamics
using ..CollisionChecking
using ..NeighborFinders
# NOTE: Previously used Graphs.jl for graph queries (inneighbors, outneighbors, has_edge, edges).
# Now uses PlanningTree helpers from PlanningCore.
using LinearAlgebra
using StaticArrays

export is_successful, get_path, get_path_indices, get_tree, get_states, get_costs_to_come
export get_parent, get_children, get_edge_cost, get_cost_from_parent, calculate_path_length, evaluate_path_cost
export extract_solution, backtrack_path, find_best_goal_node_cost, recalculate_all_costs!

"""
    is_successful(sol::PlannerSolution) -> Bool

Returns `true` if the planner found a solution.
"""
is_successful(sol::PlannerSolution) = sol.status == :success || sol.status == :success_recovered


"""
    get_path(sol::PlannerSolution) -> Vector{SVector}

Returns the sequence of states in the final path if the solution was successful.
Returns a vector containing only the start state if planning failed.
"""
get_path(sol::PlannerSolution) = sol.path

"""
    get_path_indices(sol::PlannerSolution) -> Vector{Int}

Returns the sequence of vertex indices in the graph that form the final path.
"""
get_path_indices(sol::PlannerSolution) = sol.path_indices

"""
    get_tree(sol::PlannerSolution) -> PlanningTree

Returns the entire search tree.
"""
get_tree(sol::PlannerSolution) = sol.tree

"""
    get_states(sol::PlannerSolution) -> Vector{SVector}

Returns the vector of all states explored by the planner.
`get_states(sol)[i]` is the state corresponding to vertex `i` in the graph.
"""
get_states(sol::PlannerSolution) = sol.states

"""
    get_costs_to_come(sol::PlannerSolution) -> Vector{Float}

Returns the vector of costs from the start node to every other node in the graph.
"""
get_costs_to_come(sol::PlannerSolution) = sol.costs_to_come

"""
    get_parent(sol::PlannerSolution, v::Int) -> Int

Returns the vertex index of the parent of node `v`. Errors if `v` is the root node (v=1).
"""
function get_parent(sol::PlannerSolution, v::Int)
    v > 1 || error("Node 1 is the root and has no parent.")
    return tree_get_parent(sol.tree, v)
end

"""
    get_children(sol::PlannerSolution, v::Int) -> Vector{Int}

Returns a vector of vertex indices corresponding to the children of node `v`.
"""
get_children(sol::PlannerSolution, v::Int) = tree_get_children(sol.tree, v)

"""
    get_edge_cost(sol::PlannerSolution, u::Int, v::Int) -> Float

Calculates the cost of the edge from parent `u` to child `v`.
Errors if `u` is not the parent of `v` in the tree.
"""
function get_edge_cost(sol::PlannerSolution, u::Int, v::Int)
    tree_get_parent(sol.tree, v) == u || error("Edge ($u, $v) does not exist in the tree.")
    return sol.costs_to_come[v] - sol.costs_to_come[u]
end

"""
    get_cost_from_parent(sol::PlannerSolution, v::Int) -> Float

A convenience function to get the cost of the edge connecting node `v` to its parent.
"""
function get_cost_from_parent(sol::PlannerSolution, v::Int)
    parent_v = get_parent(sol, v)
    return get_edge_cost(sol, parent_v, v)
end

"""
    calculate_path_length(path::Vector{<:SVector}) -> Float

Calculates the total Euclidean length of a path.
"""
function calculate_path_length(path::AbstractVector{<:AbstractVector{T}}) where {T}
    length(path) < 2 && return zero(T)
    
    len = zero(T)
    for i in eachindex(path)[2:end]
        len += norm(path[i] - path[i-1])
    end
    return len
end

"""
    extract_solution(...)

Finds the best path to the goal region from a completed planner state and
returns a comprehensive PlannerSolution. This function is generic and can be
used by any RRT*-like planner.
"""
function extract_solution(
    state, # Can be RRTStarState or CCRRTStarState
    problem::PlanningProblem, 
    planning_time::T, 
    timer_output,
    first_solution_info, 
    finder_name::String, 
    final_status::Symbol, 
    convergence_history
) where {T}
    
    current_status = final_status

    # Recovery for corrupted state (e.g., timeout during rewire)
    if current_status == :timed_out_corrupted
        @warn "Planner timed out during a critical update. Recovering state..."
        recalculate_all_costs!(state, problem.bvp)
        current_status = :timed_out_recovered
    end

    # Find the best node in the goal region based on its cost-to-come
    best_goal_idx = find_best_goal_node_cost(state, problem.goal)[1] # [1] is the index

    if best_goal_idx != -1
        current_status = (current_status == :timed_out_recovered) ? :success_recovered : :success
    end

    if current_status == :success || current_status == :success_recovered
        final_path, path_indices = backtrack_path(state.tree, state.states, best_goal_idx)
        final_path_length = calculate_path_length(final_path)

        return PlannerSolution(
            current_status, 
            final_path,
            state.costs[best_goal_idx],
            final_path_length,
            state.tree,
            view(state.states, 1:state.node_count),
            path_indices,
            view(state.costs, 1:state.node_count),
            planning_time,
            timer_output,
            finder_name,
            first_solution_info,
            convergence_history
        )
    else # Failed or gracefully timed out without a solution
        return PlannerSolution(
            current_status,
            [state.states[1]], T(Inf), T(Inf),
            state.tree,
            view(state.states, 1:state.node_count), [1],
            view(state.costs, 1:state.node_count),
            planning_time,
            timer_output,
            finder_name,
            first_solution_info,
            convergence_history
        )
    end
end


"""
    backtrack_path(tree, states, end_idx) -> (Vector{SVector}, Vector{Int})

Reconstructs the path by backtracking from a given end node using the PlanningTree.
"""
function backtrack_path(tree::PlanningTree, states::AbstractVector{SVector{N,T}}, end_idx::Int) where {N,T}
    path_indices_rev = [end_idx]
    curr = end_idx
    while curr != 1
        parent = tree_get_parent(tree, curr)
        push!(path_indices_rev, parent)
        curr = parent
    end
    path_indices = reverse(path_indices_rev)
    path = states[path_indices]
    return path, path_indices
end

"""
    find_best_goal_node_cost(state, goal[, nodes_in_goal]) -> (Int, T)

Finds the index and cost of the minimum-cost node within the goal region.
Returns `(-1, Inf)` if no nodes are in the goal. Pass a buffer to reuse the
neighbor query storage across calls.
"""
function find_best_goal_node_cost(state, goal::GoalState, nodes_in_goal::Vector{Int} = Int[])
    empty!(nodes_in_goal)
    find_neighbors_in_range!(
        nodes_in_goal, state.finder, goal.region.c,
        goal.region.r, view(state.states, 1:state.node_count)
    )

    if hasproperty(state, :node_active)
        filter!(idx -> state.node_active[idx], nodes_in_goal)
    end
    isempty(nodes_in_goal) && return -1, eltype(state.costs)(Inf)

    best_idx = argmin(@view state.costs[nodes_in_goal])
    goal_node_idx = nodes_in_goal[best_idx]
    return goal_node_idx, state.costs[goal_node_idx]
end


"""
    recalculate_all_costs!(state, bvp)

Performs a full BFS traversal to recalculate all cost-to-come values.
"""
function recalculate_all_costs!(state, bvp)
    q = [1]
    state.costs[1] = 0.0
    visited = falses(state.node_count)
    visited[1] = true
    
    head = 1
    while head <= length(q)
        u = q[head]
        head += 1
        
        for v in tree_get_children(state.tree, u)
            if !visited[v]
                edge_cost = bvp(state.states[u], state.states[v])
                state.costs[v] = state.costs[u] + edge_cost
                visited[v] = true
                push!(q, v)
            end
        end
    end
end


"""
    evaluate_path_cost(path::AbstractVector{<:SVector}, cost_func::CostFunctional) -> Float

Calculates the total cost of a given path by summing the costs of its individual segments
according to the specified cost functional.

This is a crucial helper for post-hoc analysis, allowing the evaluation of a path generated
by one planner (e.g., optimizing for length) under the cost function of another
(e.g., optimizing for risk).
"""
function evaluate_path_cost(path::AbstractVector{SVector{N,T}}, cost_func::CostFunctional) where {N,T}
    path_length = length(path)
    path_length < 2 && return zero(T)
    
    total_cost = zero(T)
    for i in 2:path_length
        # The cost function is callable: cost_func(x0, xf)
        total_cost += cost_func(path[i-1], path[i])
    end
    return total_cost
end

include("../analysis/timing.jl")

end
