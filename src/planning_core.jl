module PlanningCore

using ..Dynamics
using ..CollisionChecking
using ..Geometry
using ..TimingMacros
using StaticArrays
using Graphs
using TimerOutputs

export PlanningProblem, PlannerSolution, AbstractPlanner, plan!, FirstSolutionInfo

"""
    PlanningProblem{N,T}

A lightweight, immutable container for the complete definition of a motion planning problem.

# Fields
- `start::SVector{N,T}`: The starting state of the robot.
- `goal::GoalState{N,T}`: The goal region.
- `workspace::AxisAlignedBox{N,T}`: The boundaries of the planning environment.
- `checker::CollisionChecker`: The collision checker with all obstacles.
- `bvp::SteeringBVP`: The steering definition (dynamics, cost, constraints).
"""
#Trying to make everything parametric so that there is no dynamic dispatch
struct PlanningProblem{
    N, T,
    GS<:GoalState{N,T}, 
    WS<:AxisAlignedBox{N,T}, 
    CC<:AbstractCollisionChecker, 
    BVP<:SteeringBVP
}
    start::SVector{N,T}
    goal::GS
    workspace::WS
    checker::CC
    bvp::BVP

end


struct FirstSolutionInfo{N, T, V_path <: AbstractVector{SVector{N,T}}}
    path::V_path
    cost::T
    euclidean_length::T
    time_found::T
    node_count_at_discovery::Int
end


"""
    PlannerSolution{N,T}

A comprehensive, type-stable container for all results from a planning query.

# Fields
- `status::Symbol`: `:success` or `:failed`.
- `path::Vector{SVector{N,T}}`: The final sequence of states from start to goal.
- `cost::T`: The total cost of the final path.
- `graph::SimpleDiGraph`: The entire search graph. Use `Graphs.jl` functions
  like `inneighbors(g, v)` (to get parent) and `outneighbors(g, v)` (to get children).
- `states::Vector{SVector{N,T}}`: A vector where `states[i]` is the state
  corresponding to vertex `i` in the `graph`.
- `path_indices::Vector{Int}`: The sequence of vertex indices forming the final path.
- `costs_to_come::Vector{T}`: `costs_to_come[i]` is the cost from the start to vertex `i`.
- `planning_time::Float64`: The total time taken by the `plan!` call in seconds.
"""
struct PlannerSolution{
    N, T, TO,
    V_path <: AbstractVector{SVector{N,T}},
    V_states <: AbstractVector{SVector{N,T}},
    V_indices <: AbstractVector{Int},
    V_costs <: AbstractVector{T},
    FSI <: Union{Nothing, FirstSolutionInfo{N,T}},
    CH <: AbstractVector{Tuple{Int, T, T}}
}
    status::Symbol
    path::V_path
    cost::T
    euclidean_length::T
    graph::SimpleDiGraph
    states::V_states
    path_indices::V_indices
    costs_to_come::V_costs
    planning_time::T
    time_sections::TO
    finder_name::String
    first_solution_info::FSI
    convergence_history::CH
end


"Abstract supertype for all motion planning algorithms."
abstract type AbstractPlanner end

"""
    plan!(planner::AbstractPlanner, problem::PlanningProblem, finder_factory)

The main entry point for running a motion planner. This function must be implemented
by every concrete subtype of `AbstractPlanner`.

# Arguments
- `planner`: An instance of an `AbstractPlanner` subtype (e.g., `RRTStar`).
- `problem`: The `PlanningProblem` to be solved.
- `finder_factory`: A function that creates a `NeighborFinder`, e.g., `make_kdtree_finder`.
"""
function plan! end

end 