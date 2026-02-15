"""
Defines the `AbstractSampler` interface and a collection of concrete sampling 
strategies for RRT-based planners.
"""
module SamplingUtils

using ..Dynamics
using ..CollisionChecking
using ..PlanningCore
using ..RiskCostsDefinitions
using ..NeighborFinders
using ..Geometry
using StaticArrays
using LinearAlgebra
# NOTE: Previously used Graphs.jl (outneighbors) to check leaf status.
# Now uses tree_is_leaf from PlanningCore.
using Distributions: MvNormal, pdf
using DataStructures


export AbstractSampler, UniformSampler, DispersedSampler, RiskPotentialSampler, FrontierSampler, MahalanobisFrontierSampler, HybridSampler
export sample
export on_node_added!, on_planner_init!

# --- Abstract Sampler Type ---

"""
    abstract type AbstractSampler end

An abstract supertype for all sampling strategies used by the planner. Each sampler
must have a `goal_bias` field and implement the `_sample_internal` method.
"""
abstract type AbstractSampler end

"""
    sample(s::AbstractSampler, state, problem) -> SVector

The main sampling function called by the planner.

This function provides a unified interface for all samplers. It first performs a
probabilistic check to sample the goal region directly, based on the `goal_bias`
parameter of the specific sampler `s`. If the goal is not sampled, it dispatches
to the internal, strategy-specific sampling logic implemented by `_sample_internal`.

# Arguments
- `s::AbstractSampler`: The concrete sampler instance to use.
- `state`: The current state of the planner (e.g., `RRTStarState`).
- `problem::PlanningProblem`: The definition of the planning problem.

# Returns
- A collision-free `SVector` representing the new sample.
"""
function sample(s::AbstractSampler, state, problem::PlanningProblem)
    if rand() < s.goal_bias
        return rand(problem.goal)
    else
        return _sample_internal(s, state, problem)
    end
end

"""
    _sample_internal(s::AbstractSampler, state, problem) -> SVector

An internal function that implements the specific logic for each sampler. This
function is called by the main `sample` function after the goal-biasing check
has failed.
"""
function _sample_internal end


# --- Concrete Sampler Implementations ---

"""
    UniformSampler(; goal_bias=0.05)

The most basic sampling strategy. It generates samples uniformly from the
entire free workspace.

**Strategy:** Purely random exploration.
**Purpose:** Serves as a simple baseline. Effective in open spaces with few obstacles
but can be inefficient in complex or cluttered environments.
"""
struct UniformSampler <: AbstractSampler
    goal_bias::Float64
end
UniformSampler(; goal_bias=0.05) = UniformSampler(goal_bias)

function _sample_internal(s::UniformSampler, state, problem::PlanningProblem)
    return rand_free_state(problem.checker, problem.workspace)
end

"""
    DispersedSampler(; k=10, goal_bias=0.05)

An exploration-focused sampler that promotes coverage of the state space.

**Strategy:** Generates `k` uniform candidate samples and returns the one that is
farthest (in Euclidean distance) from any existing node in the tree.
**Purpose:** To actively explore large, unvisited regions and avoid clustering of
samples. This can lead to finding solutions in sparse environments more quickly. Bad in environments with scarce visibility and a lot of obstacles. Also I think it interacts badly with our cost.
**Trade-off:** Incurs a higher computational cost than uniform sampling because it
requires `k` nearest-neighbor searches per sample. This cost grows as the tree size increases.
"""
struct DispersedSampler <: AbstractSampler
    k::Int
    goal_bias::Float64
end
DispersedSampler(; k=10, goal_bias=0.05) = DispersedSampler(k, goal_bias)

function _sample_internal(s::DispersedSampler, state, problem::PlanningProblem)
    s.k == 1 && return rand_free_state(problem.checker, problem.workspace)

    best_sample = rand_free_state(problem.checker, problem.workspace)
    states_view = view(state.states, 1:state.node_count)
    _, max_dist = find_nearest_neighbor(state.finder, best_sample, states_view)

    for _ in 2:s.k
        candidate_sample = rand_free_state(problem.checker, problem.workspace)
        _, dist = find_nearest_neighbor(state.finder, candidate_sample, states_view)
        if dist > max_dist
            max_dist = dist
            best_sample = candidate_sample
        end
    end
    return best_sample
end


"""
    RiskDispersedSampler(; k=3, goal_bias=0.05)

An exploration-focused sampler that promotes coverage of safe regions.

**Strategy:** Generates `k` uniform candidate samples and returns the one that is
farthest from any uncertain obstacle, measured by the Mahalanobis distance. This
actively pushes samples towards the center of safe regions, avoiding the boundaries
of uncertainty ellipses.
"""
struct RiskDispersedSampler <: AbstractSampler
    k::Int
    goal_bias::Float64
end
RiskDispersedSampler(; k=3, goal_bias=0.05) = RiskDispersedSampler(k, goal_bias)

# TODO if we keep this sampler unmodified and we implement cauchy then it is going to break
function _min_mahalanobis_dist_sq(sample::SVector, obstacles::Vector{<:UncertainObstacle})
    min_dist_sq = Inf
    for obs in obstacles
        d = sample - obs.mean
        dist_sq = d' * get_inv_shape_matrix(obs) * d
        min_dist_sq = min(min_dist_sq, dist_sq)
    end
    return min_dist_sq
end


function _sample_internal(s::RiskDispersedSampler, state, problem::PlanningProblem)
    # This sampler is only meaningful if there are uncertain obstacles
    uncertain_obstacles = problem.bvp.cost isa RiskCosts ? problem.bvp.cost.obstacles : []
    if isempty(uncertain_obstacles)
        # Fallback to uniform sampling if no risk information is available
        return rand_free_state(problem.checker, problem.workspace)
    end

    best_sample = rand_free_state(problem.checker, problem.workspace)
    max_min_dist_sq = _min_mahalanobis_dist_sq(best_sample, uncertain_obstacles)

    for _ in 2:s.k
        candidate_sample = rand_free_state(problem.checker, problem.workspace)
        dist_sq = _min_mahalanobis_dist_sq(candidate_sample, uncertain_obstacles)
        if dist_sq > max_min_dist_sq
            max_min_dist_sq = dist_sq
            best_sample = candidate_sample
        end
    end
    return best_sample
end


"""
    FrontierSampler(; heuristic=eucl_heur, ...)

An exploitation-focused sampler that biases the search towards promising regions
by sampling around the leaf node with the minimum heuristic cost.

# Fields
- `heuristic::Function`: A function `h(node_idx, state, problem)` that returns a numeric cost for a given node. The sampler will focus on the node with the minimum cost.
- `radius_factor::Float64`: Multiplier for `problem.bvp.constraints.b` to determine the local sampling radius around a frontier node.
- `goal_bias::Float64`: The probability of sampling the goal region directly.
- `p_global::Float64`: The probability of drawing a global, uniform sample instead of sampling from the frontier. This helps the planner escape local minima and ensures continued exploration.
- `pq::PriorityQueue`: The internal priority queue that stores `node_idx => heuristic_cost` for efficient retrieval of the best frontier node.
"""
struct FrontierSampler{H <: Function,T} <: AbstractSampler
    heuristic::H
    radius_factor::T
    goal_bias::T
    p_global::T
    pq::PriorityQueue{Int, T} 
end

"""
    eucl_heur(node_idx, state, problem; λ=1.5)

The default heuristic for the FrontierSampler. It computes a weighted sum of the
cost-to-come (`g(n)`) and a Euclidean distance heuristic for the cost-to-go (`h(n)`).
`f(n) = g(n) + λ * h(n)`.
"""
function eucl_heur(node_idx, state, problem; λ=1.5)
    cost_to_come = state.costs[node_idx]
    cost_to_go_est = norm(state.states[node_idx] - problem.goal.region.c)
    return cost_to_come + λ * cost_to_go_est
end

# Outer constructor with defaults
function FrontierSampler(;
    heuristic::H = eucl_heur,
    radius_factor=5.0,
    goal_bias=0.05,
    p_global=0.5
) where {H <: Function}
    return FrontierSampler(heuristic, radius_factor, goal_bias, p_global, PriorityQueue{Int, Float64}())
end


# We need ways for the main planner to notify the sampler of changes.

"""
    on_planner_init!(sampler::AbstractSampler, state, problem)

A hook called once at the beginning of the `plan!` function, after the planner
state has been initialized. Useful for stateful samplers to reset or initialize
their internal data structures (e.g., a priority queue).
"""
function on_planner_init!(s::FrontierSampler, state, problem)
    empty!(s.pq)
    h_cost = s.heuristic(1, state, problem)
    enqueue!(s.pq, 1 => h_cost)
end

"""
    on_node_added!(sampler::AbstractSampler, new_idx, parent_idx, state, problem)

A hook called every time a new node is successfully added to the RRT* tree.
Allows stateful samplers to update their internal state based on the tree's growth.
"""
function on_node_added!(s::FrontierSampler, new_idx, parent_idx, state, problem)
    h_cost = s.heuristic(new_idx, state, problem)
    enqueue!(s.pq, new_idx => h_cost)
    # The parent might be stale now, but we handle that lazily.
end

# Add default no-op versions for other samplers
on_planner_init!(s::AbstractSampler, state, problem) = nothing
on_node_added!(s::AbstractSampler, new_idx, parent_idx, state, problem) = nothing


# Modify _sample_internal to use this new structure
function _sample_internal(s::FrontierSampler, state, problem::PlanningProblem)

    if rand() < s.p_global
        return rand_free_state(problem.checker, problem.workspace)
    end

    best_node_idx = -1
    # Lazy dequeue: find the best valid leaf in the PQ
    while !isempty(s.pq)
        candidate_idx = peek(s.pq)[1] # Look at the best one
        # If it's still a leaf, use it. Otherwise, discard from PQ.
        if tree_is_leaf(state.tree, candidate_idx)
            best_node_idx = candidate_idx
            break
        else
            dequeue!(s.pq) # Remove stale entry
        end
    end
    best_node_idx == -1 && return rand_free_state(problem.checker, problem.workspace)
    
    best_node_state = state.states[best_node_idx]
    
    # Sample in a ball around the most promising node
    sampling_radius = s.radius_factor * problem.bvp.constraints.b
    sampling_ball = Ball(best_node_state, sampling_radius)

    # Try a few times to find a valid sample in the local region
    for _ in 1:10
        x = rand(sampling_ball)
        if is_free_state(problem.checker, x) && (x in problem.workspace)
            return x
        end
    end
    # Fallback to uniform if local sampling repeatedly fails
    return rand_free_state(problem.checker, problem.workspace)
end

    
"""
    MahalanobisFrontierSampler(; λ_dist=1.0, λ_risk=2.0, ...)

A constructor function that returns a `FrontierSampler` pre-configured with a
specialized, risk-aware heuristic.

The heuristic it creates balances three factors:
1.  Cost-to-come (`g(n)`).
2.  Euclidean distance to the goal (`h_dist`).
3.  A risk penalty inversely proportional to the Mahalanobis distance to the nearest uncertain obstacle (`h_risk`).

This guides the sampler to exploit frontiers that are not only close to the goal
but are also in demonstrably safer regions.
"""
function MahalanobisFrontierSampler(; λ_dist=1.0, λ_risk=2.0, radius_factor=5.0, goal_bias=0.05)
    
    # This is a closure: it captures the variables λ_dist, λ_risk
    function mahalanobis_heuristic(node_idx, state, problem)
        node_state = state.states[node_idx]
        cost_to_come = state.costs[node_idx]
        
        h_dist = norm(node_state - problem.goal.region.c)

        h_risk = 0.0
        uncertain_obstacles = problem.bvp.cost isa RiskCosts ? problem.bvp.cost.obstacles : []
        if !isempty(uncertain_obstacles)
            min_dist_sq = minimum(obs -> obsquadratic(obs, node_state), uncertain_obstacles)
            h_risk = 1.0 / (sqrt(min_dist_sq) + 1e-6)
        end
        
        return cost_to_come + λ_dist * h_dist + λ_risk * h_risk
    end

    # Return a configured instance of the generic FrontierSampler
    return FrontierSampler(
        heuristic=mahalanobis_heuristic,
        radius_factor=radius_factor,
        goal_bias=goal_bias
    )
end

function obsquadratic(obs,state) 
    d = state - obs.mean
    return d' * get_inv_shape_matrix(obs) * d
end

end