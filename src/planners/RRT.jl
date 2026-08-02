module RRTPlanner

using StaticArrays
# NOTE: Previously used Graphs.jl (SimpleDiGraph) for the search tree.
# Now uses PlanningTree from PlanningCore — a flat parent/children vector pair
# with lower allocation overhead and simpler mutation semantics.
using NearestNeighbors
using LinearAlgebra
using TimerOutputs
using TimerOutputs: TimerOutput
using Infiltrator
using ..Dynamics
using ..CollisionChecking
using ..RiskCostsDefinitions
using ..PlanningCore
using ..NeighborFinders
using ..RiskComputation
using ..SamplingUtils
using ..SolutionUtils
using ..TimingMacros

export RRTStar, constant_radius_fn, shrinking_radius_fn, linear_decay_fn, exponential_decay_fn, RRTStarState

# BIG TODO: OMPL-style RRT* focusing/tuning points that are also applicable here:
# - Paper reference: https://arxiv.org/abs/1105.1186
# - OMPL reference: https://ompl.kavrakilab.org/classompl_1_1geometric_1_1RRTstar.html
# - Add true k-nearest rewiring. OMPL defaults to k-nearest; the current
#   `max_neighbors` cap after a radius query is not equivalent.
# - Add delayed collision checking when choosing parents: sort candidate parents
#   by total estimated cost and collision-check in that order until one works.
# - Add Euclidean informed sampling after the first solution, with rejection/global
#   fallback for non-Euclidean or RD/risk objectives lacking admissible bounds.
# - Add tree pruning after sufficient solution improvement, preserving descendants
#   that could still improve through future rewiring.
# - Add sample rejection and new-state rejection using admissible `g_hat + h_hat`
#   estimates, keeping zero heuristics for objectives where Euclidean distance is
#   not admissible.
# - Add pruned-measure radius updates for Euclidean path length and ordered
#   sampling batches for focused search.
# - Add approximate solution tracking, matching OMPL's ability to report closest
#   progress when no exact goal-reaching path is found.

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

# Internal mutable state for a running planner instance.
# Uses PlanningTree instead of SimpleDiGraph for lower overhead (see planning_core.jl).
mutable struct RRTStarState{N, T, F <: NeighborFinder{N, T}}
    tree::PlanningTree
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
- `finder_factory`: A function that creates a `NeighborFinder`. This allows the user to select the spatial data structure at runtime. Examples: `make_kdtree_finder`, `make_ntree_finder`.
"""

function PlanningCore.plan!(
    planner::RRTStar,
    problem::PlanningProblem{N,T,GS,WS,CC,BVP},
    finder_factory = make_ntree_finder;
    instrument::Union{Bool, TimerOutput} = false
) where {N,T,GS,WS,CC,BVP}

    # 1. Timer Setup Logic
    to = if instrument isa TimerOutput
        instrument
    elseif instrument === true
        TimerOutput()
    else
        nothing
    end

    start_time = time()
    first_solution_info_ref = Ref{Union{Nothing, FirstSolutionInfo{N,T,Vector{SVector{N,T}}}}}(nothing)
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
    # PlanningTree replaces SimpleDiGraph: flat parent/children vectors with O(1) rewire.
    tree = PlanningTree(max_nodes)

    state = RRTStarState(
        tree,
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

    convergence_history = Tuple{Int, Float64, T}[]
    samples_generated = 0

    # --- Pre-allocate a buffer for neighbor searches ---
    # This vector will be reused in every iteration, regardless of the finder type.
    candidate_indices_buffer = Int[]
    sizehint!(candidate_indices_buffer, 100)
    edge_cost_cache = EdgeCostCache{T}(max_nodes)  # array-backed cache, no Dict
    qbuf = Int[]
    sizehint!(qbuf, 256)   # guess; grows if needed

    # --- Main Loop ---
    @maybe_timeit to "Main Loop" for i in 1:planner.n_samples

        # Check timeout every 64 iterations to reduce time() syscall overhead
        if (i & 63) == 0 && (time() - start_time) > planner.max_time
            final_status = :timed_out_graceful
            break
        end
        samples_generated = i

        euclidean_search_radius = planner.radius_computer(planner.search_radius_factor, planner.n_samples, i, N)


        # 1. Sample
        @maybe_timeit to "Sample" x_rand = sample(planner.sampler,state,problem)

        # 2. Find nearest node in the tree
        @maybe_timeit to "Find Nearest" nearest_idx, nearest_dist = find_nearest_neighbor(state.finder, x_rand, view(state.states, 1:state.node_count))
        # Handle case where tree is empty or nn fails
        nearest_idx == -1 && continue
        x_nearest = state.states[nearest_idx]

        # 3. Steer towards the random sample
        @maybe_timeit to "Steer" x_new, _ = steer_towards(bvp, x_nearest, x_rand, steering_dist, risk_radius, to)
        # Skip if steer produced no meaningful movement (squared norm avoids sqrt)
        sum(abs2, x_new - x_nearest) < 1.0e-12 && continue

        # 4. Check for collision on the new edge
        @maybe_timeit to "Collision Check" free = is_free_motion(problem.checker, x_nearest, x_new)

        if free

            reset!(edge_cost_cache)
            # Find candidate neighbors
            @maybe_timeit to "Find Neighbors in Range" find_neighbors_in_range!(
                candidate_indices_buffer,
                state.finder,
                x_new,
                euclidean_search_radius,
                view(state.states, 1:state.node_count) # Pass states for N-tree
            )

            if planner.max_neighbors > 0 && length(candidate_indices_buffer) > planner.max_neighbors
                # Partial sort: O(n) instead of O(n log n) for selecting k nearest
                # Uses squared distance since we only need relative ordering
                partialsort!(candidate_indices_buffer, 1:planner.max_neighbors, by=idx -> sum(abs2, state.states[idx] - x_new))
                resize!(candidate_indices_buffer, planner.max_neighbors)
            end

            # --- Choose Parent (Connect Step) ---
            @maybe_timeit to "Best Parent" parent_idx, min_cost_to_new = choose_best_parent(
                state, x_new, nearest_idx, candidate_indices_buffer,
                problem.bvp, problem.checker, edge_cost_cache, to
            )
            new_idx = add_node!(state, x_new, parent_idx, min_cost_to_new)

            # Updates sampler if it uses something like a frontier
            on_node_added!(planner.sampler, new_idx, parent_idx, state, problem)

            if !first_solution_found && (x_new in problem.goal)
                # Save first solution to benchmark these
                first_path, _ = backtrack_path(state.tree, state.states, new_idx)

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
                    push!(convergence_history, (i, fsi.time_found, fsi.cost))
                end
            end

            @maybe_timeit to "Rewire" rewire_status = rewire_neighbors!(
                state, planner, new_idx, candidate_indices_buffer,
                parent_idx, problem.bvp, problem.checker, start_time, planner.max_time, edge_cost_cache, qbuf, to
            )

            if rewire_status != :ok
                final_status = rewire_status   # Either graceful or corrupted
                break
            end
        end

        if planner.convergence_log_frequency > 0 && i % planner.convergence_log_frequency == 0
            _, current_best_cost = find_best_goal_node_cost(state, problem.goal)

            # Log only if a solution exists and it's better than the last logged cost
            if isfinite(current_best_cost) && (isempty(convergence_history) || current_best_cost < convergence_history[end][3])
                push!(convergence_history, (i, time() - start_time, current_best_cost))
            end
        end

    end

    planning_time = time() - start_time

    # --- FINAL LOG: Ensure the final best cost is recorded ---
    if planner.convergence_log_frequency > 0
        _, final_best_cost = find_best_goal_node_cost(state, problem.goal)
        if isfinite(final_best_cost)
            push!(convergence_history, (samples_generated, planning_time, final_best_cost))
        end
    end

    # If passed externally, keep it alive for the caller.
    if instrument === true
        disable_timer!(to)
    end

    return extract_solution(state, problem, planning_time, to, first_solution_info_ref[], finder_name, final_status, convergence_history)
end

"""
	add_node!(state, new_state, parent_idx, cost_to_come) -> new_idx

Add a new node to the tree as a child of `parent_idx`, store its state and cost,
and update the spatial finder.
"""
function add_node!(state::RRTStarState, new_state, parent_idx, cost_to_come)
    # Add to PlanningTree (sets parent, appends to parent's children list)
    new_idx = tree_add_node!(state.tree, parent_idx)
    state.node_count = state.tree.node_count

    state.states[new_idx] = new_state
    state.costs[new_idx] = cost_to_come

    # Update the spatial finder. This mutates N-tree or rebuilds KDTree/BruteTree.
    state.finder = update_finder!(state.finder, new_state, new_idx, state.states)

    return new_idx
end

function choose_best_parent(state, x_new, nearest_idx, candidates, bvp, checker, edge_cost_cache::EdgeCostCache{T}, to::Union{Nothing,TimerOutput}) where {T}
    parent_idx = nearest_idx

    @maybe_timeit to "Steer: Cost Eval" cost_nearest_edge = bvp(state.states[nearest_idx], x_new)


    min_cost_to_new = state.costs[nearest_idx] + cost_nearest_edge

    # Cache it (symmetry)
    # TODO this is true only if we have an holonomic Dynamics
    # But whatever this is ok in the paper
    setcost!(edge_cost_cache, nearest_idx, cost_nearest_edge)

    for idx in candidates
        # If the neighbor's cost-to-come is already worse than the best total cost found so far,
        # even a zero-cost edge wouldn't make it the best parent. Skip the BVP.
        if state.costs[idx] >= min_cost_to_new
            continue
        end

        @maybe_timeit to "Collision Check" free = is_free_motion(checker, state.states[idx], x_new)

        if !free
            continue
        end

        @maybe_timeit to "Steer: Cost Eval" cost_from_neighbor = bvp(state.states[idx], x_new)

        # STORE IN CACHE
        setcost!(edge_cost_cache, idx, cost_from_neighbor)

        if (state.costs[idx] + cost_from_neighbor < min_cost_to_new)
            min_cost_to_new = state.costs[idx] + cost_from_neighbor
            parent_idx = idx
        end

    end
    return parent_idx, min_cost_to_new
end

function rewire_neighbors!(state::RRTStarState, planner::RRTStar, new_idx, candidates, parent_idx, bvp, checker, start_time::T, max_time::T, edge_cost_cache::EdgeCostCache{T}, qbuf::Vector{Int}, to::Union{Nothing,TimerOutput}) where {T}
    x_new = state.states[new_idx]

    # Single timeout check at the top of the rewire phase
    if (time() - start_time) > max_time
        return :timed_out_graceful
    end

    for idx in candidates
        if idx == parent_idx
            continue
        end

        # Cost-based pruning: if new_idx's cost is already >= idx's cost,
        # then no edge from new_idx to idx can improve idx (costs are non-negative).
        if state.costs[new_idx] >= state.costs[idx]
            continue
        end

        # Check cache for pre-computed edge cost
        if hascost(edge_cost_cache, idx)
            cost_through_new = cost(edge_cost_cache, idx)
        else
            @maybe_timeit to "Collision Check" free = is_free_motion(checker, x_new, state.states[idx])
            if !free
                continue
            end
            @maybe_timeit to "Steer: Cost Eval" cost_through_new = bvp(x_new, state.states[idx])
            setcost!(edge_cost_cache, idx, cost_through_new)
        end

        @maybe_timeit to "Graph Update" if (state.costs[new_idx] + cost_through_new < state.costs[idx])
            # Rewire: change idx's parent from old_parent to new_idx.
            # tree_rewire! uses swap-remove (O(1)) on the old parent's children list.
            tree_rewire!(state.tree, idx, new_idx)

            # --- Start Cost Propagation from this rewired node ---
            new_cost_for_idx = state.costs[new_idx] + cost_through_new
            cost_difference = state.costs[idx] - new_cost_for_idx
            state.costs[idx] = new_cost_for_idx

            # BFS traversal to propagate cost reduction to all descendants
            if planner.propagate_cost
                empty!(qbuf)
                push!(qbuf, idx)
                front = 1
                while front <= length(qbuf)
                    if (time() - start_time) > max_time
                        return :timed_out_corrupted
                    end
                    curr_node = qbuf[front]; front += 1

                    # Direct access to children vector (no allocation, unlike outneighbors)
                    @inbounds for child in tree_get_children(state.tree, curr_node)
                        state.costs[child] -= cost_difference
                        push!(qbuf, child)
                    end
                end
            end
        end
    end
    return :ok
end


end
