"RRT*: one sample at a time, connected to its best parent, then used to improve its neighbours."
module RRTPlanner

using LinearAlgebra
using StaticArrays
using TimerOutputs
using ..CollisionChecking
using ..Dynamics
using ..EdgeCaches
using ..NeighborFinders
using ..PlanningCore
using ..PlanningCore: would_create_cycle, rewire_with_costs!
using ..RadiusSchedules
using ..RiskCostsDefinitions
using ..SamplingUtils
using ..SearchRuns
using ..SolutionUtils
using ..Steering
using ..TimingMacros

export RRTStar, RRTStarState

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
mutable struct RRTStarState{N, T, F <: NeighborFinder{N, T}}
    tree::PlanningTree
    states::Vector{SVector{N, T}}
    costs::Vector{T} # Cost-to-come for each node
    finder::F
    node_count::Int
end

function RRTStarState(problem::PlanningProblem{N, T}, max_nodes::Int, finder_factory) where {N, T}
	states = Vector{SVector{N, T}}(undef, max_nodes)
	states[1] = problem.start
	costs = Vector{T}(undef, max_nodes)
	costs[1] = zero(T)
	finder = finder_factory(view(states, 1:1), problem.workspace)
	return RRTStarState(PlanningTree(max_nodes), states, costs, finder, 1)
end

"""
	add_node!(state, new_state, parent_idx, cost_to_come) -> new_idx

Add a node to the tree as a child of `parent_idx`, with its state and cost, and tell the spatial finder.
"""
function add_node!(state::RRTStarState, new_state, parent_idx, cost_to_come)
	new_idx = tree_add_node!(state.tree, parent_idx)
	state.node_count = state.tree.node_count
	state.states[new_idx] = new_state
	state.costs[new_idx] = cost_to_come
	state.finder = update_finder!(state.finder, new_state, new_idx, state.states)
	return new_idx
end

include("rrt/connections.jl")

# --- Search ---

"One run of RRT*, with the buffers that its iterations share."
struct RRTStarSearch{P <: RRTStar, PR <: PlanningProblem, S <: RRTStarState, E <: EdgeEvaluator, R <: SolutionRecorder, TO}
	planner::P
	problem::PR
	state::S
	edges::E
	budget::SearchBudget
	recorder::R
	neighbors::Vector{Int}
	changed::Vector{Int} # nodes whose cost the last rewiring changed
	timer::TO
end

"""
    plan!(planner::RRTStar, problem, finder_factory = make_growing_kdtree_finder; instrument = false)

Run RRT*. `finder_factory` creates the spatial data structure, for instance `make_ntree_finder`. `instrument` is `true`
or a `TimerOutput` to time the phases, and `:kernels` to time the edge costs and collision checks too, which is slow.
"""
function PlanningCore.plan!(planner::RRTStar, problem::PlanningProblem{N, T}, finder_factory = make_growing_kdtree_finder; instrument::Instrument = false) where {N, T}
	timers = planner_timers(instrument)
	timer = timers.phases
	budget = SearchBudget(planner.max_time)
	max_nodes = planner.n_samples + 1
	state = RRTStarState(problem, max_nodes, finder_factory)
	finder_name = string(nameof(typeof(state.finder)))
	recorder = SolutionRecorder(problem, budget, planner.convergence_log_frequency)
	edges = EdgeEvaluator(problem.bvp, problem.checker, EdgeCostCache{T}(max_nodes), timers.kernels)
	on_planner_init!(planner.sampler, state, problem)
	search = RRTStarSearch(planner, problem, state, edges, budget, recorder, Int[], Int[], timer)
	status, samples = @maybe_timeit timer "Main Loop" grow_tree!(search)
	return conclude(state, problem, recorder, status, samples; timer, instrument, finder_name)
end

"Draw all samples, or stop when the time is over. Returns the status and the number of samples drawn."
function grow_tree!(search::RRTStarSearch{<:Any, <:PlanningProblem{N}}) where {N}
	(; planner, problem, state, budget, recorder) = search
	for i in 1:planner.n_samples
		# every 64 iterations, to keep system calls rare
		(i & 63) == 0 && exhausted(budget) && return :timed_out_graceful, i - 1
		radius = planner.radius_computer(planner.search_radius_factor, planner.n_samples, i, N)
		outcome = extend_tree!(search, radius, i)
		outcome == :skipped && continue
		outcome == :ok || return outcome, i
		if recorder.log_frequency > 0 && i % recorder.log_frequency == 0
			record_improvement!(recorder, i, find_best_goal_node_cost(state, problem.goal, search.neighbors)[2])
		end
	end
	return :failed, planner.n_samples
end

"One iteration: sample, steer, connect, rewire. Returns `:ok`, `:skipped` if there was no step to take, or a timeout."
function extend_tree!(search::RRTStarSearch, radius, samples::Int)
	(; planner, problem, state, edges, timer) = search
	@maybe_timeit timer "Sample" x_rand = sample(planner.sampler, state, problem)
	@maybe_timeit timer "Find Nearest" nearest_idx, _ = find_nearest_neighbor(state.finder, x_rand, view(state.states, 1:state.node_count))
	nearest_idx == -1 && return :skipped
	x_nearest = state.states[nearest_idx]

	@maybe_timeit timer "Steer" x_new, _ = steer_towards(problem.bvp, x_nearest, x_rand, problem.bvp.constraints.b, planner.steer_threshold, edges.timer)
	sum(abs2, x_new - x_nearest) < 1.0e-12 && return :skipped
	(@maybe_timeit timer "Collision Check" is_free_motion(edges.checker, x_nearest, x_new)) || return :ok

	find_candidates!(search, x_new, radius)
	reset!(edges.cache)
	@maybe_timeit timer "Best Parent" parent_idx, cost_to_new = choose_best_parent(state, x_new, nearest_idx, search.neighbors, edges)
	new_idx = add_node!(state, x_new, parent_idx, cost_to_new)
	on_node_added!(planner.sampler, new_idx, parent_idx, state, problem)
	record_first!(search.recorder, state, problem.goal, new_idx, samples)
	return @maybe_timeit timer "Rewire" rewire_neighbors!(state, planner, new_idx, search.neighbors, parent_idx, edges, search.budget, search.changed)
end

"Nodes within `radius` of a new state, or the nearest `max_neighbors` of them."
function find_candidates!(search::RRTStarSearch, x_new, radius)
	(; planner, state, neighbors, timer) = search
	@maybe_timeit timer "Find Neighbors in Range" find_neighbors_in_range!(neighbors, state.finder, x_new, radius, view(state.states, 1:state.node_count))
	if planner.max_neighbors > 0 && length(neighbors) > planner.max_neighbors
		partialsort!(neighbors, 1:planner.max_neighbors; by = idx -> sum(abs2, state.states[idx] - x_new))
		resize!(neighbors, planner.max_neighbors)
	end
	return neighbors
end

end # module RRTPlanner
