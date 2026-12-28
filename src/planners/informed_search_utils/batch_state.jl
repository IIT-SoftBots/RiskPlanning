mutable struct BatchInformedSearchState{N,T,F<:NeighborFinder{N,T}}
	tree::PlanningTree
	states::Vector{SVector{N,T}}
	costs::Vector{T}
	finder::F
	node_count::Int
	node_active::Vector{Bool}
	samples::Vector{SVector{N,T}}
	sample_active::Vector{Bool}
end

struct BatchEdge
	parent::Int
	target::Int
	target_is_tree::Bool
end

struct BatchCandidate{T}
	distance_squared::T
	priority::T
	edge::BatchEdge
end

function make_batch_state(
	problem::PlanningProblem{N,T},
	max_nodes::Int,
	finder_factory,
) where {N,T}
	states = Vector{SVector{N,T}}(undef, max_nodes)
	states[1] = problem.start
	costs = Vector{T}(undef, max_nodes)
	costs[1] = zero(T)
	node_active = fill(false, max_nodes)
	node_active[1] = true
	tree = PlanningTree(max_nodes)
	finder = finder_factory(view(states, 1:1), problem.workspace)
	state = BatchInformedSearchState(
		tree,
		states,
		costs,
		finder,
		1,
		node_active,
		SVector{N,T}[],
		Bool[],
	)
	return state, string(nameof(typeof(finder)))
end

function add_batch_node!(state::BatchInformedSearchState, new_state, parent_idx::Int, cost_to_come)
	new_idx = tree_add_node!(state.tree, parent_idx)
	state.node_count = state.tree.node_count
	state.states[new_idx] = new_state
	state.costs[new_idx] = cost_to_come
	state.node_active[new_idx] = true
	state.finder = update_finder!(state.finder, new_state, new_idx, state.states)
	return new_idx
end

function rewire_batch_node!(
	state::BatchInformedSearchState,
	node_idx::Int,
	new_parent_idx::Int,
	new_cost,
	propagate_cost::Bool,
	qbuf::Vector{Int},
)
	rewire_with_costs!(state.tree, state.costs, node_idx, new_parent_idx, new_cost, propagate_cost, qbuf)
	return nothing
end
