# --- Lightweight Tree Data Structure ---
# Replaces Graphs.jl SimpleDiGraph for the RRT* search tree.
# A rooted tree where each node has exactly one parent (except the root)
# and zero or more children. Stores parent and children indices in flat vectors,
# avoiding the overhead of SimpleDiGraph's dual adjacency lists.
# TODO maybe think if this is the best strategy long term

"""
	PlanningTree

A mutable, pre-allocated rooted tree for RRT*-like planners.

Nodes are identified by integer indices `1:node_count`. Node 1 is always the root.
- `parents[i]`:   parent index of node `i`; `0` for the root.
- `children[i]`:  vector of child indices of node `i`.
- `node_count`:   number of nodes currently in the tree.
"""
mutable struct PlanningTree
	parents::Vector{Int}
	children::Vector{Vector{Int}}
	node_count::Int
end

"""
	PlanningTree(max_nodes::Int)

Pre-allocate a tree with capacity for `max_nodes`. The root (node 1) is created
automatically with `parent = 0` and an empty children list.
"""
function PlanningTree(max_nodes::Int)
	parents = Vector{Int}(undef, max_nodes)
	parents[1] = 0  # root has no parent
	children = [Int[] for _ in 1:max_nodes]
	return PlanningTree(parents, children, 1)
end

"""
	tree_add_node!(tree, parent_idx) -> new_idx

Append a new node as a child of `parent_idx`. Returns the index of the new node.
"""
@inline function tree_add_node!(tree::PlanningTree, parent_idx::Int)
	tree.node_count += 1
	idx = tree.node_count
	tree.parents[idx] = parent_idx
	push!(tree.children[parent_idx], idx)
	return idx
end

"""
	tree_rewire!(tree, node_idx, new_parent_idx)

Change the parent of `node_idx` from its current parent to `new_parent_idx`.
Searches the old parent's children list, then removes the child by swapping
it with the last entry. Child order is unspecified.
"""
function tree_rewire!(tree::PlanningTree, node_idx::Int, new_parent_idx::Int)
	old_parent = tree.parents[node_idx]

	# Locate the child before removing it by swap.
	ch = tree.children[old_parent]
	i = findfirst(==(node_idx), ch)
	if i !== nothing
		# Swap with last element and pop — avoids shifting
		ch[i] = ch[end]
		pop!(ch)
	end

	# Set new parent and add to new parent's children
	tree.parents[node_idx] = new_parent_idx
	push!(tree.children[new_parent_idx], node_idx)
	return nothing
end

function would_create_cycle(tree::PlanningTree, node_idx::Int, new_parent_idx::Int)
	curr = new_parent_idx
	while curr != 0
		curr == node_idx && return true
		curr = tree_get_parent(tree, curr)
	end
	return false
end

function propagate_cost_delta!(tree::PlanningTree, costs::AbstractVector, start_idx::Int, cost_delta, qbuf::Vector{Int})
	empty!(qbuf)
	push!(qbuf, start_idx)
	front = 1
	while front <= length(qbuf)
		curr = qbuf[front]
		front += 1
		@inbounds for child in tree_get_children(tree, curr)
			costs[child] -= cost_delta
			push!(qbuf, child)
		end
	end
	return nothing
end

# Complete the update before returning so callers can stop safely between rewires.
function rewire_with_costs!(tree, costs, node_idx, new_parent_idx, new_cost, propagate_cost, qbuf)
	cost_delta = costs[node_idx] - new_cost
	tree_rewire!(tree, node_idx, new_parent_idx)
	costs[node_idx] = new_cost
	empty!(qbuf)
	propagate_cost && propagate_cost_delta!(tree, costs, node_idx, cost_delta, qbuf)
	return nothing
end

"Return the parent index of node `idx`. Root returns 0."
@inline tree_get_parent(tree::PlanningTree, idx::Int) = @inbounds tree.parents[idx]

"Return the children vector of node `idx` (no copy, direct reference)."
@inline tree_get_children(tree::PlanningTree, idx::Int) = @inbounds tree.children[idx]

"Return `true` if node `idx` is a leaf (has no children)."
@inline tree_is_leaf(tree::PlanningTree, idx::Int) = @inbounds isempty(tree.children[idx])

"""
	tree_edges(tree::PlanningTree)

Return an iterator over `(parent, child)` pairs for all edges in the tree.
Useful for visualization. Iterates `1:node_count`, skipping the root.
"""
function tree_edges(tree::PlanningTree)
	return ((tree.parents[i], i) for i in 2:tree.node_count)
end
