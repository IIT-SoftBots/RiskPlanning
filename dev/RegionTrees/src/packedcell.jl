struct PackedNode{Data,N,T}
	boundary::HyperRectangle{N,T}
	data::Data
	first_child::Int
	parent::Int
end

const packed_block_size = 256

mutable struct PackedStorage{Node}
	blocks::Vector{Vector{Node}}
	count::Int
end

function _reserve_nodes!(storage::PackedStorage{Node}, capacity::Integer) where {Node}
	blocks_needed = cld(capacity, packed_block_size)
	while length(storage.blocks) < blocks_needed
		push!(storage.blocks, Vector{Node}(undef, packed_block_size))
	end
	return storage
end

@inline function _get_node(storage::PackedStorage, index::Int)
	block, slot = fldmod(index - 1, packed_block_size)
	return @inbounds storage.blocks[block + 1][slot + 1]
end

@inline function _set_node!(storage::PackedStorage, index::Int, node)
	block, slot = fldmod(index - 1, packed_block_size)
	@inbounds storage.blocks[block + 1][slot + 1] = node
	return nothing
end

"""
	PackedCell(origin, widths, data; capacity=1)

Create the root of a region tree whose cells share fixed-size blocks.
A cell handle holds its index in the shared storage and remains valid as the tree grows.
For inline payloads such as integers, a split allocates no child objects.
Use `sizehint!` to reserve enough storage for allocation-free splits, provided
the child payloads themselves can be created without allocation.
"""
struct PackedCell{Data,N,T,L}
	nodes::PackedStorage{PackedNode{Data,N,T}}
	index::Int
end

function PackedCell(origin::SVector{N,T}, widths::SVector{N,T}, data::Data; capacity::Int=1) where {Data,N,T}
	S = Base.promote_op(/, T, Int)
	boundary = convert(HyperRectangle{N,S}, HyperRectangle(origin, widths))
	Node = PackedNode{Data,N,S}
	nodes = PackedStorage(Vector{Node}[], 1)
	_reserve_nodes!(nodes, max(1, capacity))
	_set_node!(nodes, 1, Node(boundary, data, 0, 0))
	return PackedCell{Data,N,S,2^N}(nodes, 1)
end

function Base.sizehint!(cell::PackedCell, capacity::Integer)
	_reserve_nodes!(cell.nodes, capacity)
	return cell
end

@inline _node(cell::PackedCell) = _get_node(cell.nodes, cell.index)
@inline _handle(cell::C, index::Int) where {C<:PackedCell} = C(cell.nodes, index)

"""Return the bounds of a region tree cell."""
@inline cell_boundary(cell::Cell) = cell.boundary
@inline cell_boundary(cell::PackedCell) = _node(cell).boundary
"""Return the payload of a region tree cell."""
@inline cell_data(cell::Cell) = cell.data
@inline cell_data(cell::PackedCell) = _node(cell).data

"""Replace the payload of a region tree cell and return the cell."""
@inline function set_cell_data!(cell::Cell, data)
	cell.data = data
	return cell
end

@inline function set_cell_data!(cell::PackedCell{Data,N,T}, data) where {Data,N,T}
	node = _node(cell)
	_set_node!(cell.nodes, cell.index, PackedNode{Data,N,T}(node.boundary, data, node.first_child, node.parent))
	return cell
end

@inline isleaf(cell::PackedCell) = iszero(_node(cell).first_child)

@inline function parent(cell::PackedCell)
	index = _node(cell).parent
	return iszero(index) ? nothing : _handle(cell, index)
end

@inline function children(cell::PackedCell{Data,N,T,L}) where {Data,N,T,L}
	first = _node(cell).first_child
	iszero(first) && return nothing
	return (_handle(cell, index) for index in first:(first + L - 1))
end

"""Return child number `k` of a divided region tree cell, in the order of `children`."""
@inline child(cell::Cell, k::Int) = @inbounds cell.children[k]
@inline child(cell::PackedCell, k::Int) = _handle(cell, _node(cell).first_child + k - 1)

@inline function child_boundary(cell::PackedCell, indices)
	boundary = cell_boundary(cell)
	half_widths = boundary.widths / 2
	return HyperRectangle(boundary.origin + (SVector(indices) .- 1) .* half_widths, half_widths)
end

split!(cell::PackedCell) = split!(cell, (_, _) -> cell_data(cell))

function split!(cell::PackedCell{Data,N,T,L}, make_data::Function) where {Data,N,T,L}
	indices = child_indices(Val(N))
	data = ntuple(i -> convert(Data, make_data(cell, indices[i])), Val(L))
	return _append_children!(cell, data)
end

function split!(cell::PackedCell{Data,N,T,L}, child_data::AbstractArray) where {Data,N,T,L}
	length(child_data) == L || throw(DimensionMismatch("expected $L child payloads"))
	data = ntuple(i -> convert(Data, child_data[i]), Val(L))
	return _append_children!(cell, data)
end

function _append_children!(cell::PackedCell{Data,N,T,L}, data::NTuple{L,Data}) where {Data,N,T,L}
	node = _node(cell)
	@assert iszero(node.first_child)
	first = cell.nodes.count + 1
	_reserve_nodes!(cell.nodes, first + L - 1)
	indices = child_indices(Val(N))
	half_widths = node.boundary.widths / 2
	@inbounds for i in 1:L
		origin = node.boundary.origin + (SVector(indices[i]) .- 1) .* half_widths
		boundary = HyperRectangle(origin, half_widths)
		_set_node!(cell.nodes, first + i - 1, PackedNode{Data,N,T}(boundary, data[i], 0, cell.index))
	end
	cell.nodes.count += L
	_set_node!(cell.nodes, cell.index, PackedNode{Data,N,T}(node.boundary, node.data, first, node.parent))
	return cell
end

@inline function findleaf(cell::PackedCell{Data,N}, point::AbstractVector) where {Data,N}
	while true
		node = _node(cell)
		iszero(node.first_child) && return cell
		length(point) == N || throw(DimensionMismatch("expected a point of length $N"))
		divisions = center(node.boundary)
		offset = sum(ntuple(i -> (@inbounds Int(point[i] >= divisions[i])) << (i - 1), Val(N)))
		cell = _handle(cell, node.first_child + offset)
	end
end
