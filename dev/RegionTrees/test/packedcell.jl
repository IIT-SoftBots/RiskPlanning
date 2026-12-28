function split_allocations(cell)
	return @allocated split!(cell)
end

@testset "Packed cells" begin
	for n in (2, 3)
		origin = zeros(SVector{n,Float64})
		widths = ones(SVector{n,Float64})
		root = PackedCell(origin, widths, 1)
		sizehint!(root, 1 + 2^n)
		warmup = PackedCell(origin, widths, 1; capacity=1 + 2^n)
		split_allocations(warmup)
		@test split_allocations(root) == 0
		@test !isleaf(root)

		corner = findleaf(root, origin)
		midpoint = findleaf(root, widths / 2)
		@test cell_boundary(corner).origin == origin
		@test cell_boundary(midpoint).origin == widths / 2
		@test cell_data(corner) == 1
		@test parent(corner) === root
		@test parent(root) === nothing
		set_cell_data!(corner, 4)
		@test cell_data(findleaf(root, origin)) == 4

		split!(midpoint, collect(1:2^n))
		@test collect(cell_data(child) for child in children(midpoint)) == collect(1:2^n)
		@test cell_data(corner) == 4
		@test_throws DimensionMismatch findleaf(root, [0.0])

		@test_throws ErrorException split!(corner, (_, _) -> error("payload failed"))
		@test isleaf(corner)
		@test cell_data(corner) == 4

		# Grow across several storage blocks and retain handles to existing cells.
		midpoint_leaf = findleaf(root, widths / 2)
		leaf = corner
		for _ in 1:150
			split!(leaf)
			leaf = first(children(leaf))
		end
		@test findleaf(root, widths / 2) === midpoint_leaf
		@test findleaf(root, origin) === leaf
		@test cell_data(corner) == 4
	end
end
