using Random
using StaticArrays
using RiskPlanning
using RiskPlanning.NeighborFinders
using RegionTrees: Cell, PackedCell

function brute_range(points, active, query, radius)
	r_sq = radius^2
	return [i for i in eachindex(points) if active[i] && sum(abs2, points[i] - query) <= r_sq]
end

function brute_nearest(points, active, query)
	best_idx = -1
	best_dist_sq = Inf
	for i in eachindex(points)
		active[i] || continue
		dist_sq = sum(abs2, points[i] - query)
		if dist_sq < best_dist_sq || (dist_sq == best_dist_sq && (best_idx == -1 || i < best_idx))
			best_idx = i
			best_dist_sq = dist_sq
		end
	end
	best_idx == -1 && return -1, Inf
	return best_idx, sqrt(best_dist_sq)
end

allocated_nearest(finder, query, points) = @allocated find_nearest_neighbor(finder, query, points)
allocated_range!(results, finder, query, radius, points) = @allocated find_neighbors_in_range!(results, finder, query, radius, points)
allocated_insert!(finder, point, idx, points) = @allocated update_finder!(finder, point, idx, points)
allocated_delete!(finder, point, idx, points) = @allocated delete_from_finder!(finder, point, idx, points)

@testset "BucketNTreeFinder" begin
	@testset "empty, duplicates, and deletion ($cell_type)" for cell_type in (Cell, PackedCell)
		workspace = AxisAlignedBox(SVector(0.0, 0.0), SVector(1.0, 1.0))
		points = SVector{2,Float64}[]
		finder = make_bucket_ntree_finder(points, workspace, cell_type; bucket_capacity=2)
		results = Int[]

		idx, dist = find_nearest_neighbor(finder, SVector(0.5, 0.5), points)
		@test idx == -1
		@test dist == typemax(Float64)
		find_neighbors_in_range!(results, finder, SVector(0.5, 0.5), 0.1, points)
		@test isempty(results)

		for point in (
			SVector(0.1, 0.1),
			SVector(0.9, 0.9),
			SVector(0.11, 0.1),
			SVector(0.1, 0.1),
			SVector(0.5, 0.5),
		)
			push!(points, point)
			update_finder!(finder, point, length(points), points)
		end

		find_neighbors_in_range!(results, finder, SVector(0.1, 0.1), 0.0, points)
		@test sort(results) == [1, 4]

		find_neighbors_in_range!(results, finder, SVector(0.1, 0.1), 0.0100001, points)
		@test sort(results) == [1, 3, 4]

		idx, dist = find_nearest_neighbor(finder, SVector(0.1, 0.1), points)
		@test idx == 1
		@test dist == 0.0

		@test delete_from_finder!(finder, points[1], 1, points)
		find_neighbors_in_range!(results, finder, SVector(0.1, 0.1), 0.0, points)
		@test sort(results) == [4]

		idx, dist = find_nearest_neighbor(finder, SVector(0.1, 0.1), points)
		@test idx == 4
		@test dist == 0.0

		@test !delete_from_finder!(finder, points[1], 1, points)
		@test delete_from_finder!(finder, points[4], 4, points)
		find_neighbors_in_range!(results, finder, SVector(0.1, 0.1), 0.0, points)
		@test isempty(results)
	end

	@testset "randomized differential checks ($cell_type)" for cell_type in (Cell, PackedCell)
		rng = MersenneTwister(42)
		workspace = AxisAlignedBox(SVector(-1.0, -1.0, -1.0), SVector(1.0, 1.0, 1.0))
		points = SVector{3,Float64}[]
		active = Bool[]
		finder = make_bucket_ntree_finder(points, workspace, cell_type; bucket_capacity=4, max_depth=32)
		results = Int[]

		failed_deletions = Int[]
		failed_ranges = Int[]
		failed_indices = Int[]
		failed_distances = Int[]
		for step in 1:80
			point = SVector{3,Float64}(2 .* rand(rng, 3) .- 1)
			push!(points, point)
			push!(active, true)
			update_finder!(finder, point, length(points), points)

			if step % 7 == 0
				active_ids = findall(active)
				id = active_ids[rand(rng, eachindex(active_ids))]
				delete_from_finder!(finder, points[id], id, points) || push!(failed_deletions, step)
				active[id] = false
			end

			query = SVector{3,Float64}(2 .* rand(rng, 3) .- 1)
			radius = 0.25 + 0.5 * rand(rng)
			find_neighbors_in_range!(results, finder, query, radius, points)
			sort(results) == sort(brute_range(points, active, query, radius)) || push!(failed_ranges, step)

			idx, dist = find_nearest_neighbor(finder, query, points)
			brute_idx, brute_dist = brute_nearest(points, active, query)
			idx == brute_idx || push!(failed_indices, step)
			dist ≈ brute_dist || push!(failed_distances, step)
		end
		@test isempty(failed_deletions)
		@test isempty(failed_ranges)
		@test isempty(failed_indices)
		@test isempty(failed_distances)
	end

	@testset "factory initial build" begin
		workspace = AxisAlignedBox(SVector(0.0, 0.0), SVector(1.0, 1.0))
		points = [SVector(0.2, 0.2), SVector(0.8, 0.8), SVector(0.2, 0.2)]
		finder = make_bucket_ntree_finder(points, workspace; bucket_capacity=1)
		results = Int[]

		find_neighbors_in_range!(results, finder, SVector(0.2, 0.2), 0.0, points)
		@test sort(results) == [1, 3]
		out_points = copy(points)
		push!(out_points, SVector(1.1, 0.5))
		@test_throws ArgumentError update_finder!(finder, SVector(1.1, 0.5), 4, out_points)
	end

	@testset "warmed allocations ($cell_type)" for cell_type in (Cell, PackedCell)
		workspace = AxisAlignedBox(SVector(0.0, 0.0), SVector(1.0, 1.0))
		points = [SVector((i - 0.5) / 6, (j - 0.5) / 6) for i in 1:6 for j in 1:6]
		query = SVector(0.47, 0.52)
		radius = 0.35

		ntree = make_ntree_finder(points, workspace, cell_type)
		bucket = make_bucket_ntree_finder(points, workspace, cell_type; bucket_capacity=8)
		ntree_results = Int[]
		bucket_results = Int[]
		sizehint!(ntree_results, length(points))
		sizehint!(bucket_results, length(points))

		# Warm compilation and result-buffer capacity before measuring.
		find_nearest_neighbor(ntree, query, points)
		find_nearest_neighbor(bucket, query, points)
		find_neighbors_in_range!(ntree_results, ntree, query, radius, points)
		find_neighbors_in_range!(bucket_results, bucket, query, radius, points)
		@test sort(bucket_results) == sort(ntree_results)

		ntree_nearest_allocs = allocated_nearest(ntree, query, points)
		bucket_nearest_allocs = allocated_nearest(bucket, query, points)
		ntree_range_allocs = allocated_range!(ntree_results, ntree, query, radius, points)
		bucket_range_allocs = allocated_range!(bucket_results, bucket, query, radius, points)

		@test bucket_nearest_allocs <= ntree_nearest_allocs + 64
		@test bucket_range_allocs <= ntree_range_allocs + 64

		dynamic_points = SVector{2,Float64}[]
		sizehint!(dynamic_points, 8)
		for point in (SVector(0.1, 0.1), SVector(0.2, 0.2), SVector(0.3, 0.3), SVector(0.4, 0.4), SVector(0.45, 0.45))
			push!(dynamic_points, point)
		end
		dynamic = make_bucket_ntree_finder(view(dynamic_points, 1:4), workspace, cell_type; bucket_capacity=8)

		update_finder!(dynamic, dynamic_points[5], 5, dynamic_points)
		delete_from_finder!(dynamic, dynamic_points[5], 5, dynamic_points)
		insert_allocs = allocated_insert!(dynamic, dynamic_points[5], 5, dynamic_points)
		delete_allocs = allocated_delete!(dynamic, dynamic_points[5], 5, dynamic_points)

		@test insert_allocs == 0
		@test delete_allocs == 0
	end
end

@testset "NTreeFinder nearest ($cell_type)" for cell_type in (Cell, PackedCell)
	workspace = AxisAlignedBox(SVector(-1.0, -1.0), SVector(1.0, 1.0))
	rng = MersenneTwister(44)
	points = [SVector(2 * rand(rng) - 1, 2 * rand(rng) - 1) for _ in 1:64]
	finder = make_ntree_finder(points, workspace, cell_type)
	active = trues(length(points))
	queries = [SVector(3 * rand(rng) - 1.5, 3 * rand(rng) - 1.5) for _ in 1:24]
	mismatches = findall(queries) do query
		find_nearest_neighbor(finder, query, points) != brute_nearest(points, active, query)
	end
	@test isempty(mismatches)

	# Ties go to the lowest id, whichever cell is visited first.
	tied = [SVector(-0.25, 0.25), SVector(0.25, 0.25)]
	for points in (tied, reverse(tied)), make in (make_ntree_finder, make_bucket_ntree_finder)
		@test find_nearest_neighbor(make(points, workspace, cell_type), SVector(0.0, 0.25), points) == (1, 0.25)
	end
end

@testset "KDTreeFinder reuses range buffers" begin
	workspace = AxisAlignedBox(SVector(0.0, 0.0), SVector(1.0, 1.0))
	rng = MersenneTwister(44)
	points = [SVector(rand(rng), rand(rng)) for _ in 1:64]
	finder = make_kdtree_finder(points, workspace)
	buffer = sizehint!(Int[], length(points))
	query = SVector(0.5, 0.5)
	active = trues(length(points))

	@test find_nearest_neighbor(finder, query, points) == brute_nearest(points, active, query)
	for radius in (0.25, 0.1, 0.0, 2.0)
		find_neighbors_in_range!(buffer, finder, query, radius, points)
		@test sort(buffer) == brute_range(points, active, query, radius)
	end
	@test allocated_range!(buffer, finder, query, 0.25, points) == 0
end
