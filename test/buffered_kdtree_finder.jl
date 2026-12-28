using Random
using RiskPlanning
using RiskPlanning.NeighborFinders
using StaticArrays

@testset "Buffered KD-tree insertion and query results" begin
	@testset "Dimension $dimension" for dimension in (2, 3)
		rng = MersenneTwister(44 + dimension)
		points = [SVector{dimension}(ntuple(_ -> rand(rng), dimension)) for _ in 1:64]
		finder = make_buffered_kdtree_finder(view(points, 1:0), nothing; rebuild_batch=7)
		query = zero(first(points))
		results = Int[]

		@test find_nearest_neighbor(finder, query, points) == (-1, Inf)
		find_neighbors_in_range!(results, finder, query, 1.0, points)
		@test isempty(results)
		@test_throws ArgumentError update_finder!(finder, first(points), 2, points)
		@test_throws ArgumentError update_finder!(finder, query * Inf, 1, points)
		@test_throws ArgumentError make_buffered_kdtree_finder(points, nothing; rebuild_batch=0)

		failed_updates = Int[]
		failed_nearest = Tuple{Int, Int}[]
		failed_ranges = Tuple{Int, Int}[]
		for (id, point) in enumerate(points)
			update_finder!(finder, point, id, points) === finder || push!(failed_updates, id)
			if id in (1, 6, 7, 8, 20, 64)
				@test id - finder.indexed_count < max(7, 8isqrt(finder.indexed_count))
				for trial in 1:3
					q = SVector{dimension}(ntuple(_ -> 1.4rand(rng) - 0.2, dimension))
					squared = [sum(abs2, p - q) for p in view(points, 1:id)]
					best = argmin(squared)
					find_nearest_neighbor(finder, q, points) == (best, sqrt(squared[best])) || push!(failed_nearest, (id, trial))
					find_neighbors_in_range!(results, finder, q, 0.4, points)
					results == findall(<=(0.4^2), squared) || push!(failed_ranges, (id, trial))
				end
			end
		end
		@test isempty(failed_updates)
		@test isempty(failed_nearest)
		@test isempty(failed_ranges)
	end

	@testset "Duplicate and equidistant ids across rebuilds" begin
		points = [SVector(-1.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 1.0), SVector(-1.0, 0.0)]
		finder = make_buffered_kdtree_finder(view(points, 1:2), nothing; rebuild_batch=2)
		for count in 2:4
			if count > 2
				update_finder!(finder, points[count], count, points)
			end
			@test find_nearest_neighbor(finder, SVector(0.0, 0.0), points) == (1, 1.0)
			@test find_nearest_neighbor(finder, points[1], points) == (1, 0.0)
			results = Int[]
			find_neighbors_in_range!(results, finder, SVector(0.0, 0.0), 1.0, points)
			@test results == collect(1:count)
		end
	end
end

@testset "Buffered KD-tree through plan!" begin
	problem = get_paper_scenario(mode=HybridMode(0.3, 1e-8))
	planners = (
		RRTStar(n_samples=5000, search_radius_factor=0.3, cost_steer_threshold=0.1, sampler=UniformSampler(goal_bias=0.05)),
		BITStar(n_samples=1500, batch_size=100, search_radius_factor=1.1, cost_steer_threshold=0.3),
		AITStar(n_samples=1500, batch_size=100, search_radius_factor=1.1, cost_steer_threshold=0.3, reverse_search_expansions=1),
	)
	for planner in planners
		Random.seed!(42)
		solution = plan!(planner, problem, make_buffered_kdtree_finder)
		@test is_successful(solution)
		if is_successful(solution)
			path = get_path(solution)
			@test last(path) in problem.goal
			@test solution.cost ≈ evaluate_path_cost(path, problem.bvp.cost)
		end
	end
end
