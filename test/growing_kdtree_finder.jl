using Random
using RiskPlanning
using RiskPlanning.NeighborFinders
using StaticArrays

"Compare a finder with a scan of all points, for queries at `query()` and several radii."
function agrees_with_scan(finder, points, query)
	results = Int[]
	return all(1:40) do _
		q = query()
		squared = [sum(abs2, p - q) for p in points]
		nearest = find_nearest_neighbor(finder, q, points) == (argmin(squared), sqrt(minimum(squared)))
		return nearest && all((0.0, 0.1, 0.4, 3.0)) do radius
			find_neighbors_in_range!(results, finder, q, radius, points)
			sort(results) == findall(<=(radius^2), squared)
		end
	end
end

@testset "Growing KD-tree against a scan, dimension $N, leaves of $leaf_size" for N in (1, 2, 3, 6), leaf_size in (2, 3, 16)
	rng = Xoshiro(10N + leaf_size)
	random() = rand(rng, SVector{N, Float64})
	points = [random() for _ in 1:600]
	finder = make_growing_kdtree_finder(view(points, 1:1), nothing; leaf_size)
	failed_updates = Int[]
	for id in 2:600
		update_finder!(finder, points[id], id, points) === finder || push!(failed_updates, id)
		id in (2, 17, 100, 600) && @test agrees_with_scan(finder, points[1:id], () -> 1.4random() .- 0.2)
	end
	@test isempty(failed_updates)
	# points and queries on a grid: many ties, duplicates, and points on the cuts and on the radius
	grid() = SVector{N}(rand(rng, 0:4, N)) / 4
	points = [grid() for _ in 1:400]
	@test agrees_with_scan(make_growing_kdtree_finder(points, nothing; leaf_size), points, grid)
	# worst orders: sorted, and all the same
	sorted = [SVector{N}(ntuple(_ -> i / 400, N)) for i in 1:400]
	@test agrees_with_scan(make_growing_kdtree_finder(sorted, nothing; leaf_size), sorted, random)
	same = fill(ones(SVector{N, Float64}), 200)
	@test agrees_with_scan(make_growing_kdtree_finder(same, nothing; leaf_size), same, random)
end

@testset "Growing KD-tree: empty, invalid, without allocation" begin
	points = [rand(Xoshiro(i), SVector{3, Float64}) for i in 1:500]
	finder = make_growing_kdtree_finder(view(points, 1:0), nothing)
	q, results = points[1] / 2, Int[]
	@test find_nearest_neighbor(finder, q, points) == (-1, Inf)
	find_neighbors_in_range!(results, finder, q, 1.0, points)
	@test isempty(results)
	@test_throws ArgumentError update_finder!(finder, q * Inf, 1, points)
	@test_throws ArgumentError make_growing_kdtree_finder(points, nothing; leaf_size = 1)
	finder = make_growing_kdtree_finder(points, nothing)
	allocated(finder, q, results, points) = (@allocated find_nearest_neighbor(finder, q, points)) + @allocated find_neighbors_in_range!(results, finder, q, 0.5, points)
	allocated(finder, q, results, points)
	@test allocated(finder, q, results, points) == 0
end

@testset "Growing KD-tree through $(nameof(typeof(planner)))" for planner in (
	RRTStar(n_samples = 5000, search_radius_factor = 0.3, cost_steer_threshold = 0.1, sampler = UniformSampler(goal_bias = 0.05)),
	BITStar(n_samples = 1500, batch_size = 100, search_radius_factor = 1.1, cost_steer_threshold = 0.3),
	AITStar(n_samples = 1500, batch_size = 100, search_radius_factor = 1.1, cost_steer_threshold = 0.3, reverse_search_expansions = 1),
)
	problem = get_paper_scenario(mode = HybridMode(0.3, 1e-8))
	Random.seed!(42)
	solution = plan!(planner, problem, make_growing_kdtree_finder)
	@test is_successful(solution)
	@test solution.cost ≈ evaluate_path_cost(get_path(solution), problem.bvp.cost)
end
