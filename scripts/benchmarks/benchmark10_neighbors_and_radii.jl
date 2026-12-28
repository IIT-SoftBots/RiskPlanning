# Neighbour search and rewiring radius of RRT*.
# finders: time of nearest search, range search and insertion for every finder, on the same RRT-like sequence of points.
# radii: cost and time of RRT* on the paper scene for every radius schedule.
# Usage: julia -t auto --project=. scripts/benchmarks/benchmark10_neighbors_and_radii.jl <finders|radii> [results, *.json]
using DrWatson
@quickactivate "RiskPlanning"
using JSON, Printf, Random, RiskPlanning, StaticArrays, Statistics
using OhMyThreads: tmap
using RiskPlanning.NeighborFinders: find_nearest_neighbor, find_neighbors_in_range!, update_finder!

const FINDERS = (
	"N-tree" => make_ntree_finder, "bucket N-tree" => make_bucket_ntree_finder, "rebuilt KD-tree" => make_kdtree_finder,
	"buffered KD-tree" => make_buffered_kdtree_finder, "growing KD-tree" => make_growing_kdtree_finder,
)
_ball_volume(N) = N == 0 ? 1.0 : N == 1 ? 2.0 : _ball_volume(N - 2) * 2π / N

"""
Grow a tree of `n` points in the unit cube of dimension `N`: draw a sample, find the nearest point, step at most 0.3
towards the sample, find the points within a radius that holds about `neighbours` of them, insert the new point. Returns
the mean time in µs of the three operations, and checksums that must agree between finders.
"""
function grow(make, ::Val{N}, n; step = 0.3, neighbours = 20) where {N}
	rng = Xoshiro(1)
	S = Vector{SVector{N, Float64}}(undef, n)
	S[1] = fill(0.1, SVector{N})
	finder = make(view(S, 1:1), AxisAlignedBox(zero(SVector{N, Float64}), ones(SVector{N, Float64})))
	near = Int[]
	times, found, distance = zeros(3), 0, 0.0
	for i in 2:n
		q, known = rand(rng, SVector{N, Float64}), view(S, 1:(i - 1))
		t0 = time_ns()
		j, d = find_nearest_neighbor(finder, q, known)
		t1 = time_ns()
		x = d > step ? S[j] + (q - S[j]) * (step / d) : q
		r = min(0.5, (neighbours / (i * _ball_volume(N)))^(1 / N))
		t2 = time_ns()
		find_neighbors_in_range!(near, finder, x, r, known)
		t3 = time_ns()
		S[i] = x
		finder = update_finder!(finder, x, i, S)
		times .+= (t1 - t0, t3 - t2, time_ns() - t3)
		found += length(near)
		distance += d
	end
	return times ./ (1e3 * (n - 1)), (found, round(distance; digits = 6))
end

function compare_finders()
	rows = Dict{String, Any}[]
	for N in (2, 3, 4, 6), n in (10_000, 50_000)
		println("dimension $N, $n points: us per point for nearest, range, insertion, sum")
		reference = nothing
		for (name, make) in FINDERS
			name == "rebuilt KD-tree" && n > 10_000 && continue # minutes
			grow(make, Val(N), 300)
			runs = [grow(make, Val(N), n) for _ in 1:(name == "rebuilt KD-tree" ? 1 : 3)]
			t, check = runs[argmin([sum(r[1]) for r in runs])]
			reference = something(reference, check)
			check == reference || error("$name finds other neighbours: $check, not $reference")
			push!(rows, Dict("finder" => name, "dimension" => N, "points" => n, "us" => t))
			@printf("  %-18s %7.2f %7.2f %7.2f   %7.2f\n", name, t..., sum(t))
		end
	end
	return rows
end

function compare_radii(; full = 0.8, start = 500, seeds = 1:20)
	schedules = ("fixed" => constant_radius_fn, "optimal" => OptimalRadius(start), "near-optimal" => NearOptimalRadius(start),
		"classical" => (r, N, n, d) -> r * min(1, log(max(n, start)) / max(n, start) * start / log(start))^(1 / d))
	problem = get_paper_scenario(mode = HybridMode(0.3, 0.01))
	run(schedule, n, seed) = (Random.seed!(seed); plan!(RRTStar(; n_samples = n, search_radius_factor = full, cost_steer_threshold = 0.1, radius_computer = schedule, max_time = 200.0), problem))
	rows = Dict{String, Any}[]
	for (name, schedule) in schedules
		run(schedule, 1000, 1)
		for n in (2000, 4000, 16000)
			costs = filter(isfinite, tmap(seed -> run(schedule, n, seed).cost, seeds; ntasks = 6))
			seconds = median(run(schedule, n, seed).planning_time for seed in 1:3) # one at a time
			last_radius = schedule(full, n, n, 2)
			push!(rows, Dict("schedule" => name, "samples" => n, "cost" => mean(costs), "solved" => length(costs) / length(seeds), "error" => std(costs) / sqrt(length(costs)), "seconds" => seconds, "last_radius" => last_radius))
			@printf("%-14s n = %5d  last radius %.2f  solved %.0f%%  cost %.4f +- %.4f  %.3f s\n", name, n, last_radius, 100length(costs) / length(seeds), mean(costs), std(costs) / sqrt(length(costs)), seconds)
		end
	end
	return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
	results = ARGS[1] == "finders" ? compare_finders() : compare_radii()
	length(ARGS) < 2 || open(io -> JSON.print(io, results, 1), ARGS[2], "w")
end
