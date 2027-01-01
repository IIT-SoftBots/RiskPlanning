# Planning in the scenes of random_scenes.jl: which cost for the search, what does the refinement buy, and are several ways
# around the obstacles needed?
# Usage: julia -t auto --project=. scripts/entry_count/scenes.jl run <results.json> [paper|new] [number of scenes]
#        julia -t auto --project=. scripts/entry_count/scenes.jl simulate <results.json>   (again, for the plans in the file)
#        julia -t 8 --project=. scripts/entry_count/scenes.jl time <times.json>
#        julia --project=. scripts/entry_count/scenes.jl report <results.json>
using DrWatson
@quickactivate "RiskPlanning"
using JSON, Printf, RiskPlanning, StaticArrays, Statistics
include("scene_planning.jl")

"Plans of all methods for one scene. The names are the rows of the table in the note."
function plans(scene, seed)
	costs = search_costs(scene)
	refined(cost, path) = refined_path(cost, path)[1]
	graph = best_path(costs.count, seed, 3000)
	rd, mid = (refined(c, best_path(c, seed, 3000)) for c in (costs.rd, costs.mid))
	count = refined(costs.count, graph)
	classes = paths_by_side(scene, costs.count, seed, 2000)
	ways, winner = refine_classes(costs.count, classes)
	# two more graphs, three times larger: only to know better what the best plan costs
	others = [refine_classes(costs.count, paths_by_side(scene, costs.count, seed + 1000k, 6000); most = 12)[1] for k in 1:2]
	reference = argmin(p -> entry_count(costs.count, p) + λ * p[end][3], others)
	return (; graph, rd, rd_refined = refined(costs.count, rd), mid, mid_refined = refined(costs.count, mid), count, ways, reference), length(classes), winner
end

"""
Entries by the count (`N`), and collision probability (`P`) and entries (`E`) by simulation with their standard errors.
The simulation uses importance sampling, whose guide knows nothing of the count.
"""
function risk!(entry, scene, cost, path, seed; runs)
	sim = simulate_rare(scene, space_time_path(path); runs, seed)
	entry["N"], entry["P"], entry["P_error"], entry["E"], entry["E_error"] = accurate_count(scene, path), sim.collision, sim.collision_error, sim.entries, sim.entries_error
	bound = collision_bound(scene, path)
	entry["bound"], entry["start_bound"] = bound.entries, bound.start
	return entry
end

"""
Probability of starting in collision. The bound on `P(C)` is the expected entries plus this number, which matters for
the safest plans in the few scenes with a badly known box close to the start.
"""
start_probability(scene) = simulate_rare(scene, TimedPath([0.0, 0.1], [SVector(0.0, 0.0), SVector(0.0, 0.0)]); runs = 40_000).start

"Expected entries with many points in time, for the answer. The costs of the search use fewer."
accurate_count(scene, path) = entry_count(EntryCountCost(scene; nodes = Val(6), step = 0.25), path)

function run_scene(scene, seed; runs = 20_000)
	P, classes, winner = plans(scene, seed)
	cost = search_costs(scene).count
	row = Dict{String, Any}("scene" => seed, "classes" => classes, "winner" => winner, "start" => start_probability(scene))
	for (name, path) in pairs(P)
		entry = risk!(Dict{String, Any}("T" => path[end][3], "sides" => sides(scene, path), "path" => path), scene, cost, path, seed; runs)
		entry["J"] = entry["N"] + λ * path[end][3]
		row[string(name)] = entry
	end
	careful = ("graph", "rd_refined", "mid_refined", "count", "ways", "reference")
	first_of = argmin(k -> row[k]["J"], careful)
	row["best"], row["best_sides"] = row[first_of]["J"], row[first_of]["sides"]
	return row
end

function run_all(file, source, n)
	scenes = source == "new" ? random_scene.(1:n) : first.(paper_scenes()[1:n])
	rows = Vector{Any}(undef, n)
	done = Threads.Atomic{Int}(0)
	Threads.@threads :dynamic for k in 1:n
		rows[k] = run_scene(scenes[k], k)
		Threads.atomic_add!(done, 1) % 20 == 19 && println(done[], " scenes")
	end
	drawn = run_scene(drawn_scene(), 1)
	open(io -> JSON.print(io, Dict("source" => source, "scenes" => rows, "drawn" => drawn)), file, "w")
end

const METHODS = ("graph", "rd", "mid", "rd_refined", "mid_refined", "count", "ways", "reference")
"Simulate the plans of a file again, without planning."
function simulate_all(file; runs = 20_000)
	D = JSON.parsefile(file)
	scenes = D["source"] == "new" ? [random_scene(r["scene"]) for r in D["scenes"]] : first.(paper_scenes())
	for (scene, row) in [collect(zip(scenes, D["scenes"])); (drawn_scene(), D["drawn"])]
		row["start"] = start_probability(scene)
		for name in METHODS
			risk!(row[name], scene, search_costs(scene).count, [SVector{3, Float64}(x) for x in row[name]["path"]], row["scene"]; runs)
		end
	end
	open(io -> JSON.print(io, D), file, "w")
end

"Time of every step, one scene after the other: the median over ten scenes."
function time_all(file)
	T = Dict{String, Vector{Float64}}()
	timed(f, key) = (t = @elapsed y = f(); push!(get!(T, key, Float64[]), t); y)
	for (k, (scene, _)) in enumerate(paper_scenes()[1:11])
		costs = search_costs(scene)
		for name in (:rd, :mid, :count)
			path = timed(() -> best_path(costs[name], k, 3000), "graph 3000, $name")
			timed(() -> refined_path(costs[name], path), "refine, $name")
		end
		classes = timed(() -> paths_by_side(scene, costs.count, k, 2000), "graph 2000 with ways")
		timed(() -> refine_classes(costs.count, classes), "refine 8 ways")
		k == 1 && empty!(T) # compilation
	end
	r = Dict(k => median(v) for (k, v) in T)
	r["threads"] = Threads.nthreads()
	foreach(println, sort!(collect(r); by = first))
	open(io -> JSON.print(io, r, 1), file, "w")
end

function report(file)
	rows = JSON.parsefile(file)["scenes"]
	println("Cost of a plan = expected entries + λ × travel time, divided by that of the best plan known for the scene")
	@printf("%-14s %10s %12s %12s %12s %9s %9s %9s %9s\n", "", "same sides", "entries", "simulated", "cost / best", "worst", "within 5%", "10%", "20%")
	for name in METHODS
		loss = [r[name]["J"] / r["best"] for r in rows]
		@printf("%-14s %9.0f%% %12.4f %12.4f %12.4f %9.3f %8.0f%% %8.0f%% %8.0f%%\n", name, 100mean(r[name]["sides"] == r["best_sides"] for r in rows), median(r[name]["N"] for r in rows),
			median(r[name]["P"] for r in rows), median(loss), maximum(loss), 100mean(loss .< 1.05), 100mean(loss .< 1.1), 100mean(loss .< 1.2))
	end
	println("\nBound (expected entries + probability of starting in collision) / simulated P(C), scene by scene")
	@printf("%-14s %9s %9s %9s %9s %9s %14s %22s %20s\n", "", "median", "5%", "95%", "smallest", "largest", "bound >= P", "below by > 2 std errors", "count / entries sim.")
	for name in METHODS
		q = [(r[name]["N"] + r["start"]) / r[name]["P"] for r in rows]
		below = [r[name]["N"] + r["start"] < r[name]["P"] - 2r[name]["P_error"] for r in rows]
		@printf("%-14s %9.3f %9.3f %9.3f %9.3f %9.3f %13.0f%% %21.0f%% %20.3f\n", name, median(q), quantile(q, 0.05), quantile(q, 0.95), minimum(q), maximum(q), 100mean(q .>= 1), 100mean(below), median(r[name]["N"] / r[name]["E"] for r in rows))
	end
	@printf("relative standard error of the simulated P(C): median %.1f%%, largest %.1f%%\n", 100median(r[n]["P_error"] / r[n]["P"] for r in rows for n in METHODS), 100maximum(r[n]["P_error"] / r[n]["P"] for r in rows for n in METHODS))
	@printf("ways around the obstacles: median %d per scene; the best one after refinement was not the first in %.0f%%\n", median(r["classes"] for r in rows), 100mean(r["winner"] > 1 for r in rows))
	println("\nBound without any quadrature (`collision_bound`) / the count with the probability of starting in collision, and / simulated P(C)")
	for name in METHODS
		loose = [(r[name]["bound"] + r[name]["start_bound"]) / (r[name]["N"] + r["start"]) for r in rows]
		safe = [(r[name]["bound"] + r[name]["start_bound"]) / r[name]["P"] for r in rows]
		@printf("%-14s median %.3f  largest %.3f | median %.3f  smallest %.3f  largest %.3f\n", name, median(loose), maximum(loose), median(safe), minimum(safe), maximum(safe))
	end
end

if abspath(PROGRAM_FILE) == @__FILE__
	if ARGS[1] == "run"
		run_all(ARGS[2], get(ARGS, 3, "paper"), parse(Int, get(ARGS, 4, "100")))
	elseif ARGS[1] == "simulate"
		simulate_all(ARGS[2])
	elseif ARGS[1] == "time"
		time_all(ARGS[2])
	else
		report(ARGS[2])
	end
end
