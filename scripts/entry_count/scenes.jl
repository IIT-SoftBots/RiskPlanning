# Planning in the scenes of random_scenes.jl: which cost for the search, and are several ways around the obstacles needed?
# Usage: julia -t auto --project=. scripts/entry_count/scenes.jl run <results.json> [paper|new] [number of scenes]
#        julia -t 8 --project=. scripts/entry_count/scenes.jl time <times.json>
#        julia --project=. scripts/entry_count/scenes.jl report <results.json>
using DrWatson
@quickactivate "RiskPlanning"
using JSON, Printf, RiskPlanning, StaticArrays, Statistics
include("scene_planning.jl")

"Plans of all methods for one scene. The names are the rows of the table in the note."
function plans(scene, seed)
	costs = search_costs(scene)
	refined(cost, path) = refine_path(cost, path, VMAX)[1]
	rd, mid, count = (refined(c, best_path(c, seed, 3000)) for c in (costs.rd, costs.mid, costs.count))
	classes = paths_by_side(scene, costs.count, seed, 2000)
	ways, winner = refine_classes(costs.count, classes)
	# a second, larger graph: only to know better what the best plan costs
	reference, _ = refine_classes(costs.count, paths_by_side(scene, costs.count, seed + 1000, 4000))
	return (; rd, rd_refined = refined(costs.count, rd), mid, mid_refined = refined(costs.count, mid), count, ways, reference), length(classes), winner
end

function run_scene(scene, seed, grid_best; runs = 50_000)
	P, classes, winner = plans(scene, seed)
	cost = search_costs(scene).count
	row = Dict{String, Any}("scene" => seed, "classes" => classes, "winner" => winner)
	for (name, path) in pairs(P)
		N = entry_count(cost, path)
		sim = simulate(scene, space_time_path(path); runs, stop = true, seed)
		row[string(name)] = Dict("N" => N, "J" => N + λ * path[end][3], "T" => path[end][3], "P" => sim.collision, "sides" => sides(scene, path), "path" => path)
	end
	careful = ("rd_refined", "mid_refined", "count", "ways", "reference")
	first_of = argmin(k -> row[k]["J"], careful)
	row["best"] = min(row[first_of]["J"], grid_best)
	row["best_sides"] = row[first_of]["sides"]
	row["grid_best"] = isfinite(grid_best) ? grid_best : nothing
	return row
end

function run_all(file, source, n)
	scenes = source == "new" ? [(random_scene(k), Inf) for k in 1:n] : paper_scenes()[1:n]
	rows = Vector{Any}(undef, n)
	done = Threads.Atomic{Int}(0)
	Threads.@threads :dynamic for k in 1:n
		rows[k] = run_scene(scenes[k][1], k, scenes[k][2])
		Threads.atomic_add!(done, 1) % 20 == 19 && println(done[], " scenes")
	end
	drawn = run_scene(drawn_scene(), 1, Inf; runs = 400_000)
	open(io -> JSON.print(io, Dict("source" => source, "scenes" => rows, "drawn" => drawn)), file, "w")
end

"Time of every step, one scene after the other: the median over ten scenes."
function time_all(file)
	T = Dict{String, Vector{Float64}}()
	timed(f, key) = (t = @elapsed y = f(); push!(get!(T, key, Float64[]), t); y)
	for (k, (scene, _)) in enumerate(paper_scenes()[1:11])
		costs = search_costs(scene)
		for name in (:rd, :mid, :count)
			path = timed(() -> best_path(costs[name], k, 3000), "graph 3000, $name")
			timed(() -> refine_path(costs[name], path, VMAX), "refine, $name")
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
	@printf("%-14s %10s %12s %12s %12s %9s %9s %9s\n", "", "same sides", "entries", "simulated", "cost / best", "worst", "within 5%", "factor 2")
	for name in ("rd", "mid", "count", "rd_refined", "mid_refined", "ways", "reference")
		loss = [r[name]["J"] / r["best"] for r in rows]
		@printf("%-14s %9.0f%% %12.4f %12.4f %12.4f %9.3f %8.0f%% %8.0f%%\n", name, 100mean(r[name]["sides"] == r["best_sides"] for r in rows), median(r[name]["N"] for r in rows),
			median(r[name]["P"] for r in rows), median(loss), maximum(loss), 100mean(loss .< 1.05), 100mean(loss .< 2))
		@printf("%14s entries summed over the scenes / simulated P(C): %.3f\n", "", sum(r[name]["N"] for r in rows) / sum(r[name]["P"] for r in rows))
	end
	@printf("ways around the obstacles: median %d per scene; the best one after refinement was not the first in %.0f%%\n", median(r["classes"] for r in rows), 100mean(r["winner"] > 1 for r in rows))
	grid = [r["best"] / r["grid_best"] for r in rows if r["grid_best"] !== nothing]
	isempty(grid) || @printf("best plan here / best plan of the grid search: median %.4f, smallest %.3f; grid search beaten by over 0.5%% in %.0f%%\n", median(grid), minimum(grid), 100mean(grid .< 0.995))
end

if abspath(PROGRAM_FILE) == @__FILE__
	if ARGS[1] == "run"
		run_all(ARGS[2], get(ARGS, 3, "paper"), parse(Int, get(ARGS, 4, "100")))
	elseif ARGS[1] == "time"
		time_all(ARGS[2])
	else
		report(ARGS[2])
	end
end
