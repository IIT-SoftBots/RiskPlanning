# The 100 random scenes of the paper: simulated collision probability of every plan, and planning on random space-time graphs.
# Usage: julia -t 4 --project=. scripts/entry_count/scenes.jl run <folder with the scenes *.json> <output folder> <shard> <shards>
#        julia --project=. scripts/entry_count/scenes.jl report <output folder>
using DrWatson
@quickactivate "RiskPlanning"
using JSON, LinearAlgebra, NearestNeighbors, Optim, Printf, Random, RiskPlanning, StaticArrays, Statistics

const ROBOT = TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2)
const VMAX, LAMBDA = 1.5, 0.01
const PEDESTRIAN = minkowski_difference(box_polygon(1.2, 0.5), regular_polygon(Val(8), 0.25))

function read_obstacle(o)
	p, v = SVector{2, Float64}(o["p0"]), SVector{2, Float64}(o["v"])
	if o["half"] === nothing
		return MovingObstacle(p, v, PEDESTRIAN, PredictionError(ROBOT, ConstantVelocity(position_std = o["s0"], velocity_std = 0.05, noise = 0.08)))
	end
	a, b = o["half"]
	return MovingObstacle(p, v, box_polygon(1.2 + 2a, 0.5 + 2b), PredictionError(ROBOT, ConstantVelocity(position_std = o["s0"])))
end
read_path(r) = (n = length(r["Q"]) - 1; [SVector(Float64(q[1]), Float64(q[2]), r["T"] * (k - 1) / n) for (k, q) in enumerate(r["Q"])])

"Best path for each way of passing the obstacles, on one random space-time graph (labels with crossing numbers)."
function paths_by_side(cost, seed, n; reach = 2.0, keep = 6, horizon = 14.0)
	rng = Xoshiro(seed)
	start, goal = SVector(0.0, 0.0, 0.0), SVector(10.0, 0.0)
	states = [start]
	for i in 1:n
		push!(states, i <= 0.03n ? SVector(goal..., horizon * rand(rng)) : SVector(11rand(rng) - 0.5, 9rand(rng) - 4.5, horizon * rand(rng)))
	end
	sort!(states; by = x -> x[3])
	scale = SVector(1 / VMAX, 1 / VMAX, 1.0)
	tree = KDTree([x .* scale for x in states])
	t_edges = @elapsed parents = begin
		out = [Tuple{Int, Float64}[] for _ in states]
		Threads.@threads :dynamic for j in eachindex(states)
			x = states[j]
			for i in inrange(tree, (x - SVector(0, 0, reach / 2)) .* scale, reach * sqrt(5) / 2)
				d = x - states[i]
				0 < d[3] <= reach && d[1]^2 + d[2]^2 <= (VMAX * d[3])^2 || continue
				push!(out[j], (i, cost(states[i], x)))
			end
		end
		out
	end
	# crossing of the ray that leaves each obstacle downwards, in relative coordinates
	function crossing(o, a, b)
		p = SVector(a[1], a[2]) - o.position - o.velocity * a[3]
		q = SVector(b[1], b[2]) - o.position - o.velocity * b[3]
		(p[1] < 0) == (q[1] < 0) && return Int8(0)
		y = p[2] - p[1] * (q[2] - p[2]) / (q[1] - p[1])
		return y < 0 ? Int8(q[1] >= 0 ? 1 : -1) : Int8(0)
	end
	K = length(cost.obstacles)
	labels = [Tuple{Float64, NTuple{K, Int8}, Int, Int}[] for _ in states]
	push!(labels[1], (0.0, ntuple(_ -> Int8(0), K), 0, 0))
	t_sweep = @elapsed for j in 2:length(states)
		L = labels[j]
		for (i, c) in parents[j]
			isempty(labels[i]) && continue
			length(L) == keep && labels[i][1][1] + c >= L[end][1] && continue
			s = map(o -> crossing(o, states[i], states[j]), cost.obstacles)
			for (m, (ci, si, _, _)) in enumerate(labels[i])
				new = (ci + c, si .+ s, i, m)
				k = findfirst(l -> l[2] == new[2], L)
				if k === nothing
					push!(L, new)
				elseif new[1] < L[k][1]
					L[k] = new
				else
					continue
				end
				sort!(L; by = first)
				length(L) > keep && pop!(L)
			end
		end
	end
	best = Dict{NTuple{K, Int8}, Tuple{Float64, Int, Int}}()
	for j in eachindex(states), (m, l) in enumerate(labels[j])
		(states[j][1], states[j][2]) == (goal[1], goal[2]) || continue
		haskey(best, l[2]) && best[l[2]][1] <= l[1] || (best[l[2]] = (l[1], j, m))
	end
	paths = map(sort!(collect(values(best)))) do (c, j, m)
		p = [states[j]]
		while j != 1
			_, _, j, m = labels[j][m]
			push!(p, states[j])
		end
		(c, reverse!(p))
	end
	return paths, t_edges, t_sweep, sum(length, parents)
end

function run_scenes(folder, output, shard, shards; runs = 100_000)
	names = sort([parse(Int, f[1:(end - 5)]) for f in readdir(folder) if occursin(r"^\d+\.json$", f)])
	for id in names
		id % shards == shard && !isfile(joinpath(output, "$id.json")) || continue
		started = time()
		D = JSON.parsefile(joinpath(folder, "$id.json"))
		obstacles = Tuple(read_obstacle.(sort(D["obs"]; by = o -> o["half"] === nothing)))
		cost = EntryCountCost(obstacles, LAMBDA; rule = UpperBound())
		row = Dict{String, Any}("scene" => id)
		t_sim = @elapsed for k in ("rd", "mid", "count", "rd+", "mid+")
			path = read_path(D[k])
			sim = simulate_dynamics(ROBOT, obstacles, path; runs = runs, stop = true, seed = id)
			N = entry_count(cost, path)
			abs(N - D[k]["count"]) < 0.02 * D[k]["count"] + 1e-6 || @warn "count differs from the Python value" id k N D[k]["count"]
			row[k] = Dict("P" => sim.collision, "start" => sim.start, "N" => N, "J" => N + LAMBDA * path[end][3])
		end
		best = minimum(row[k]["J"] for k in ("count", "rd+", "mid+"))
		problem = PlanningProblem(SVector(0.0, 0.0, 0.0), GoalState(SVector(10.0, 0.0, 0.0), 1e-9), AxisAlignedBox(SVector(-0.5, -4.5, 0.0), SVector(10.5, 4.5, 14.0)),
			CollisionChecker(AxisAlignedBox{3, Float64}[]), SpaceTimeSteering(cost, VMAX, 2.0))
		for n in (1000, 3000)
			t = @elapsed s = plan!(SpaceTimeGraph(n_samples = n, seed = id, goal_fraction = 0.03), problem)
			tr = @elapsed J = is_successful(s) ? refine_path(cost, s.path, VMAX)[2] : Inf
			row["graph$n"] = Dict("t" => t, "J" => s.cost / best, "tr" => tr, "Jr" => J / best)
		end
		t = @elapsed (paths, te, ts, ne) = paths_by_side(cost, id, 2000)
		m = min(8, length(paths))
		vals = fill(Inf, m)
		tr = @elapsed Threads.@threads :dynamic for k in 1:m
			vals[k] = refine_path(cost, paths[k][2], VMAX)[2]
		end
		row["sides"] = Dict("t" => t, "edges" => te, "sweep" => ts, "n_edges" => ne, "tr" => tr, "classes" => length(paths), "J1" => vals[1] / best, "J" => minimum(vals) / best, "winner" => argmin(vals))
		open(io -> JSON.print(io, row), joinpath(output, "$id.json"), "w")
		println("scene $id: $(round(time() - started; digits = 1)) s, simulation $(round(t_sim; digits = 1)) s")
		flush(stdout)
	end
end

function report(output)
	rows = [JSON.parsefile(joinpath(output, f)) for f in readdir(output) if endswith(f, ".json")]
	println(length(rows), " scenes")
	col(f) = Float64[f(r) for r in rows]
	show_line(name, x) = @printf("%-44s median %.4g  mean %.4g  max %.4g\n", name, median(x), mean(x), maximum(x))
	for k in ("rd", "mid", "count", "rd+", "mid+")
		show_line("P simulated, $k", col(r -> r[k]["P"]))
		x = [r[k]["N"] / r[k]["P"] for r in rows if r[k]["P"] > 1e-3 && r[k]["start"] < 1e-4]
		isempty(x) || @printf("    count / P where P > 0.1%% (%d scenes): median %.3f  5%% %.3f  95%% %.3f  max %.3f;  pooled %.3f\n", length(x), median(x), quantile(x, 0.05), quantile(x, 0.95), maximum(x), sum(col(r -> r[k]["N"])) / sum(col(r -> r[k]["P"])))
		c = col(r -> r[k]["J"] / min(r["count"]["J"], r["rd+"]["J"], r["mid+"]["J"]))
		@printf("    cost within 5%%: %.2f, 20%%: %.2f, 100%%: %.2f of the best\n", mean(c .< 1.05), mean(c .< 1.2), mean(c .< 2))
	end
	for k in ("graph1000", "graph3000")
		show_line("$k: time [s]", col(r -> r[k]["t"])); show_line("$k: cost / best, before refinement", col(r -> r[k]["J"]))
		show_line("$k: time of L-BFGS [s]", col(r -> r[k]["tr"])); x = col(r -> r[k]["Jr"]); show_line("$k: cost / best, refined", x); @printf("    within 5%%: %.2f\n", mean(x .< 1.05))
	end
	for (n, f) in ("time" => "t", "edge costs" => "edges", "sweep" => "sweep", "number of edges" => "n_edges", "L-BFGS, all classes in parallel" => "tr", "classes" => "classes", "cost / best, first class" => "J1", "cost / best, best class" => "J")
		show_line("sides: $n", col(r -> r["sides"][f]))
	end
	x = col(r -> r["sides"]["J"]); y = col(r -> r["sides"]["J1"])
	@printf("sides: within 5%%: first class %.2f, best class %.2f; better than all earlier plans by over 0.5%%: %.2f; winner is not the first class: %.2f\n", mean(y .< 1.05), mean(x .< 1.05), mean(x .< 0.995), mean(col(r -> r["sides"]["winner"]) .> 1))
end
if ARGS[1] == "run"
	mkpath(ARGS[3])
	run_scenes(ARGS[2], ARGS[3], parse(Int, ARGS[4]), parse(Int, ARGS[5]))
else
	report(ARGS[2])
end
