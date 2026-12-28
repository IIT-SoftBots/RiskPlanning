# Does the risk of a chain of short connections converge to the risk of the path that it follows? Dubins paths against
# biarcs, on the bicycle of bicycle.jl. See src/core/biarcs.jl for the reason behind the answer.
# Usage: julia -t auto --project=. scripts/entry_count/steering.jl [runs] [file for the results, *.json]
include("bicycle.jl")
using Random

const κMAX = 1 / min_turning_radius(BIKE)
const NOISY = dead_reckoning(0.1, 0.06)
const PATHS = (
	("gentle arc", [ArcSegment(κMAX / 2, 4.0)], still(SVector(0.2, 3.4))),
	("slalom", [ArcSegment(0.7κMAX * sin(2π * (k - 0.5) / 400), 6.0 / 400) for k in 1:400], still(SVector(4.6, 1.3))),
)
"Path through `n + 1` equally spaced poses of `arcs`, with `connect` between neighbours."
function chain(connect, arcs, n)
	len = path_length(arcs)
	poses = [end_pose(START, truncate_path(arcs, len * k / n)) for k in 0:n]
	return filter(a -> a.length > 1e-9, reduce(vcat, [connect(BIKE, poses[k], poses[k + 1]) for k in 1:n]))
end

function measure(name, arcs, obstacle, error; runs = 0)
	scene, path = Scene(Robot(BODY, error), (obstacle,)), ArcPath(START, 1.0, arcs)
	first_error = initial_moments(error; position_std = P0, heading_std = H0)
	N, final = pose_entry_count(FULL, scene, path, first_error)
	r = Dict{String, Any}("name" => name, "length" => path_length(arcs), "sharpest" => maximum(a -> abs(a.curvature), arcs), "jumps" => count(k -> abs(arcs[k].curvature - arcs[k - 1].curvature) > 0.05, 2:length(arcs)),
		"heading_deg" => rad2deg(sqrt(final.cov[3, 3])), "position_std" => sqrt(tr(final.cov[SVector(1, 2), SVector(1, 2)])), "count" => N)
	if runs > 0 # a small step, since the simulation reads the steering angle at the start of each one
		sim = simulate(scene, path, first_error; runs, dt = 0.001)
		r["entries"], r["runs"] = sim.entries, sim.runs
	end
	@printf("  %-22s length %.4f  sharpest %.3f  jumps %3d  heading std %.2f deg  position std %.4f  entries %.5f  simulated %s\n", name, r["length"], r["sharpest"], r["jumps"], r["heading_deg"], r["position_std"], N, runs > 0 ? @sprintf("%.5f +- %.5f", r["entries"], sqrt(r["entries"] / r["runs"])) : "-")
	flush(stdout)
	return r
end

function run_paths(runs)
	return map(PATHS) do (name, arcs, obstacle)
		println(name)
		rows = [measure("the path itself", arcs, obstacle, NOISY; runs)]
		for n in (4, 16, 64), (rule, connect) in (("Dubins", steer), ("biarcs", biarc))
			push!(rows, measure("$rule, $n edges", chain(connect, arcs, n), obstacle, NOISY; runs = n < 64 ? runs : 0))
		end
		if length(arcs) == 1 # limit of dense Dubins paths: κ² becomes |κ| κmax, which acts like more noise of the steering
			κL, mL = arcs[1].curvature * BIKE.wheelbase, κMAX * BIKE.wheelbase
			push!(rows, measure("Dubins, limit", arcs, obstacle, dead_reckoning(0.1, 0.06 * (1 + κL * mL) / (1 + κL^2))))
		end
		Dict("path" => name, "rows" => rows)
	end
end

"One lane change: the miss at the end if the steering angle follows its command with a delay of `τ`, without feedback."
function lane_change(; τ = 0.3, dt = 1e-3)
	goal = SVector(5.0, 1.5, 0.0)
	return map((("Dubins", steer), ("biarc", biarc))) do (name, connect)
		arcs = connect(BIKE, START, goal)
		x, φ = START, 0.0
		for a in arcs, _ in 1:round(Int, a.length / dt)
			φ += dt / τ * (steer_angle(BIKE, a.curvature) - φ)
			x = propagate(BIKE, x, SVector(1.0, φ), dt)
		end
		t = minimum(@elapsed(for _ in 1:10^4; connect(BIKE, START, goal); end) for _ in 1:20) / 1e4
		r = Dict("name" => name, "length" => path_length(arcs), "sharpest" => maximum(a -> abs(a.curvature), arcs), "miss" => hypot(x[1] - goal[1], x[2] - goal[2]), "miss_deg" => rad2deg(x[3]), "ns" => 1e9t)
		println(r)
		r
	end
end

"Share of random poses within `h` that are reached without a detour (at most 1.5 times the distance)."
function connected(h; n = 100_000)
	rng = Xoshiro(1)
	found = [0, 0]
	for _ in 1:n
		r, a = h * sqrt(rand(rng)), 2π * rand(rng)
		goal = SVector(r * cos(a), r * sin(a), 2π * rand(rng) - π)
		for (k, connect) in enumerate((steer, biarc))
			arcs = connect(BIKE, START, goal)
			found[k] += arcs !== nothing && path_length(arcs) <= 1.5r
		end
	end
	println("within $h m: Dubins $(100found[1] / n) %, biarcs $(100found[2] / n) %")
	return Dict("h" => h, "dubins" => found[1] / n, "biarcs" => found[2] / n)
end

if abspath(PROGRAM_FILE) == @__FILE__
	results = Dict("paths" => run_paths(isempty(ARGS) ? 200_000 : parse(Int, ARGS[1])), "lane_change" => lane_change(), "connected" => connected.((2.0, 1.0, 0.5)))
	length(ARGS) < 2 || open(io -> JSON.print(io, results, 1), ARGS[2], "w")
end
