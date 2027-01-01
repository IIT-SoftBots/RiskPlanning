# What the methods of other papers would say about the plans of scenes.jl, against the simulated collision probability.
#
# - sum over instants: probability of overlap every 0.1 s, added up (Boole), or as if the instants were independent;
# - half planes: the same sum with each obstacle replaced by the half plane behind its best side, as in chance-constrained RRT*;
# - conditional: after each instant the Gaussian is replaced by the one with the moments of the runs that are still free
#   (Patil, van den Berg, Alterovitz 2012), here for robot and obstacles together;
# - crossing rate with 51 points per side every 0.1 s (Kaufeld and Betz): the same number as our count, with other quadratures;
# - ours: the count, and the bound without quadrature.
# Usage: julia -t auto --project=. scripts/entry_count/other_methods.jl <results of scenes.jl run, *.json> [table, *.json]
using JSON, LinearAlgebra, Printf, RiskPlanning, StaticArrays, Statistics
using RiskPlanning.ErrorModels: error_moments, initial_variances, transition
using RiskPlanning.GaussianIntegrals: gauss_nodes, normal_cdf, normal_pdf, normal_mass
using RiskPlanning.Geometry: edge, outer_normal
include("random_scenes.jl")

const DT = 0.1
"Instants every `DT` seconds and the plan there."
function instants(path)
	times = range(0, path[end][3]; length = ceil(Int, path[end][3] / DT) + 1)
	return times, map(times) do t
		k = clamp(searchsortedlast(path, t; by = x -> x isa Number ? x : x[3]), 1, length(path) - 1)
		s = (t - path[k][3]) / (path[k + 1][3] - path[k][3])
		SVector(path[k][1], path[k][2]) + s * SVector(path[k + 1][1] - path[k][1], path[k + 1][2] - path[k][2])
	end
end

"Probability that a centred isotropic Gaussian of standard deviation `s` lies in the convex polygon `S + g`."
function inside(S, g, s)
	xs = [v[1] + g[1] for v in S.vertices]
	lo, hi = max(minimum(xs), -8s), min(maximum(xs), 8s)
	hi > lo || return 0.0
	nodes, weights = gauss_nodes(Val(24))
	total = 0.0
	for (u, w) in zip(nodes, weights)
		x = lo + (hi - lo) * u
		bottom, top = Inf, -Inf
		for k in eachindex(S.vertices)
			a, b = edge(S, k) .+ Ref(g)
			min(a[1], b[1]) <= x <= max(a[1], b[1]) && a[1] != b[1] || continue
			y = a[2] + (x - a[1]) / (b[1] - a[1]) * (b[2] - a[2])
			bottom, top = min(bottom, y), max(top, y)
		end
		top > bottom && (total += w * (hi - lo) * normal_pdf(x / s) / s * normal_mass(bottom / s, top / s))
	end
	return total
end
"Distance and normal of the side of `S + g` behind which a centred isotropic Gaussian lies least: `z` standard deviations away."
best_side(S, g) = argmax(h -> h[2], map(k -> ((a, b) = edge(S, k); n = outer_normal(b - a); (n, -dot(a + g, n))), eachindex(S.vertices)))

function overlap_sum(scene, path; probability = inside)
	sets = map(o -> minkowski_difference(scene.robot.shape, o.shape), scene.obstacles)
	times, places = instants(path)
	P = [probability(S, x - nominal_position(o.motion, t), sqrt(error_moments(scene.robot.error, t).ww[1, 1] + error_moments(o.error, t).ww[1, 1]))
		for (t, x) in zip(times, places), (S, o) in zip(sets, scene.obstacles)]
	return sum(P), 1 - prod(1 .- P), maximum(P)
end
half_plane(S, g, s) = ((_, d) = best_side(S, g); normal_cdf(-d / s))

"Joint law of all errors, truncated after every instant to the half planes in which the robot is free."
function conditional(scene, path)
	models = (scene.robot.error, map(o -> o.error, scene.obstacles)...)
	n = 4length(models) # (x, y, vx, vy) for each
	I2 = Matrix(1.0I, 2, 2)
	F, Q, C, m = zeros(n, n), zeros(n, n), zeros(n, n), zeros(n)
	times, places = instants(path)
	h = step(times)
	for (k, e) in enumerate(models)
		r = (4k - 3):4k
		(f, l), (p, v) = transition(e, h), initial_variances(e)
		F[r, r], Q[r, r], C[r, r] = kron(f, I2), kron(l * l', I2), kron([p 0; 0 v], I2)
	end
	sets = map(o -> minkowski_difference(scene.robot.shape, o.shape), scene.obstacles)
	free = 1.0
	for (i, (t, x)) in enumerate(zip(times, places))
		i > 1 && ((m, C) = (F * m, F * C * F' + Q))
		for (j, (S, o)) in enumerate(zip(sets, scene.obstacles))
			# error of the obstacle minus that of the robot, which must stay out of `S + g`
			H = zeros(2, n)
			H[:, 1:2], H[:, (4j + 1):(4j + 2)] = -I2, I2
			N, d = best_side(S, x - nominal_position(o.motion, t) - SVector{2}(H * m))
			a = H' * N # free if a'(z - m) > -d
			s = sqrt(dot(a, C * a))
			α = -d / s
			keep = normal_cdf(-α)
			free *= keep
			λ = normal_pdf(α) / max(keep, 1e-12)
			Ca = C * a / s
			m += Ca * λ
			C -= Ca * Ca' * λ * (λ - α)
		end
	end
	return 1 - free
end

function crossing_rate(scene, path)
	sets = map(o -> Boundary(minkowski_difference(scene.robot.shape, o.shape)), scene.obstacles)
	times, places = instants(path)
	total = 0.0
	for i in 1:(length(times) - 1), (S, o) in zip(sets, scene.obstacles) # the middle of each interval
		t, g, v = (times[i] + times[i + 1]) / 2, (places[i] + places[i + 1]) / 2, (places[i + 1] - places[i]) / step(times)
		total += step(times) * entry_rate(GaussPoints{51}(), joint_covariance(scene.robot.error, o.error, t), S, g - nominal_position(o.motion, t), v - o.motion.velocity)
	end
	return total
end

const METHODS = ("sum over instants" => (s, p) -> overlap_sum(s, p)[1], "independent instants" => (s, p) -> overlap_sum(s, p)[2], "worst instant" => (s, p) -> overlap_sum(s, p)[3],
	"half planes, sum" => (s, p) -> overlap_sum(s, p; probability = half_plane)[1], "conditional (Patil)" => conditional, "crossing rate, 51 points" => crossing_rate,
	"count" => (s, p) -> entry_count(EntryCountCost(s), p), "bound without quadrature" => (s, p) -> sum(collision_bound(s, p)))

if abspath(PROGRAM_FILE) == @__FILE__
	rows, scenes = JSON.parsefile(ARGS[1])["scenes"], first.(paper_scenes())
	table = Dict{String, Any}[]
	for plans in ("count", "rd")
		println("plans of: ", plans)
		paths = [[SVector{3, Float64}(x) for x in r[plans]["path"]] for r in rows]
		P = [r[plans]["P"] for r in rows]
		for (name, f) in METHODS
			f(scenes[1], paths[1])
			ratio, ms = zeros(length(rows)), zeros(length(rows))
			for k in eachindex(rows)
				ms[k] = 1e3minimum(@elapsed(ratio[k] = f(scenes[k], paths[k]) / P[k]) for _ in 1:3)
			end
			r = Dict("plans" => plans, "method" => name, "median" => median(ratio), "low" => quantile(ratio, 0.05), "high" => quantile(ratio, 0.95), "min" => minimum(ratio), "max" => maximum(ratio), "ms" => median(ms))
			@printf("  %-26s median %7.3f   5%% %7.3f   95%% %7.3f   min %7.3f   max %8.3f   %8.3f ms\n", name, r["median"], r["low"], r["high"], r["min"], r["max"], r["ms"])
			push!(table, r)
		end
	end
	length(ARGS) < 2 || open(io -> JSON.print(io, table, 1), ARGS[2], "w")
end
