# julia --project=. -t4 scripts/benchmarks/bicycle_kernels.jl
include("bicycle.jl")
using SLEEFPirates: SLEEFPirates, Vec
using InteractiveUtils: code_native

# Four independent samples. Keep the scalar reference branches for small angles.
function vector_half(x)
	s, c = SLEEFPirates.sincos(x / 2)
	small = abs(x) < 0.01
	safe = ifelse(small, one(s), s)
	return ifelse(small, 1 - x^2 / 12, x * c / (2safe))
end
vector_phi(x) = SLEEFPirates.exp(-x^2 / 2) * RiskPlanning.GaussianIntegrals.INV_SQRT2PI
scalar_half(x) = RiskPlanning.PoseEntryCount._half_cotangent(x)[1]
const GI = RiskPlanning.GaussianIntegrals

# Preserve the erfcx tail branch when the direct positive-part formula cancels.
function vector_psi(x)
	density = Tuple(vector_phi(x))
	values = Tuple(x)
	result = ntuple(Val(4)) do i
		z = values[i]
		z > -5 ? z * GI.normal_cdf(z) + density[i] : density[i] * GI._psi_tail(-z)
	end
	return Vec(result...)
end

function vector_map!(out, f::F, xs) where {F}
	map!(f, reinterpret(Vec{4, Float64}, out), reinterpret(Vec{4, Float64}, xs))
	return sum(out)
end

function compare_math(name, f::F, vf::V, xs) where {F, V}
	ref, out = f.(xs), similar(xs)
	vector_map!(out, vf, xs)
	relative = maximum(abs.(out .- ref) ./ max.(abs.(ref), floatmin(Float64)))
	@show name relative maximum(abs, out .- ref)
	@assert relative < 1e-12
	measure("$name scalar", 100) do
		sum(map!(f, out, xs))
	end
	measure("$name vector", 100) do
		vector_map!(out, vf, xs)
	end
	asm = sprint(io -> code_native(io, vf, (Vec{4, Float64},)))
	@show occursin(r"v(mul|add|sub|fmadd[0-9]+)pd", asm)
end

function compare_paths()
	s, p, m = problem(cases()[7])
	moving = ntuple(i -> walker(SVector(2.0i, 0.0), SVector(0.0, 0.35)), 16)
	many = Scene(s.robot, moving)
	measure("16 walkers", 3) do
		first(pose_entry_count(ContactLines(), many, p, m))
	end
	box = still(SVector(2.0, 1.0); shape = box_polygon(0.5, 0.5))
	mixed = Scene(s.robot, (s.obstacles..., box))
	paths = [ArcPath(p.start, 1.0 + i / 100, p.arcs) for i in 1:24]
	score(threaded) = pose_entry_counts(ContactLines(), mixed, paths, m; threaded)
	@show @elapsed score(false)
	@assert score(true) == score(false)
	for parallel in (false, true)
		measure("24 paths threaded=$parallel", 1) do
			sum(first, score(parallel))
		end
	end
end

compare_math("Gaussian", RiskPlanning.GaussianIntegrals.normal_pdf, vector_phi, collect(range(-37, 37; length = 4096)))
compare_math("positive part", GI.mean_positive_part, vector_psi, collect(range(-37, 37; length = 4096)))
compare_math("half cotangent", scalar_half, vector_half, collect(range(-3, 3; length = 4096)))
compare_paths()

# Count candidate straight features before and after the heading and distance tests.
# A convex polygon's active corner cones form a cyclic run around the support vertex.
const PEC = RiskPlanning.PoseEntryCount
function contact_stats(scene, path, initial)
	targets = PEC._targets(ContactLines(), scene)
	all_pairs = candidates = feasible = skipped = encounters = 0
	PEC.walk_path(scene.robot.error, path, initial, Val(6), 0.5) do pose, v, κ, m, t
		for (o, g) in targets
			c = PEC.Encounter(scene.robot.error, pose, v, κ, m, o, t)
			encounters += 1
			if PEC._distant(c, g.reach)
				skipped += 1
				continue
			end
			mean, std = PEC._heading(c)
			window = (max(mean - 7std, -3.0), min(mean + 7std, 3.0))
			R = rotation(pose[3])'
			for cone in g.a.cones
				candidates += 2length(PEC._candidate_corners(g.starts, g.b.cones[1][1], cone, pose[3], window))
			end
			for i in eachindex(g.a.cones), j in eachindex(g.b.cones)
				a = g.a.sides[i].angle + π + pose[3]
				b = PEC._seen_side(R, c.offset, g.b.sides[j]).angle
				for interval in (PEC._meets(g.b.cones[j], a), PEC._against(g.a.cones[i], b))
					lo, hi = PEC._common(interval, window)
					feasible += hi > lo
					all_pairs += 1
				end
			end
		end
		return 0.0
	end
	return (; encounters, skipped, all_pairs, candidates, feasible)
end

for (i, case) in enumerate(cases())
	println("case ", i, " ", contact_stats(problem(case)...))
end

function compare_sweep()
	s, p, m = problem(cases()[7])
	obstacles = ntuple(i -> walker(SVector(2.0i, 0.0), SVector(0.0, 0.35)), 16)
	scene = Scene(s.robot, obstacles)
	@show contact_stats(scene, p, m)
	# Measure the extra work of a separate sweep. Enclose each arc in a ball
	# around its start and bound the spread at every actual quadrature node.
	function sweep()
		time, pose, moments = 0.0, p.start, m
		total = 0.0
		for arc in p.arcs
			leg = ArcPath(pose, p.speeds[1], [arc])
			spread = 0.0
			_, next = PEC.walk_path(s.robot.error, leg, moments, Val(6), 0.5) do _, _, _, here, _
				P, μ = here.cov, here.mean
				spread = max(spread, abs(μ[1]) + abs(μ[2]) + 12sqrt(max(P[1, 1], P[2, 2]) + abs(P[1, 2])))
				return 0.0
			end
			t1 = time + duration(leg)
			function nearby(o)
				d = nominal_position(o.motion, time) - pose[SVector(1, 2)]
				reach = PEC.bounding_radius(s.robot.shape) + PEC.bounding_radius(o.shape)
				radius = reach + spread + arc.length + duration(leg) * norm(o.motion.velocity)
				return norm(d) <= radius + 12sqrt(error_moments(o.error, t1).ww[1, 1])
			end
			active = filter(nearby, obstacles)
			if !isempty(active)
				total += first(pose_entry_count(ContactLines(), Scene(s.robot, active), leg, moments; t0 = time))
			end
			time, pose, moments = t1, end_pose(pose, leg.arcs), next
		end
		return total
	end
	@assert sweep() ≈ first(pose_entry_count(ContactLines(), scene, p, m))
	measure(sweep, "16 walkers + sweep", 3)
end

compare_sweep()

# Clip straight contacts four at a time. Full-circle point cones have infinite
# endpoints, so those and irregular polygon sizes use the scalar intersection.
@inline function packed_intervals(f::F, features::NTuple{N}, range, finite) where {F, N}
	if !finite || N % 4 != 0 || N > 16
		return map(x -> PEC._common(f(x), range), features)
	end
	blocks = ntuple(Val(N ÷ 4)) do k
		bounds = ntuple(i -> f(features[4(k - 1) + i]), Val(4))
		lo = Vec(map(first, bounds)...)
		hi = Vec(map(last, bounds)...)
		shift = 2π * round(((range[1] + range[2]) - (lo + hi)) / 4π)
		left = Tuple(max(lo + shift, range[1]))
		right = Tuple(min(hi + shift, range[2]))
		return ntuple(i -> (left[i], right[i]), Val(4))
	end
	return ntuple(i -> blocks[(i - 1) ÷ 4 + 1][(i - 1) % 4 + 1], Val(N))
end

# Compare two ways of finding active corner IDs for one straight side.
function compare_masks()
	cones = PEC._features(PERSON, 0.0).cones
	ordered = sort(collect(eachindex(cones)); by = i -> cones[i][1])
	starts = [cones[i][1] for i in ordered]
	window = (-0.3, 0.3)
	angles = collect(range(-9.0, 9.0; length = 1024))
	function sweep(angle)
		x = starts[1] + mod(angle + window[1] - starts[1], 2π)
		k = searchsortedlast(starts, x)
		mask = UInt64(0)
		for _ in eachindex(ordered)
			id = ordered[k]
			lo, hi = PEC._common(PEC._meets(cones[id], angle), window)
			hi > lo || break
			mask |= UInt64(1) << (id - 1)
			k = k == length(ordered) ? 1 : k + 1
		end
		return mask
	end
	function packed(angle)
		bounds = packed_intervals(cone -> PEC._meets(cone, angle), cones, window, true)
		mask = UInt64(0)
		for i in eachindex(bounds)
			lo, hi = bounds[i]
			mask |= UInt64(hi > lo) << (i - 1)
		end
		return mask
	end
	@assert sweep.(angles) == packed.(angles)
	for (label, f) in (("cyclic", sweep), ("four lanes", packed))
		measure(label, 100) do
			sum(f, angles)
		end
	end
end

compare_masks()
