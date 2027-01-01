# Plans for a scene of random_scenes.jl on random graphs in space and time, with three costs for the search:
# Risk Density, one point per side, and the full entry count.
using LinearAlgebra, NearestNeighbors
using RiskPlanning.Geometry: edge, outer_normal
include("random_scenes.jl")

const VMAX, λ, REACH, HORIZON = 1.5, 0.01, 2.0, 14.0
const REGION = AxisAlignedBox(SVector(-0.5, -4.5), SVector(10.5, 4.5)) # of the reference point of the robot
"Refinement within the region and the horizon of the graphs."
refined_path(cost, path) = refine_path(cost, path, VMAX; workspace = REGION, horizon = HORIZON)

"""
A cost plus a penalty while the nominal bodies overlap. Risk Density and one point per side need it: next to an obstacle
that is known well their values are tiny even when the bodies touch, and nothing keeps a path from cutting a corner.
"""
struct NoOverlap{C, S, M} <: CostFunctional
	cost::C
	sets::S
	motions::M
end
NoOverlap(cost, scene::Scene) = NoOverlap(cost, map(o -> minkowski_difference(scene.robot.shape, o.shape), scene.obstacles), map(o -> o.motion, scene.obstacles))
function (c::NoOverlap)(a::SVector{3}, b::SVector{3})
	dt = b[3] - a[3]
	penalty = 0.0
	for s in (0.07, 0.33, 0.67, 0.93), (set, motion) in zip(c.sets, c.motions)
		x = a + s * (b - a)
		z = nominal_position(motion, x[3]) - SVector(x[1], x[2])
		depth = minimum(edge_depth(set, k, z) for k in eachindex(set.vertices))
		penalty += depth > 0 ? (1 + 10depth) * dt / 4 : 0.0
	end
	return c.cost(a, b) + penalty
end
edge_depth(set, k, z) = ((p, q) = edge(set, k); dot(p - z, outer_normal(q - p)))

search_costs(scene) = (
	rd = NoOverlap(EntryCountCost(scene, λ; rule = FirstOrder()), scene),
	mid = NoOverlap(EntryCountCost(scene, λ; rule = OnePoint()), scene),
	count = EntryCountCost(scene, λ; rule = UpperBound()), # exact here, because the covariances are isotropic
)

planning_problem(cost; vmax = VMAX, reach = REACH, horizon = HORIZON) = PlanningProblem(SVector(0.0, 0.0, 0.0), GoalState(SVector(GOAL..., 0.0), 1e-9), AxisAlignedBox(SVector(REGION.lo..., 0.0), SVector(REGION.hi..., horizon)),
	CollisionChecker(AxisAlignedBox{3, Float64}[]), SteeringBVP(SingleIntegratorDynamics{2}(), cost, BoundedSpeed(vmax, reach)))
"Best path on one random graph."
best_path(cost, seed, n) = plan!(SpaceTimeGraph(n_samples = n, seed = seed, sampler = SpaceTimeSampler(goal_bias = 0.03)), planning_problem(cost)).path

"Does the step from `a` to `b` cross the ray that leaves the obstacle downwards? `1` to the right, `-1` to the left."
function crossing(o, a, b)
	p = SVector(a[1], a[2]) - nominal_position(o.motion, a[3])
	q = SVector(b[1], b[2]) - nominal_position(o.motion, b[3])
	(p[1] < 0) == (q[1] < 0) && return Int8(0)
	return p[2] - p[1] * (q[2] - p[2]) / (q[1] - p[1]) < 0 ? Int8(q[1] >= 0 ? 1 : -1) : Int8(0)
end
"On which side a path passes each obstacle."
sides(scene, path) = map(o -> sum(crossing(o, path[i], path[i + 1]) for i in 1:(length(path) - 1)), scene.obstacles)

"""
	paths_by_side(scene, cost, seed, n; keep = 6) -> [(cost, path), ...]

Best path of every way of passing the obstacles, on one random graph and the best first. A vertex keeps up to `keep`
labels: the cost of the best path that arrives with given crossing numbers.
"""
function paths_by_side(scene, cost, seed, n; keep = 6)
	states, parents = _graph(cost, seed, n)
	K = length(scene.obstacles)
	labels = [Tuple{Float64, NTuple{K, Int8}, Int, Int}[] for _ in states]
	push!(labels[1], (0.0, ntuple(_ -> Int8(0), K), 0, 0))
	for j in 2:length(states)
		for (i, c) in parents[j]
			isempty(labels[i]) && continue
			length(labels[j]) == keep && labels[i][1][1] + c >= labels[j][end][1] && continue
			s = map(o -> crossing(o, states[i], states[j]), scene.obstacles)
			for (m, (ci, si, _, _)) in enumerate(labels[i])
				_insert!(labels[j], (ci + c, si .+ s, i, m), keep)
			end
		end
	end
	best = Dict{NTuple{K, Int8}, Tuple{Float64, Int, Int}}()
	for j in eachindex(states), (m, l) in enumerate(labels[j])
		SVector(states[j][1], states[j][2]) == GOAL || continue
		haskey(best, l[2]) && best[l[2]][1] <= l[1] || (best[l[2]] = (l[1], j, m))
	end
	return [(c, _trace(states, labels, j, m)) for (c, j, m) in sort!(collect(values(best)))]
end
"States in order of time, and for each its possible parents with the cost of the edge. The costs are computed in parallel."
function _graph(cost, seed, n)
	rng = Xoshiro(seed)
	states = [SVector(0.0, 0.0, 0.0)]
	for i in 1:n
		push!(states, i <= 0.03n ? SVector(GOAL..., HORIZON * rand(rng)) : SVector(11rand(rng) - 0.5, 9rand(rng) - 4.5, HORIZON * rand(rng)))
	end
	sort!(states; by = x -> x[3])
	scale = SVector(1 / VMAX, 1 / VMAX, 1.0)
	index = KDTree([x .* scale for x in states])
	parents = [Tuple{Int, Float64}[] for _ in states]
	Threads.@threads :dynamic for j in eachindex(states)
		x = states[j]
		for i in inrange(index, (x - SVector(0, 0, REACH / 2)) .* scale, REACH * sqrt(5) / 2)
			d = x - states[i]
			0 < d[3] <= REACH && d[1]^2 + d[2]^2 <= (VMAX * d[3])^2 && push!(parents[j], (i, cost(states[i], x)))
		end
	end
	return states, parents
end
"Keep the best label for each way of passing the obstacles, and at most `keep` of them."
function _insert!(L, new, keep)
	k = findfirst(l -> l[2] == new[2], L)
	if k === nothing
		push!(L, new)
	elseif new[1] < L[k][1]
		L[k] = new
	else
		return nothing
	end
	sort!(L; by = first)
	length(L) > keep && pop!(L)
	return nothing
end
function _trace(states, labels, j, m)
	path = [states[j]]
	while j != 1
		_, _, j, m = labels[j][m]
		push!(path, states[j])
	end
	return reverse!(path)
end

"The best plan after the first `most` ways of passing the obstacles have been refined, and which one it was."
function refine_classes(cost, classes; most = 8)
	m = min(most, length(classes))
	plans = Vector{Any}(undef, m)
	Threads.@threads :dynamic for k in 1:m
		plans[k] = refined_path(cost, classes[k][2])
	end
	winner = argmin([p[2] for p in plans])
	return plans[winner][1], winner
end
