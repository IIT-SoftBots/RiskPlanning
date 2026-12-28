"""
Planning in space-time on a random graph. Every edge goes forward in time, so the graph has no cycles and one sweep
over the vertices in order of time gives the best path in the graph: no priority queue and no rewiring.
"""
module SpaceTimePlanner

using ..Geometry
using ..Dynamics
using ..CollisionChecking
using ..EntryCount
using ..PlanningCore
using LinearAlgebra
using NearestNeighbors
using OhMyThreads
using Optim
using Random
using StaticArrays

export SpaceTimeGraph, refine_path

"""
	SpaceTimeGraph(; n_samples = 3000, goal_fraction = 0.02, seed = nothing)

Planner for a cost that depends on the time of travel. Samples `n_samples` states `(x, y, t)` in the workspace, a
fraction of them at the centre of the goal, and connects two states if the second can be reached from the first within
the speed limit and the reach of `BoundedSpeed`. Vertices of the same time slab are processed in parallel.
"""
Base.@kwdef struct SpaceTimeGraph <: AbstractPlanner
	n_samples::Int = 3000
	goal_fraction::Float64 = 0.02
	seed::Union{Nothing, Int} = nothing
end

function PlanningCore.plan!(
	planner::SpaceTimeGraph,
	problem::PlanningProblem{3, T, GS, WS, CC, BVP},
	finder_factory = nothing,
) where {T, GS, WS, CC, BVP}
	start_time = time()
	rng = planner.seed === nothing ? Xoshiro() : Xoshiro(planner.seed)
	limits = problem.bvp.constraints
	W = problem.workspace
	goal = problem.goal.region.c
	states = [problem.start]
	sizehint!(states, planner.n_samples + 1)
	for i in 1:planner.n_samples
		u = W.lo + (W.hi - W.lo) .* rand(rng, SVector{3, T})
		x = i <= planner.goal_fraction * planner.n_samples ? SVector(goal[1], goal[2], u[3]) : u
		is_free_state(problem.checker, x) && push!(states, x)
	end
	sort!(view(states, 2:length(states)); by = x -> x[3])

	# possible parents lie in a cone of height `reach` behind a state: search the ball around it, in units of time
	scale = SVector(1 / limits.vmax, 1 / limits.vmax, one(T))
	index = KDTree([x .* scale for x in states])
	n = length(states)
	parents = tmap(1:n) do j
		x = states[j]
		back = limits.reach
		c = (x - SVector(zero(T), zero(T), back / 2)) .* scale
		near = inrange(index, c, back * sqrt(T(5)) / 2)
		out = Tuple{Int, T}[]
		for i in near
			d = x - states[i]
			0 < d[3] <= back && d[1]^2 + d[2]^2 <= (limits.vmax * d[3])^2 || continue
			is_free_motion(problem.checker, states[i], x) || continue
			push!(out, (i, problem.bvp.cost(states[i], x)))
		end
		out
	end

	costs = fill(T(Inf), n)
	costs[1] = zero(T)
	best = zeros(Int, n)
	for j in 2:n, (i, c) in parents[j]
		if costs[i] + c < costs[j]
			costs[j], best[j] = costs[i] + c, i
		end
	end

	# hand back the reached part of the graph as a tree
	tree = PlanningTree(n)
	id = zeros(Int, n)
	id[1] = 1
	kept = [problem.start]
	kept_costs = [zero(T)]
	for j in 2:n
		isfinite(costs[j]) || continue
		id[j] = tree_add_node!(tree, id[best[j]])
		push!(kept, states[j])
		push!(kept_costs, costs[j])
	end
	at_goal = [k for k in eachindex(kept) if hypot(kept[k][1] - goal[1], kept[k][2] - goal[2]) <= problem.goal.region.r]
	history = Tuple{Int, T, T}[]
	if isempty(at_goal)
		return PlannerSolution(:failed, SVector{3, T}[], T(Inf), T(Inf), tree, kept, Int[], kept_costs, time() - start_time, nothing, "SpaceTimeGraph", nothing, history)
	end
	k = at_goal[argmin(kept_costs[at_goal])]
	indices = [k]
	while indices[end] != 1
		push!(indices, tree_get_parent(tree, indices[end]))
	end
	reverse!(indices)
	path = kept[indices]
	len = sum(hypot(b[1] - a[1], b[2] - a[2]) for (a, b) in zip(path, path[2:end]))
	elapsed = time() - start_time
	push!(history, (planner.n_samples, elapsed, kept_costs[k]))
	return PlannerSolution(:success, path, kept_costs[k], len, tree, kept, indices, kept_costs, elapsed, nothing, "SpaceTimeGraph", nothing, history)
end

_path_time(t::Number) = t
_path_time(state::SVector{3}) = state[3]

"""
	refine_path(cost, path, vmax; edges = 20, iterations = 300) -> (path, value)

Improve a path of states `(x, y, t)`: a polyline with `edges` pieces of equal duration, whose interior points and
arrival time are optimised together with L-BFGS. The speed limit is a penalty. Gradients are
central differences of the edge costs; each cost depends on two points only, so the whole path is never recomputed.
"""
function refine_path(cost, path::AbstractVector{SVector{3, T}}, vmax; edges::Int = 20, iterations::Int = 300) where {T}
	t0, t1 = path[1][3], path[end][3]
	at(t) = begin
		i = clamp(searchsortedlast(path, t; by = _path_time), 1, length(path) - 1)
		s = (t - path[i][3]) / (path[i + 1][3] - path[i][3])
		path[i] + s * (path[i + 1] - path[i])
	end
	pts = [at(t0 + (t1 - t0) * k / edges) for k in 0:edges]
	a, b = pts[1], pts[end]
	z0 = vcat((SVector(p[1], p[2]) for p in pts[2:(end - 1)])..., t1 - t0)
	point(z, k) = k == 0 ? SVector(a[1], a[2]) : k == edges ? SVector(b[1], b[2]) : SVector(z[2k - 1], z[2k])
	function piece(p, q, D, k)
		dt = D / edges
		v = norm(q - p) / dt
		return cost(SVector(p[1], p[2], t0 + k * dt), SVector(q[1], q[2], t0 + (k + 1) * dt)) + 5 * max(v - vmax, 0)^2
	end
	smooth(p, q, r, D) = 2e-5 * sum(abs2, p - 2q + r) / (D / edges)^4
	total(z) = sum(piece(point(z, k), point(z, k + 1), z[end], k) for k in 0:(edges - 1)) +
		sum(smooth(point(z, k - 1), point(z, k), point(z, k + 1), z[end]) for k in 1:(edges - 1))
	ε = 1e-6
	function gradient!(G, z)
		D = z[end]
		fill!(G, 0)
		e = (SVector(ε, 0.0), SVector(0.0, ε))
		for k in 0:(edges - 1)
			p, q = point(z, k), point(z, k + 1)
			for i in 1:2
				k > 0 && (G[2k - 2 + i] += (piece(p + e[i], q, D, k) - piece(p - e[i], q, D, k)) / 2ε)
				k + 1 < edges && (G[2k + i] += (piece(p, q + e[i], D, k) - piece(p, q - e[i], D, k)) / 2ε)
			end
			G[end] += (piece(p, q, D + ε, k) - piece(p, q, D - ε, k)) / 2ε
		end
		for k in 1:(edges - 1)
			p, q, r = point(z, k - 1), point(z, k), point(z, k + 1)
			g = 4e-5 * (p - 2q + r) / (D / edges)^4
			for i in 1:2
				k > 1 && (G[2k - 4 + i] += g[i])
				G[2k - 2 + i] -= 2g[i]
				k + 1 < edges && (G[2k + i] += g[i])
			end
			G[end] -= 4 * smooth(p, q, r, D) / D
		end
		return G
	end
	lower = [fill(-Inf, 2edges - 2); 0.3 * (t1 - t0)]
	upper = [fill(Inf, 2edges - 2); 3.0 * (t1 - t0)]
	z = _bounded_lbfgs(total, gradient!, z0, lower, upper, iterations)
	D = z[end]
	refined = [SVector(point(z, k)[1], point(z, k)[2], t0 + D * k / edges) for k in 0:edges]
	return refined, sum(cost(refined[k], refined[k + 1]) for k in 1:edges)
end

function _bounded_lbfgs(f, g!, z0, lower, upper, iterations)
	# the arrival time stays far from its bounds in practice, so a guard in the objective is enough
	h(z) = lower[end] < z[end] < upper[end] ? f(z) : Inf
	return Optim.minimizer(optimize(h, g!, z0, LBFGS(), Optim.Options(; iterations)))
end

end # module SpaceTimePlanner
