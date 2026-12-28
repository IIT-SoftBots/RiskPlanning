"Local improvement of a path that a planner has found."
module PathRefinement

using ..Geometry
using ..PathObjectives
using ..PathObjectives: slopes, refinement_scale
using ForwardDiff
using LBFGSB: lbfgsb
using LinearAlgebra
using StaticArrays

export refine_path

"""
	refine_path(cost, path, vmax; objective = EdgeCosts(), workspace = nothing, horizon = Inf, edges = 20,
		iterations = 1000, memory = 80) -> (path, value)

Improve a path of states `(x, y, t)`: a polyline with `edges` pieces of equal duration, whose interior points and
arrival time are optimised together with L-BFGS-B. The points stay in the box `workspace` and the arrival before `horizon`:
both are bounds of the variables, so they hold exactly. The speed limit joins two points and is a penalty.

Each cost depends on two points and the duration only, so its exact gradient by forward differentiation costs about two
evaluations and the whole path is never recomputed. With `objective = SoftRiskLimit(...)` the path is improved for that
objective, and `value` is its value.
"""
function refine_path(cost, path::AbstractVector{SVector{3, Float64}}, vmax; objective::AbstractPathObjective = EdgeCosts(),
	workspace::Union{Nothing, AxisAlignedBox{2}} = nothing, horizon = Inf, edges::Int = 20, iterations::Int = 1000, memory::Int = 80)
	points = _evenly_spaced(path, edges)
	chain = Chain(cost, points[1], points[end], Float64(vmax), edges)
	duration = path[end][3] - path[1][3]
	z0 = vcat((SVector(p[1], p[2]) for p in points[2:(end - 1)])..., duration)
	lower, upper = _bounds(workspace, edges, duration, horizon - path[1][3])
	scale = refinement_scale(objective)
	value(z) = scale * path_value(objective, _accumulated(chain, z), z[end]) + _too_fast(chain, z) + _roughness(chain, z)
	function gradient!(G, z)
		# the objective acts on the gradient like a price of the edge costs at this path
		price, per_second = scale .* slopes(objective, () -> _accumulated(chain, z), z[end])
		return _add_roughness_gradient!(_edge_gradients!(G, chain, z, price, per_second), chain, z)
	end
	_, z = lbfgsb(value, gradient!, clamp.(z0, lower, upper); lb = lower, ub = upper, m = memory, factr = 10.0, pgtol = 1e-8,
		iprint = -1, maxfun = 2iterations, maxiter = iterations)
	refined = [SVector(_point(chain, z, k)..., chain.start[3] + z[end] * k / edges) for k in 0:edges]
	return refined, path_value(objective, _accumulated(chain, z), z[end])
end

"States at equal steps in time along a path."
function _evenly_spaced(path, edges)
	t0, t1 = path[1][3], path[end][3]
	return map(0:edges) do k
		t = t0 + (t1 - t0) * k / edges
		i = clamp(searchsortedlast(path, t; by = _time), 1, length(path) - 1)
		path[i] + (t - path[i][3]) / (path[i + 1][3] - path[i][3]) * (path[i + 1] - path[i])
	end
end
_time(t::Number) = t
_time(state::SVector{3}) = state[3]

"Bounds of the variables: the box for each point, and the duration within a factor of the first one and before the horizon."
function _bounds(workspace, edges, duration, longest)
	longest > 0 || throw(ArgumentError("the horizon is before the start of the path"))
	lo, hi = workspace === nothing ? (SVector(-Inf, -Inf), SVector(Inf, Inf)) : (workspace.lo, workspace.hi)
	latest = min(3duration, longest)
	return [repeat(collect(Float64, lo), edges - 1); min(0.3duration, latest)], [repeat(collect(Float64, hi), edges - 1); latest]
end

# --- The path as a chain of edges ---

"""
A polyline between two fixed states. Its variables are `z = (x₁, y₁, x₂, y₂, ..., duration)`: the interior points, and the
time for all `edges` together.
"""
struct Chain{C}
	cost::C
	start::SVector{3, Float64}
	goal::SVector{3, Float64}
	vmax::Float64
	edges::Int
end
_point(c::Chain, z, k) = k == 0 ? c.start[SVector(1, 2)] : k == c.edges ? c.goal[SVector(1, 2)] : SVector(z[2k - 1], z[2k])

"What edge `k` depends on: its two end points and the duration of the path."
_edge_variables(c::Chain, z, k) = vcat(_point(c, z, k), _point(c, z, k + 1), SVector(z[end]))
"Where these are among the variables of the chain; `0` for a fixed point."
_edge_places(c::Chain, k) = (_place(c, k)..., _place(c, k + 1)..., 2c.edges - 1)
_place(c::Chain, k) = 0 < k < c.edges ? (2k - 1, 2k) : (0, 0)

function _edge_cost(c::Chain, k, v)
	dt = v[5] / c.edges
	return c.cost(SVector(v[1], v[2], c.start[3] + k * dt), SVector(v[3], v[4], c.start[3] + (k + 1) * dt))
end
function _edge_too_fast(c::Chain, v)
	squared = ((v[3] - v[1])^2 + (v[4] - v[2])^2) * (c.edges / v[5])^2
	return squared > c.vmax^2 ? 5 * (sqrt(squared) - c.vmax)^2 : zero(squared)
end
_accumulated(c::Chain, z) = sum(_edge_cost(c, k, _edge_variables(c, z, k)) for k in 0:(c.edges - 1))
_too_fast(c::Chain, z) = sum(_edge_too_fast(c, _edge_variables(c, z, k)) for k in 0:(c.edges - 1))

"Gradient of `price * (edge costs) + per_second * duration + (speed penalty)`."
function _edge_gradients!(G, c::Chain, z, price, per_second)
	fill!(G, 0)
	G[end] = per_second
	for k in 0:(c.edges - 1)
		slope = ForwardDiff.gradient(v -> price * _edge_cost(c, k, v) + _edge_too_fast(c, v), _edge_variables(c, z, k))
		for (i, place) in enumerate(_edge_places(c, k))
			place > 0 && (G[place] += slope[i])
		end
	end
	return G
end

"Small price on the accelerations, which settles where the points lie if nothing else does."
_roughness(c::Chain, z) = 2e-5 * sum(sum(abs2, _bend(c, z, k)) for k in 1:(c.edges - 1)) / (z[end] / c.edges)^4
_bend(c::Chain, z, k) = _point(c, z, k - 1) - 2 * _point(c, z, k) + _point(c, z, k + 1)
function _add_roughness_gradient!(G, c::Chain, z)
	for k in 1:(c.edges - 1)
		slope = 4e-5 * _bend(c, z, k) / (z[end] / c.edges)^4
		for (point, weight) in ((k - 1, 1), (k, -2), (k + 1, 1)), (i, place) in enumerate(_place(c, point))
			place > 0 && (G[place] += weight * slope[i])
		end
	end
	G[end] -= 4 * _roughness(c, z) / z[end]
	return G
end

end # module PathRefinement
