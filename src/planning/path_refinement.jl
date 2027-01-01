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
	t0, duration = path[1][3], path[end][3] - path[1][3]
	horizon > t0 || throw(ArgumentError("the horizon is before the start of the path"))
	states = [_state_at(path, t0 + duration * k / edges) for k in 0:edges]
	chain = Chain(cost, states[1], states[end], Float64(vmax), edges)
	z0 = vcat((_place(x) for x in states[2:(end - 1)])..., duration)
	lo, hi = workspace === nothing ? ([-Inf, -Inf], [Inf, Inf]) : (Vector(workspace.lo), Vector(workspace.hi))
	latest = min(3duration, horizon - t0)
	lower, upper = [repeat(lo, edges - 1); min(0.3duration, latest)], [repeat(hi, edges - 1); latest]

	# sum over the edges or the corners of the path of a term that depends on the points `k .+ near` and the duration
	along(f, z, near) = sum(k -> f(k, _variables(chain, z, k .+ near)), (-first(near)):(edges - last(near)))
	accumulated(z) = along((k, v) -> _edge_cost(chain, k, v), z, (0, 1))
	scale = refinement_scale(objective)
	value(z) = scale * path_value(objective, accumulated(z), z[end]) + along((k, v) -> _too_fast(chain, v), z, (0, 1)) + along((k, v) -> _bend(chain, v), z, (-1, 0, 1))
	function gradient!(G, z)
		# the objective acts on the gradient like a price of the edge costs at this path
		price, per_second = scale .* slopes(objective, () -> accumulated(z), z[end])
		fill!(G, 0)
		G[end] = per_second
		for k in 0:(edges - 1)
			_add_gradient!(v -> price * _edge_cost(chain, k, v) + _too_fast(chain, v), G, chain, z, (k, k + 1))
			k > 0 && _add_gradient!(v -> _bend(chain, v), G, chain, z, (k - 1, k, k + 1))
		end
		return G
	end
	_, z = lbfgsb(value, gradient!, clamp.(z0, lower, upper); lb = lower, ub = upper, m = memory, factr = 10.0, pgtol = 1e-8,
		iprint = -1, maxfun = 2iterations, maxiter = iterations)
	refined = [SVector(_point(chain, z, k)..., t0 + z[end] * k / edges) for k in 0:edges]
	return refined, path_value(objective, accumulated(z), z[end])
end

_place(x::SVector{3}) = SVector(x[1], x[2])
"State of a path of states `(x, y, t)` at time `t`."
function _state_at(path, t)
	i = clamp(searchsortedlast(path, t; by = x -> x isa Number ? x : x[3]), 1, length(path) - 1)
	return path[i] + (t - path[i][3]) / (path[i + 1][3] - path[i][3]) * (path[i + 1] - path[i])
end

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
_point(c::Chain, z, k) = k == 0 ? _place(c.start) : k == c.edges ? _place(c.goal) : SVector(z[2k - 1], z[2k])
"The coordinates of the points `ks` and the duration, in one vector: all that a term of the sum depends on."
_variables(c::Chain, z, ks) = vcat(map(k -> _point(c, z, k), ks)..., SVector(z[end]))

"Add the gradient of a term `f` that depends on the points `ks` and the duration. The two ends of the path do not move."
@inline function _add_gradient!(f::F, G, c::Chain, z, ks) where {F}
	slope = ForwardDiff.gradient(f, _variables(c, z, ks))
	for (i, k) in enumerate(ks), j in 1:2
		0 < k < c.edges && (G[2k - 2 + j] += slope[2i - 2 + j])
	end
	G[end] += slope[end]
	return G
end

# The terms, for the coordinates `v` of two or three points in a row, followed by the duration.
function _edge_cost(c::Chain, k, v)
	dt = v[5] / c.edges
	return c.cost(SVector(v[1], v[2], c.start[3] + k * dt), SVector(v[3], v[4], c.start[3] + (k + 1) * dt))
end
"Penalty on a speed above the limit."
function _too_fast(c::Chain, v)
	squared = ((v[3] - v[1])^2 + (v[4] - v[2])^2) * (c.edges / v[5])^2
	return squared > c.vmax^2 ? 5 * (sqrt(squared) - c.vmax)^2 : zero(squared)
end
"Small price on the acceleration at a corner, which settles where the points lie if nothing else does."
_bend(c::Chain, v) = 2e-5 * ((v[1] - 2v[3] + v[5])^2 + (v[2] - 2v[4] + v[6])^2) / (v[7] / c.edges)^4

end # module PathRefinement
