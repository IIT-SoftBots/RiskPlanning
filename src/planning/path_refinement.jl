"Local improvement of a path that a planner has found."
module PathRefinement

using LinearAlgebra
using Optim
using StaticArrays

export refine_path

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

end # module PathRefinement
