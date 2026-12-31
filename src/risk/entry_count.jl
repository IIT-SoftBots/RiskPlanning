"""
Expected number of entries of an uncertain obstacle into the collision set (Rice-Belyaev formula), for planar shapes
that do not turn and Gaussian errors that have a velocity.
"""
module EntryCount

using ..Geometry
using ..ErrorModels
using ..GaussianIntegrals: SQRT2, _phi, _Phi, _psi, _log_psi, _mass, _exp_mass, _truncated_mean, _nodes, gauss_legendre
using LinearAlgebra
using StaticArrays

export JointCovariance, joint_covariance, Boundary
export AbstractSideRule, OnePoint, OnePointTilted, UpperBound, LowerBound, LogQuadratic, GaussPoints, FirstOrder
export side_flux, entry_rate, SideGeometry, SideConstants

"Covariances of position error, of velocity error given the position, and the regression matrix `K`."
struct JointCovariance{T}
	ww::SMatrix{2, 2, T, 4}
	ww_inv::SMatrix{2, 2, T, 4}
	K::SMatrix{2, 2, T, 4}
	cond::SMatrix{2, 2, T, 4}
	sqrt_det::T
end

"`JointCovariance(Σww, Σvw, Σvv)` with `Σvw = Cov(velocity, position)`."
function JointCovariance(ww::SMatrix{2, 2, T, 4}, vw::SMatrix{2, 2, T, 4}, vv::SMatrix{2, 2, T, 4}) where {T}
	P = inv(ww)
	K = vw * P
	C = vv - K * vw'
	return JointCovariance{T}(ww, P, K, (C + C') / 2, sqrt(det(ww)))
end
JointCovariance(m::ErrorMoments) = JointCovariance(m.ww, m.vw, m.vv)
"Joint covariance at time `t` of one error, or of the sum of independent errors."
joint_covariance(e::AbstractErrorModel, t::Real) = JointCovariance(error_moments(e, t))
joint_covariance(a::AbstractErrorModel, b::AbstractErrorModel, t::Real) = JointCovariance(error_moments(a, t) + error_moments(b, t))

include("side_rules.jl")

# --- Boundary of a collision set ---

"""
	Boundary(shape; corner_sides = 2)

Outer boundary of a planar collision set as a list of oriented sides `(start, end)`, the outside on the right. Rounded
corners are cut by tangents. For a compound shape, the parts of a side that lie inside another part are left out, so that
moving from one part to the next is not counted as an entry.
"""
struct Boundary{M, T}
	sides::SVector{M, NTuple{2, SVector{2, T}}}
end
Boundary(S::SimpleConvexSet; corner_sides = 2) = _boundary(outer_polygon(rounded(S); corner_sides))
_boundary(S::ConvexPolygon{M, T}) where {M, T} = Boundary{M, T}(SVector{M}(ntuple(i -> edge(S, i), M)))
function Boundary(S::CompoundShape; corner_sides = 2)
	polygons = map(p -> outer_polygon(rounded(p); corner_sides), S.parts)
	T = Float64
	sides = NTuple{2, SVector{2, T}}[]
	for (i, P) in enumerate(polygons), k in eachindex(P.vertices)
		pieces = [(0.0, 1.0)]
		a, b = edge(P, k)
		for (j, Q) in enumerate(polygons)
			i == j && continue
			lo, hi = _covered(a, b, Q, j < i)
			hi - lo > 1e-9 || continue
			pieces = [q for p in pieces for q in ((p[1], min(p[2], lo)), (max(p[1], hi), p[2])) if q[2] - q[1] > 1e-9]
		end
		append!(sides, [(a + p[1] * (b - a), a + p[2] * (b - a)) for p in pieces])
	end
	return Boundary{length(sides), T}(SVector{length(sides)}(sides))
end
"Part of the segment `a -> b`, as an interval in `[0, 1]`, that the polygon covers. A side that both share stays with the earlier part."
function _covered(a, b, Q::ConvexPolygon{M}, earlier) where {M}
	lo, hi = 0.0, 1.0
	for i in 1:M
		p, q = edge(Q, i)
		n = outer_normal(q - p)
		d0, d1 = dot(a - p, n), dot(b - p, n)
		if max(abs(d0), abs(d1)) < 1e-9 # on the same line
			dot(outer_normal(b - a), n) > 0 && !earlier && return 0.0, 0.0
		elseif d0 >= -1e-12 && d1 >= -1e-12
			return 0.0, 0.0
		elseif d0 > 0
			lo = max(lo, d0 / (d0 - d1))
		elseif d1 > 0
			hi = min(hi, d0 / (d0 - d1))
		end
	end
	return lo, hi
end

# --- Rates ---

"Rate of entries through the side `x0 -> x1`."
@inline function side_flux(rule::AbstractSideRule, cov, g, dg, x0, x1)
	A, σ, a, b, u0, u1 = _side_parameters(cov, g, dg, x0, x1)
	return A * σ * _side_integral(rule, a, b, u0, u1)
end

"""
	entry_rate(rule, covariance, boundary, g, dg)

Rate of entries into a collision set, for the relative path `g` (robot minus obstacle) with velocity `dg`.
"""
@inline function entry_rate(rule::AbstractSideRule, cov, S::Boundary, g, dg)
	r = zero(eltype(g))
	for (x0, x1) in S.sides
		r += side_flux(rule, cov, g, dg, x0, x1)
	end
	return r
end
@inline function entry_rate(::FirstOrder, cov, S::Boundary, g, dg)
	r = zero(eltype(g))
	u = dg - cov.K * g
	for (x0, x1) in S.sides
		e = x1 - x0
		N = SVector(e[2], -e[1]) # normal times length
		s = sqrt(max(dot(N, cov.cond * N), 1e-18))
		r += s * _psi(dot(u, N) / s)
	end
	return r * exp(-dot(g, cov.ww_inv * g) / 2) / (2π * cov.sqrt_det)
end
entry_rate(rule::AbstractSideRule, cov, S::SimpleConvexSet, g, dg) = entry_rate(rule, cov, Boundary(S), g, dg)

end # module EntryCount
