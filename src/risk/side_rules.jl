# Integral of density times mean closing speed along one side of the collision set.

"Rules that integrate density times mean closing speed along one side of the collision set."
abstract type AbstractSideRule end
"Midpoint of the side."
struct OnePoint <: AbstractSideRule end
"Midpoint times `sinh(k)/k`, `k` the slope of the log flux density times half the side. Upper bound."
struct OnePointTilted <: AbstractSideRule end
"Exact Gaussian density, tangent of `log ψ` with the smallest curvature on the side. Upper bound."
struct UpperBound <: AbstractSideRule end
"Same with the largest curvature on the side. Lower bound."
struct LowerBound <: AbstractSideRule end
"Same with the curvature at the point of contact. Not a bound, closest to the exact value."
struct LogQuadratic <: AbstractSideRule end
"`n` Gauss-Legendre points on the part of the side that carries mass."
struct GaussPoints{N} <: AbstractSideRule end
"Density at the centre of the collision set: Risk Density."
struct FirstOrder <: AbstractSideRule end

"""
	_side_parameters(cov, g, dg, x0, x1) -> (A, σ, a, b, u0, u1)

Flux of the side `x0 -> x1` is `A σ ∫ φ(u) ψ(a + b u) du` over `[u0, u1]`, for the relative path `g` with velocity `dg`.
"""
@inline function _side_parameters(cov::JointCovariance, g, dg, x0, x1)
	e = x1 - x0
	l = norm(e)
	τ = e / l
	n = SVector(τ[2], -τ[1])
	w0 = g + x0
	s⊥ = sqrt(dot(n, cov.ww * n))
	q = 1 / sqrt(dot(τ, cov.ww_inv * τ))
	m = -q^2 * dot(τ, cov.ww_inv * w0)
	A = _phi(dot(w0, n) / s⊥) / s⊥
	σ = sqrt(max(dot(n, cov.cond * n), 1e-18))
	a = dot(dg - cov.K * (w0 + m * τ), n) / σ
	b = -q * dot(cov.K * τ, n) / σ
	return A, σ, a, b, -m / q, (l - m) / q
end

# The same flux in two stages, for a planner that prices many edges: what depends on the side alone, and what depends on
# the side and the covariance, are computed once and reused for every relative path.

"An oriented side `x0 -> x0 + l τ` of a collision set, with outer normal `n`."
struct SideGeometry{T}
	x0::SVector{2, T}
	τ::SVector{2, T}
	n::SVector{2, T}
	l::T
end
function SideGeometry(x0::SVector{2, T}, x1::SVector{2, T}) where {T}
	e = x1 - x0
	l = norm(e)
	τ = e / l
	return SideGeometry{T}(x0, τ, SVector(τ[2], -τ[1]), l)
end

"The parts of `_side_parameters` that depend on the covariance and the side, but not on the relative path."
struct SideConstants{T}
	inv_s⊥::T
	qqPτ::SVector{2, T} # q² Σ⁻¹ τ, so that m = -qqPτ ⋅ w0
	inv_q::T
	σ::T
	n_σ::SVector{2, T}
	Ktn_σ::SVector{2, T} # Kᵀ n / σ
	b::T
end
@inline function SideConstants(cov::JointCovariance, s::SideGeometry)
	τ, n = s.τ, s.n
	s⊥ = sqrt(dot(n, cov.ww * n))
	Pτ = cov.ww_inv * τ
	q = 1 / sqrt(dot(τ, Pτ))
	σ = sqrt(max(dot(n, cov.cond * n), 1e-18))
	inv_s⊥, inv_q, inv_σ = 1 / s⊥, 1 / q, 1 / σ
	b = -q * dot(cov.K * τ, n) * inv_σ
	return SideConstants(inv_s⊥, q^2 * Pτ, inv_q, σ, n * inv_σ, (cov.K' * n) * inv_σ, b)
end

"Rate of entries through one side, as `side_flux(rule, cov, g, dg, x0, x1)` with its constants computed beforehand."
@inline function side_flux(rule::AbstractSideRule, k::SideConstants, s::SideGeometry, g, dg)
	w0 = g + s.x0
	m = -dot(k.qqPτ, w0)
	A = _phi(dot(w0, s.n) * k.inv_s⊥) * k.inv_s⊥
	a = dot(dg, k.n_σ) - dot(k.Ktn_σ, w0 + m * s.τ)
	return A * k.σ * _side_integral(rule, a, k.b, -m * k.inv_q, (s.l - m) * k.inv_q)
end

"Integral of `φ(u) ψ(a + b u)` over `[u0, u1]`."
function _side_integral end

"""
Mean of the Gaussian of mean `μ` and precision `s²` truncated to `[u0, u1]`, minus `μ`: zero when both ends are more than
four widths away, where the shift is below `φ(4) ≈ 1e-4` widths and only moves a tangent point.
"""
@inline function _truncation_shift(μ, s, u0, u1)
	l, r = s * (u0 - μ), s * (u1 - μ)
	return l < -4 && r > 4 ? zero(μ) : _truncated_mean(l, r) / s
end

"Integral of `φ(u)` times the tangent of `log ψ` with a quadratic term of size `curvature`, tangent near the best point."
function _tangent_integral(a, b, u0, u1, curvature::F) where {F}
	# any tangent point is valid; a good one is the mean ū of the tilted, truncated Gaussian, found by fixed point
	ū = clamp(zero(a), u0, u1)
	ψ, h, c = _log_psi(a + b * ū)
	s = sqrt(1 + b^2 * c)
	μ = (b * h + b^2 * c * ū) / s^2
	shift = _truncation_shift(μ, s, u0, u1)
	ū = clamp(μ + shift, u0, u1)
	ψ, h, c = _log_psi(a + b * ū)
	# the second step mostly moves ū by a millionth of a width: predict it with the same truncation shift, and take
	# it only if it moves ū by more than a hundredth of a width
	s = sqrt(1 + b^2 * c)
	μ = (b * h + b^2 * c * ū) / s^2
	if abs(clamp(μ + shift, u0, u1) - ū) * s >= 1e-2
		next = clamp(μ + _truncation_shift(μ, s, u0, u1), u0, u1)
		if abs(next - ū) * s >= 1e-2
			ū = next
			ψ, h, c = _log_psi(a + b * ū)
		end
	end
	κ = b^2 * curvature(c)
	# φ(u) ψ exp(λ(u-ū) - κ(u-ū)²/2), with λ = b h, is a Gaussian of precision 1+κ and mean μ
	s = sqrt(1 + κ)
	δ = (b * h - ū) / s^2
	return ψ / s * _exp_mass(-ū^2 / 2 + s^2 * δ^2 / 2, s * (u0 - ū - δ), s * (u1 - ū - δ))
end
function _side_integral(::UpperBound, a, b, u0, u1)
	abs(b) < 1e-10 && return _mass(u0, u1) * _psi(a)
	x0, x1 = a + b * u0, a + b * u1
	κ = max(0.0, _log_psi(max(x0, x1))[3])
	tangent = _tangent_integral(a, b, u0, u1, _ -> κ)
	# ψ is convex: the chord is an upper bound too, and keeps very long sides under control
	θ = (_truncated_mean(u0, u1) - u0) / (u1 - u0)
	chord = _mass(u0, u1) * ((1 - θ) * _psi(x0) + θ * _psi(x1))
	return isnan(tangent) ? chord : min(tangent, chord)
end
function _side_integral(::LowerBound, a, b, u0, u1)
	abs(b) < 1e-10 && return _mass(u0, u1) * _psi(a)
	κ = min(1.0, _log_psi(min(a + b * u0, a + b * u1))[3])
	tangent = _tangent_integral(a, b, u0, u1, _ -> κ)
	jensen = _mass(u0, u1) * _psi(a + b * _truncated_mean(u0, u1))
	return isnan(tangent) ? jensen : max(tangent, jensen)
end
_side_integral(::LogQuadratic, a, b, u0, u1) = abs(b) < 1e-10 ? _mass(u0, u1) * _psi(a) : _tangent_integral(a, b, u0, u1, identity)

function _side_integral(::OnePoint, a, b, u0, u1)
	u = (u0 + u1) / 2
	return (u1 - u0) * _phi(u) * _psi(a + b * u)
end
function _side_integral(::OnePointTilted, a, b, u0, u1)
	u = (u0 + u1) / 2
	ψ, h, _ = _log_psi(a + b * u)
	k = (b * h - u) * (u1 - u0) / 2
	return (u1 - u0) * _phi(u) * ψ * (abs(k) < 1e-6 ? one(k) : sinh(k) / k)
end

"""
Part of `[u0, u1]` that carries the mass of a unit Gaussian centred at `c`. If the centre lies outside, the density falls
quickly from the nearest end, and the window is short. Few points get a narrow window, many points a wide one.
"""
@inline function _window(u0, u1, c, ::Val{N}) where {N}
	r = sqrt((clamp(c, u0, u1) - c)^2 + min(3 + (N - 2) / 2, 9.0)^2)
	return max(u0, c - r), min(u1, c + r)
end
function _side_integral(::GaussPoints{N}, a, b, u0, u1) where {N}
	l, r = _window(u0, u1, b * _log_psi(a + b * clamp(zero(a), u0, u1))[2], Val(N))
	x, w = _nodes(Val(N))
	return (r - l) * sum(ntuple(i -> w[i] * _phi(l + (r - l) * x[i]) * _psi(a + b * (l + (r - l) * x[i])), Val(N)))
end
