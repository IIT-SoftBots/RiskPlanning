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

# --- The flux through a side ---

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

"What the flux through a side needs from the covariance and the side, but not from the relative path."
struct SideConstants{T}
	inv_s⊥::T # one over the standard deviation of the position across the side
	qqPτ::SVector{2, T} # q² Σ⁻¹ τ, so that the density along the side peaks at m = -qqPτ ⋅ w0
	inv_q::T # one over its width along the side
	σ::T # standard deviation of the closing speed given the position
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

"""
	side_flux(rule, covariance, side, g, dg)
	side_flux(rule, constants, side, g, dg)

Rate of entries through one side, for the relative path `g` (robot minus obstacle) with velocity `dg`. It is
`A σ ∫ φ(u) ψ(a + b u) du`, with `u` the place along the side in units of the width of the density there, `A` the density
across it, and `σ ψ` the mean closing speed. The `SideConstants` can be computed once and used for many relative paths.
"""
@inline side_flux(rule::AbstractSideRule, cov::JointCovariance, s::SideGeometry, g, dg) = side_flux(rule, SideConstants(cov, s), s, g, dg)
@inline function side_flux(rule::AbstractSideRule, k::SideConstants, s::SideGeometry, g, dg)
	w0 = g + s.x0
	m = -dot(k.qqPτ, w0)
	A = normal_pdf(dot(w0, s.n) * k.inv_s⊥) * k.inv_s⊥
	a = dot(dg, k.n_σ) - dot(k.Ktn_σ, w0 + m * s.τ)
	return A * k.σ * side_integral(rule, a, k.b, -m * k.inv_q, (s.l - m) * k.inv_q)
end

# --- The integral along the side ---

"Integral of `φ(u) ψ(a + b u)` over `[u0, u1]`."
function side_integral end

"""
Mean of the Gaussian of mean `μ` and precision `s²` truncated to `[u0, u1]`, minus `μ`: zero when both ends are more than
four widths away, where the shift is below `φ(4) ≈ 1e-4` widths and only moves a tangent point.
"""
@inline function _truncation_shift(μ, s, u0, u1)
	l, r = s * (u0 - μ), s * (u1 - μ)
	return l < -4 && r > 4 ? zero(μ) : truncated_mean(l, r) / s
end

"Integral of `φ(u)` times the tangent of `log ψ` with a quadratic term of size `curvature`, tangent near the best point."
function _tangent_integral(a, b, u0, u1, curvature::F) where {F}
	# any tangent point is valid; a good one is the mean ū of the tilted, truncated Gaussian, found by fixed point
	ū = clamp(zero(a), u0, u1)
	ψ, h, c = log_positive_part(a + b * ū)
	s = sqrt(1 + b^2 * c)
	μ = (b * h + b^2 * c * ū) / s^2
	shift = _truncation_shift(μ, s, u0, u1)
	ū = clamp(μ + shift, u0, u1)
	ψ, h, c = log_positive_part(a + b * ū)
	# the second step mostly moves ū by a millionth of a width: predict it with the same truncation shift, and take
	# it only if it moves ū by more than a hundredth of a width
	s = sqrt(1 + b^2 * c)
	μ = (b * h + b^2 * c * ū) / s^2
	if abs(clamp(μ + shift, u0, u1) - ū) * s >= 1e-2
		next = clamp(μ + _truncation_shift(μ, s, u0, u1), u0, u1)
		if abs(next - ū) * s >= 1e-2
			ū = next
			ψ, h, c = log_positive_part(a + b * ū)
		end
	end
	κ = b^2 * curvature(c)
	# φ(u) ψ exp(λ(u-ū) - κ(u-ū)²/2), with λ = b h, is a Gaussian of precision 1+κ and mean μ
	s = sqrt(1 + κ)
	δ = (b * h - ū) / s^2
	return ψ / s * scaled_normal_mass(-ū^2 / 2 + s^2 * δ^2 / 2, s * (u0 - ū - δ), s * (u1 - ū - δ))
end
function side_integral(::UpperBound, a, b, u0, u1)
	abs(b) < 1e-10 && return normal_mass(u0, u1) * mean_positive_part(a)
	x0, x1 = a + b * u0, a + b * u1
	κ = max(0.0, log_positive_part(max(x0, x1))[3])
	tangent = _tangent_integral(a, b, u0, u1, _ -> κ)
	# ψ is convex: the chord is an upper bound too, and keeps very long sides under control
	θ = (truncated_mean(u0, u1) - u0) / (u1 - u0)
	chord = normal_mass(u0, u1) * ((1 - θ) * mean_positive_part(x0) + θ * mean_positive_part(x1))
	return isnan(tangent) ? chord : min(tangent, chord)
end
function side_integral(::LowerBound, a, b, u0, u1)
	abs(b) < 1e-10 && return normal_mass(u0, u1) * mean_positive_part(a)
	κ = min(1.0, log_positive_part(min(a + b * u0, a + b * u1))[3])
	tangent = _tangent_integral(a, b, u0, u1, _ -> κ)
	jensen = normal_mass(u0, u1) * mean_positive_part(a + b * truncated_mean(u0, u1))
	return isnan(tangent) ? jensen : max(tangent, jensen)
end
side_integral(::LogQuadratic, a, b, u0, u1) = abs(b) < 1e-10 ? normal_mass(u0, u1) * mean_positive_part(a) : _tangent_integral(a, b, u0, u1, identity)

function side_integral(::OnePoint, a, b, u0, u1)
	u = (u0 + u1) / 2
	return (u1 - u0) * normal_pdf(u) * mean_positive_part(a + b * u)
end
function side_integral(::OnePointTilted, a, b, u0, u1)
	u = (u0 + u1) / 2
	ψ, h, _ = log_positive_part(a + b * u)
	k = (b * h - u) * (u1 - u0) / 2
	return (u1 - u0) * normal_pdf(u) * ψ * (abs(k) < 1e-6 ? one(k) : sinh(k) / k)
end

"""
Part of `[u0, u1]` that carries the mass of a unit Gaussian centred at `c`. If the centre lies outside, the density falls
quickly from the nearest end, and the window is short. Few points get a narrow window, many points a wide one.
"""
@inline function mass_window(u0, u1, c, ::Val{N}) where {N}
	r = sqrt((clamp(c, u0, u1) - c)^2 + min(3 + (N - 2) / 2, 9.0)^2)
	return max(u0, c - r), min(u1, c + r)
end
function side_integral(::GaussPoints{N}, a, b, u0, u1) where {N}
	l, r = mass_window(u0, u1, b * log_positive_part(a + b * clamp(zero(a), u0, u1))[2], Val(N))
	x, w = gauss_nodes(Val(N))
	return (r - l) * sum(ntuple(i -> w[i] * normal_pdf(l + (r - l) * x[i]) * mean_positive_part(a + b * (l + (r - l) * x[i])), Val(N)))
end
