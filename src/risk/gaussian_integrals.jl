"""
One-dimensional Gaussian integrals and quadrature nodes, written so that they stay accurate far in the tails.
"""
module GaussianIntegrals

using LinearAlgebra
using StaticArrays
using ErrorFunctions: ErrorFunctions
using ForwardDiff: Dual, value, partials

const SQRT2 = sqrt(2.0)
const INV_SQRT2PI = 1 / sqrt(2π)
const TWO_INV_SQRTPI = 2 / sqrt(π)

export SQRT2, normal_pdf, normal_cdf, normal_mass, scaled_normal_mass, truncated_mean, mean_positive_part, log_positive_part
export gauss_legendre, gauss_nodes

# Pure-Julia error functions: faster than SpecialFunctions, accurate to a few ulp, usable on GPUs.
# ErrorFunctions has no ForwardDiff rules, and path refinement differentiates through these.
_erfc(x::Real) = ErrorFunctions.erfc(x)
_erfcx(x::Real) = ErrorFunctions.erfcx(x)
"`erf(y) - erf(x)`, without cancellation when both lie in the same tail."
_erf(x::Real, y::Real) = ErrorFunctions.erf(x, y)
function _erfc(d::Dual{T}) where {T}
	x = value(d)
	return Dual{T}(_erfc(x), -TWO_INV_SQRTPI * exp(-x^2) * partials(d))
end
function _erfcx(d::Dual{T}) where {T}
	x = value(d)
	f = _erfcx(x)
	return Dual{T}(f, (2x * f - TWO_INV_SQRTPI) * partials(d))
end
function _erf(x::Dual{T}, y::Dual{T}) where {T}
	a, b = value(x), value(y)
	return Dual{T}(_erf(a, b), TWO_INV_SQRTPI * (exp(-b^2) * partials(y) - exp(-a^2) * partials(x)))
end
_erf(x::Dual{T}, y::Real) where {T} = _erf(x, Dual{T}(y, zero(partials(x))))
_erf(x::Real, y::Dual{T}) where {T} = _erf(Dual{T}(x, zero(partials(y))), y)

"Density of a unit Gaussian."
normal_pdf(x) = INV_SQRT2PI * exp(-x^2 / 2)
"Distribution function of a unit Gaussian, accurate in the lower tail."
normal_cdf(x) = _erfc(-x / SQRT2) / 2
"Gaussian mass of `[a, b]`, accurate in both tails."
normal_mass(a, b) = _erf(a / SQRT2, b / SQRT2) / 2

"`exp(c)` times the Gaussian mass of `[a, b]`, without overflow far in the tails."
function scaled_normal_mass(c, a, b)
	a > 0 || b < 0 || return exp(c) * normal_mass(a, b)
	l, h = a > 0 ? (a, b) : (-b, -a)
	return exp(c - l^2 / 2) * (_erfcx(l / SQRT2) - exp((l - h) * (l + h) / 2) * _erfcx(h / SQRT2)) / 2
end

"`ψ(x)`, the mean positive part `E(x + Z)⁺` with a unit Gaussian `Z`, without cancellation for negative `x`."
mean_positive_part(x) = x > -5 ? x * normal_cdf(x) + normal_pdf(x) : normal_pdf(x) * _psi_tail(-x)
# φ(x)[1 - |x| m(|x|)] with the Mills ratio m
_psi_tail(y) = y < _FAR ? 1 - y * sqrt(π / 2) * _erfcx(y / SQRT2) : (1 - 3 / y^2) / y^2
"Beyond this distance the difference above loses its digits and the asymptotic series is exact enough."
const _FAR = 1e3

"`ψ(x)`, and the slope and minus the curvature of `log ψ` at `x`. The curvature lies in (0, 1) and decreases with `x`."
function log_positive_part(x)
	if x > -5
		p, P = normal_pdf(x), normal_cdf(x)
		ψ = x * P + p
		h = P / ψ
		return ψ, h, h^2 - p / ψ
	end
	x < -_FAR && return normal_pdf(x) * _psi_tail(-x), -x - 2 / x, one(x)
	mills = sqrt(π / 2) * _erfcx(-x / SQRT2)
	r = 1 + x * mills
	h = mills / r
	return normal_pdf(x) * r, h, h^2 - 1 / r
end

"Mean of a unit Gaussian truncated to `[a, b]`."
function truncated_mean(a, b)
	a > 0 || b < 0 || return (normal_pdf(a) - normal_pdf(b)) / normal_mass(a, b)
	l, h = a > 0 ? (a, b) : (-b, -a)
	d = exp((l - h) * (l + h) / 2)
	m = 2 * INV_SQRT2PI * (1 - d) / (_erfcx(l / SQRT2) - d * _erfcx(h / SQRT2))
	return clamp(a > 0 ? m : -m, a, b)
end

"Gauss-Legendre nodes and weights on `[0, 1]`."
function gauss_legendre(n::Int)
	d = [k / sqrt(4k^2 - 1) for k in 1:(n - 1)]
	E = eigen(SymTridiagonal(zeros(n), d))
	return (E.values .+ 1) ./ 2, E.vectors[1, :] .^ 2
end
"The nodes and weights of `gauss_legendre(N)` as static vectors, computed at compile time."
@generated function gauss_nodes(::Val{N}) where {N}
	x, w = gauss_legendre(N)
	return :($(SVector{N}(x)), $(SVector{N}(w)))
end

end # module GaussianIntegrals
