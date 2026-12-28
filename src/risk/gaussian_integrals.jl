"""
One-dimensional Gaussian integrals and quadrature nodes, written so that they stay accurate far in the tails.
"""
module GaussianIntegrals

using LinearAlgebra
using SpecialFunctions
using StaticArrays

# TODO the consts here are always float and dont adapt to the type here yeah ? maybe an issue ?
const SQRT2 = sqrt(2.0)
const INV_SQRT2PI = 1 / sqrt(2π)
_phi(x) = INV_SQRT2PI * exp(-x^2 / 2)
_Phi(x) = erfc(-x / SQRT2) / 2
"Gaussian mass of `[a, b]`, accurate in both tails."
_mass(a, b) = erf(a / SQRT2, b / SQRT2) / 2

"`exp(c)` times the Gaussian mass of `[a, b]`, without overflow far in the tails."
function _exp_mass(c, a, b)
	a > 0 || b < 0 || return exp(c) * _mass(a, b)
	l, h = a > 0 ? (a, b) : (-b, -a)
	return exp(c - l^2 / 2) * (erfcx(l / SQRT2) - exp((l - h) * (l + h) / 2) * erfcx(h / SQRT2)) / 2
end

"Mean positive part `E(x + Z)⁺` of a unit Gaussian, without cancellation for negative `x`."
_psi(x) = x > -5 ? x * _Phi(x) + _phi(x) : _phi(x) * _psi_tail(-x)
# φ(x)[1 - |x| m(|x|)] with the Mills ratio m
_psi_tail(y) = y < _FAR ? 1 - y * sqrt(π / 2) * erfcx(y / SQRT2) : (1 - 3 / y^2) / y^2
"Beyond this distance the difference above loses its digits and the asymptotic series is exact enough."
const _FAR = 1e3

"Slope and minus the curvature of `log ψ` at `x`, and `ψ(x)`. The curvature lies in (0, 1) and decreases with `x`."
function _log_psi(x)
	if x > -5
		p, P = _phi(x), _Phi(x)
		ψ = x * P + p
		h = P / ψ
		return ψ, h, h^2 - p / ψ
	end
	x < -_FAR && return _phi(x) * _psi_tail(-x), -x - 2 / x, one(x)
	mills = sqrt(π / 2) * erfcx(-x / SQRT2)
	r = 1 + x * mills
	h = mills / r
	return _phi(x) * r, h, h^2 - 1 / r
end

"Mean of a unit Gaussian truncated to `[a, b]`."
function _truncated_mean(a, b)
	a > 0 || b < 0 || return (_phi(a) - _phi(b)) / _mass(a, b)
	l, h = a > 0 ? (a, b) : (-b, -a)
	d = exp((l - h) * (l + h) / 2)
	m = 2 * INV_SQRT2PI * (1 - d) / (erfcx(l / SQRT2) - d * erfcx(h / SQRT2))
	return clamp(a > 0 ? m : -m, a, b)
end

"Gauss-Legendre nodes and weights on `[0, 1]`."
function gauss_legendre(n::Int)
	d = [k / sqrt(4k^2 - 1) for k in 1:(n - 1)]
	E = eigen(SymTridiagonal(zeros(n), d))
	return (E.values .+ 1) ./ 2, E.vectors[1, :] .^ 2
end
@generated function _nodes(::Val{N}) where {N}
	x, w = gauss_legendre(N)
	return :($(SVector{N}(x)), $(SVector{N}(w)))
end

end # module GaussianIntegrals
