"""
Expected number of entries of an uncertain obstacle into the collision set (Rice-Belyaev formula),
for polygons in the plane and Gaussian errors that have a velocity.

States of the planner are `SVector{3}`: position and time, `(x, y, t)`.
"""
module EntryCount

using ..Geometry
using ..Dynamics
using ..RiskCostsDefinitions
using ..RiskComputation
using LinearAlgebra
using SpecialFunctions
using StaticArrays

export ConvexPolygon, box_polygon, regular_polygon, minkowski_difference, translate
export AbstractErrorModel, FrozenError, SettledError, PredictionError, TrackingLoop, ConstantVelocity, position_variance, velocity_variance, JointCovariance, joint_covariance
export MovingObstacle, collision_mass
export AbstractSideRule, OnePoint, OnePointTilted, UpperBound, LowerBound, LogQuadratic, GaussPoints
export EntryCountCost, side_flux, entry_rate, entry_count, SpaceTimeSteering, BoundedSpeed, FirstOrder

# --- Shapes ---

"""
	ConvexPolygon(vertices)

Convex polygon with vertices in counterclockwise order.
"""
struct ConvexPolygon{M, T} <: SimpleConvexSet
	vertices::SVector{M, SVector{2, T}}
end
ConvexPolygon(v::AbstractVector{SVector{2, T}}) where {T} = ConvexPolygon(SVector{length(v), SVector{2, T}}(v))
Geometry.dimension(::ConvexPolygon) = 2

"Rectangle of size `a` x `b` centred at the origin, rotated by `θ`."
function box_polygon(a::T, b::T, θ::T = zero(T)) where {T}
	s, c = sincos(θ)
	R = SMatrix{2, 2, T}(c, s, -s, c)
	return ConvexPolygon(SVector{4}(R * SVector(a, b) / 2, R * SVector(-a, b) / 2, R * SVector(-a, -b) / 2, R * SVector(a, -b) / 2))
end

"Regular polygon with `M` vertices on a circle of radius `r`, one side facing the x axis."
regular_polygon(::Val{M}, r::T) where {M, T} =
	ConvexPolygon(SVector{M}(ntuple(i -> r * SVector(cospi((2i - 1) / M), sinpi((2i - 1) / M)), M)))

"Polygon moved by `v`, for instance to draw a car around its rear axle."
translate(S::ConvexPolygon, v) = ConvexPolygon(map(x -> x + v, S.vertices))

_cross(a, b) = a[1] * b[2] - a[2] * b[1]

"Convex hull (counterclockwise, no collinear points) by the monotone chain."
function _convex_hull(points::Vector{SVector{2, T}}) where {T}
	p = sort(points; by = Tuple)
	chain(q) = begin
		h = SVector{2, T}[]
		for x in q
			while length(h) >= 2 && _cross(h[end] - h[end - 1], x - h[end]) <= 1e-12
				pop!(h)
			end
			push!(h, x)
		end
		h
	end
	lower, upper = chain(p), chain(reverse(p))
	return vcat(lower[1:(end - 1)], upper[1:(end - 1)])
end

"Collision set `A - B = {a - b}` of a robot `A` and an obstacle `B`."
minkowski_difference(A::ConvexPolygon, B::ConvexPolygon) =
	ConvexPolygon(_convex_hull([a - b for a in A.vertices for b in B.vertices]))

# --- Error models: joint covariance of the relative position and velocity error ---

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

"""
Supertype of the laws of the relative error. An error model is a distribution context whose covariance may
depend on time: it implements `joint_covariance(model, t)`.
"""
abstract type AbstractErrorModel <: AbstractDistributionContext end

"The error is drawn once and does not change during the motion."
struct FrozenError{T} <: AbstractErrorModel
	covariance::SMatrix{2, 2, T, 4}
end
joint_covariance(e::FrozenError{T}, ::Real) where {T} = JointCovariance(e.covariance, zero(e.covariance), zero(e.covariance))

"Constant covariances, position and velocity independent."
struct SettledError{T} <: AbstractErrorModel
	position::SMatrix{2, 2, T, 4}
	velocity::SMatrix{2, 2, T, 4}
end
joint_covariance(e::SettledError, ::Real) = JointCovariance(e.position, zero(e.position), e.velocity)

"""
	TrackingLoop(; Kp, Kd, position_std)

Tracking error of a robot with mass along each axis, `dv = (-Kp w - Kd v) dt + sqrt(noise) dB`, settled.
"""
struct TrackingLoop{T}
	Kp::T
	Kd::T
	noise::T
end
TrackingLoop(; Kp, Kd, position_std) = TrackingLoop(promote(float(Kp), float(Kd), 2 * Kp * Kd * position_std^2)...)
position_variance(r::TrackingLoop) = r.noise / (2 * r.Kp * r.Kd)
velocity_variance(r::TrackingLoop) = r.noise / (2 * r.Kd)

"""
	ConstantVelocity(; position_std, velocity_std = 0, noise = 0)

Prediction error of an obstacle along each axis: initial errors of position and velocity, and a velocity that drifts
as a random walk of intensity `noise` (in m/s^1.5). With the defaults, an object that stands still at an unknown place.
"""
struct ConstantVelocity{T}
	position::T
	velocity::T
	noise::T
end
ConstantVelocity(; position_std, velocity_std = 0.0, noise = 0.0) = ConstantVelocity(float(position_std)^2, float(velocity_std)^2, float(noise)^2)

"""
	PredictionError(robot::TrackingLoop, obstacle::ConstantVelocity)

Inertial error: settled tracking error of the robot plus prediction error of the obstacle.
"""
struct PredictionError{T} <: AbstractErrorModel
	robot::TrackingLoop{T}
	obstacle::ConstantVelocity{T}
end
_isotropic(x::T) where {T} = SMatrix{2, 2, T, 4}(x, zero(T), zero(T), x)
function joint_covariance(e::PredictionError, t::Real)
	r, o = e.robot, e.obstacle
	ww = position_variance(r) + o.position + o.velocity * t^2 + o.noise * t^3 / 3
	vw = o.velocity * t + o.noise * t^2 / 2
	vv = velocity_variance(r) + o.velocity + o.noise * t
	return JointCovariance(_isotropic(ww), _isotropic(vw), _isotropic(vv))
end

"""
	MovingObstacle(position, velocity, collision_set, error, severity = 1)

Obstacle predicted to move at constant velocity. `collision_set` is the Minkowski difference of robot and obstacle.
"""
struct MovingObstacle{M, T, E <: AbstractErrorModel}
	position::SVector{2, T}
	velocity::SVector{2, T}
	collision_set::ConvexPolygon{M, T}
	error::E
	severity::T
end
MovingObstacle(p, v, S, e) = MovingObstacle(p, v, S, e, one(eltype(p)))

# --- Flux through one side ---

const SQRT2 = sqrt(2.0)
const INV_SQRT2PI = 1 / sqrt(2π)
_phi(x) = INV_SQRT2PI * exp(-x^2 / 2)
_Phi(x) = erfc(-x / SQRT2) / 2
"Gaussian mass of `[a, b]`, accurate in both tails."
_mass(a, b) = a > 0 ? (erfc(a / SQRT2) - erfc(b / SQRT2)) / 2 : (erfc(-b / SQRT2) - erfc(-a / SQRT2)) / 2

"`exp(c)` times the Gaussian mass of `[a, b]`, without overflow far in the tails."
function _exp_mass(c, a, b)
	a > 0 || b < 0 || return exp(c) * _mass(a, b)
	l, h = a > 0 ? (a, b) : (-b, -a)
	return exp(c - l^2 / 2) * (erfcx(l / SQRT2) - exp((l - h) * (l + h) / 2) * erfcx(h / SQRT2)) / 2
end

"Mean positive part `E(x + Z)⁺` of a unit Gaussian, without cancellation for negative `x`."
_psi(x) = x > -5 ? x * _Phi(x) + _phi(x) : _phi(x) * _psi_tail(-x)
# φ(x)[1 - |x| m(|x|)] with the Mills ratio m
_psi_tail(y) = 1 - y * sqrt(π / 2) * erfcx(y / SQRT2)

"Slope and minus the curvature of `log ψ` at `x`, and `ψ(x)`. The curvature lies in (0, 1) and decreases with `x`."
function _log_psi(x)
	if x > -5
		p, P = _phi(x), _Phi(x)
		ψ = x * P + p
		h = P / ψ
		return ψ, h, h^2 - p / ψ
	end
	mills = sqrt(π / 2) * erfcx(-x / SQRT2)
	r = 1 + x * mills
	h = mills / r
	return _phi(x) * r, h, h^2 - 1 / r
end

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

"Integral of `φ(u) ψ(a + b u)` over `[u0, u1]`."
function _side_integral end

"Mean of a unit Gaussian truncated to `[a, b]`."
function _truncated_mean(a, b)
	a > 0 || b < 0 || return (_phi(a) - _phi(b)) / _mass(a, b)
	l, h = a > 0 ? (a, b) : (-b, -a)
	d = exp((l - h) * (l + h) / 2)
	m = 2 * INV_SQRT2PI * (1 - d) / (erfcx(l / SQRT2) - d * erfcx(h / SQRT2))
	return clamp(a > 0 ? m : -m, a, b)
end

"Integral of `φ(u)` times the tangent of `log ψ` with a quadratic term of size `curvature`, tangent near the best point."
function _tangent_integral(a, b, u0, u1, curvature::F) where {F}
	ū = clamp(zero(a), u0, u1)
	for _ in 1:2 # any tangent point is valid; a good one is the mean of the tilted, truncated Gaussian
		_, h, c = _log_psi(a + b * ū)
		s = sqrt(1 + b^2 * c)
		μ = (b * h + b^2 * c * ū) / s^2
		ū = clamp(μ + _truncated_mean(s * (u0 - μ), s * (u1 - μ)) / s, u0, u1)
	end
	ψ, h, c = _log_psi(a + b * ū)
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

"Rate of entries through the side `x0 -> x1`."
@inline function side_flux(rule::AbstractSideRule, cov, g, dg, x0, x1)
	A, σ, a, b, u0, u1 = _side_parameters(cov, g, dg, x0, x1)
	return A * σ * _side_integral(rule, a, b, u0, u1)
end

"Rate of entries into the collision set `S`, for the relative path `g` with velocity `dg`."
@inline function entry_rate(rule::AbstractSideRule, cov, S::ConvexPolygon{M}, g, dg) where {M}
	r = zero(eltype(g))
	for i in 1:M
		r += side_flux(rule, cov, g, dg, S.vertices[i], S.vertices[mod1(i + 1, M)])
	end
	return r
end
@inline function entry_rate(::FirstOrder, cov, S::ConvexPolygon{M}, g, dg) where {M}
	r = zero(eltype(g))
	u = dg - cov.K * g
	for i in 1:M
		e = S.vertices[mod1(i + 1, M)] - S.vertices[i]
		N = SVector(e[2], -e[1]) # normal times length
		s = sqrt(max(dot(N, cov.cond * N), 1e-18))
		r += s * _psi(dot(u, N) / s)
	end
	return r * exp(-dot(g, cov.ww_inv * g) / 2) / (2π * cov.sqrt_det)
end

# --- Edge cost ---

"""
	EntryCountCost(obstacles, λ = 0; rule = UpperBound(), nodes = Val(4))

Expected number of entries on a straight edge between two states `(x, y, t)`, weighted by the severity of each
obstacle, plus `λ` times the duration. `nodes` is the number of Gauss points in time.
"""
struct EntryCountCost{K, O <: Tuple, T, R <: AbstractSideRule} <: CostFunctional
	obstacles::O
	λ::T
	rule::R
	EntryCountCost{K}(o::O, λ::T, rule::R) where {K, O, T, R} = new{K, O, T, R}(o, λ, rule)
end
EntryCountCost(obstacles, λ = 0.0; rule = UpperBound(), nodes::Val{K} = Val(4)) where {K} = EntryCountCost{K}(Tuple(obstacles), λ, rule)

@inline function _edge_entries(rule, ob::MovingObstacle, x0, v, t0, dt, ::Val{K}) where {K}
	x, w = _nodes(Val(K))
	r = zero(t0)
	dg = v - ob.velocity
	for i in 1:K
		t = t0 + x[i] * dt
		g = x0 + v * (x[i] * dt) - ob.position - ob.velocity * t
		r += w[i] * entry_rate(rule, joint_covariance(ob.error, t), ob.collision_set, g, dg)
	end
	return r * dt
end

function (cost::EntryCountCost{K})(x0::SVector{3}, xf::SVector{3}) where {K}
	dt = xf[3] - x0[3]
	dt > 0 || return oftype(dt, Inf)
	p, q = SVector(x0[1], x0[2]), SVector(xf[1], xf[2])
	v = (q - p) / dt
	return cost.λ * dt + sum(map(ob -> ob.severity * _edge_entries(cost.rule, ob, p, v, x0[3], dt, Val(K)), cost.obstacles))
end

"Expected entries along a path of states `(x, y, t)`, without the time term."
entry_count(cost::EntryCountCost, path) = sum(cost(path[i], path[i + 1]) - cost.λ * (path[i + 1][3] - path[i][3]) for i in 1:(length(path) - 1))

"Steering constraint of a robot that moves in any direction at a speed of at most `vmax`, by at most `reach` seconds."
struct BoundedSpeed{T} <: SteeringConstraints
	vmax::T
	reach::T
end
SpaceTimeSteering(cost::EntryCountCost, vmax, reach) = SteeringBVP(SingleIntegratorDynamics{2}(), cost, BoundedSpeed(vmax, reach))

end # module EntryCount
