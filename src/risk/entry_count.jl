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
using ..GaussianIntegrals: SQRT2, _phi, _Phi, _psi, _log_psi, _mass, _exp_mass, _truncated_mean, _nodes, gauss_legendre
using LinearAlgebra
using StaticArrays

export AbstractErrorModel, FrozenError, SettledError, PredictionError, TrackingLoop, ConstantVelocity, position_variance, velocity_variance, JointCovariance, joint_covariance
export MovingObstacle, collision_mass
export AbstractSideRule, OnePoint, OnePointTilted, UpperBound, LowerBound, LogQuadratic, GaussPoints
export EntryCountCost, side_flux, entry_rate, entry_count, SpaceTimeSteering, FirstOrder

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

include("side_rules.jl")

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

SpaceTimeSteering(cost::EntryCountCost, vmax, reach) = SteeringBVP(SingleIntegratorDynamics{2}(), cost, BoundedSpeed(vmax, reach))

end # module EntryCount
