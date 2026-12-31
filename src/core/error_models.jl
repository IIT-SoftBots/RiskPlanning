"""
Errors as random processes. One object serves both sides: `error_moments(model, t)` is the law that the entry counts
use, and `draw`, `transition` and `advance` are the same process for the Monte Carlo simulation.
"""
module ErrorModels

using ..Dynamics
using ..RiskCostsDefinitions
using LinearAlgebra
using Random
using StaticArrays

export AbstractErrorModel, NoError, FrozenError, RedrawnError, SettledError, TrackingLoop, ConstantVelocity
export ErrorMoments, error_moments, position_variance, velocity_variance
export draw, transition, advance, displace, is_static, is_redrawn, has_constant_moments
export BicycleError, PoseMoments, initial_moments, propagate_moments, turn_rates, mean_drift

"""
Supertype of the laws of an error over time. A distribution context (`GaussianContext`, `CauchyContext`) is the law of a
position at one time; an error model also says how the error moves.
"""
abstract type AbstractErrorModel end

"Covariances `Cov(w, w)`, `Cov(ẇ, w)` and `Cov(ẇ, ẇ)` of an error `w` at one time. Independent errors add up."
struct ErrorMoments{T}
	ww::SMatrix{2, 2, T, 4}
	vw::SMatrix{2, 2, T, 4}
	vv::SMatrix{2, 2, T, 4}
end
Base.:+(a::ErrorMoments, b::ErrorMoments) = ErrorMoments(a.ww + b.ww, a.vw + b.vw, a.vv + b.vv)
_isotropic(x::T) where {T} = SMatrix{2, 2, T, 4}(x, zero(T), zero(T), x)

"Is the error constant between the corners of a path?"
is_static(::AbstractErrorModel) = false
"Does a new draw replace the error at each step, given that the run was safe so far?"
is_redrawn(::AbstractErrorModel) = false
"Are `error_moments(model, t)` the same at every time? Then whatever depends on them alone can be computed once."
has_constant_moments(::AbstractErrorModel) = false

# --- Errors that do not move ---

"No error."
struct NoError <: AbstractErrorModel end
error_moments(::NoError, t) = (z = zero(SMatrix{2, 2, Float64, 4}); ErrorMoments(z, z, z))
draw(rng, ::NoError) = nothing
transition(::NoError, h) = nothing
advance(rng, ::NoError, state, step) = state
"Position `x` moved by the error."
displace(x, ::NoError, state) = x
is_static(::NoError) = true
has_constant_moments(::NoError) = true

"The error is drawn once and does not change during the motion (hypothesis H3). `law` is a distribution context."
struct FrozenError{N, T, C <: AbstractDistributionContext, L} <: AbstractErrorModel
	law::C
	factor::SMatrix{N, N, T, L}
end
"""
The error does not move, but every step of a simulation meets a new draw, conditioned on no contact so far (hypothesis H2).
At each single time it has the law of a frozen error, so the entry count is the same.
"""
struct RedrawnError{N, T, C <: AbstractDistributionContext, L} <: AbstractErrorModel
	law::C
	factor::SMatrix{N, N, T, L}
end
_factor(Σ::SMatrix{N, N, T, L}) where {N, T, L} = SMatrix{N, N, T, L}(cholesky(Symmetric(Σ)).L)
for E in (:FrozenError, :RedrawnError)
	@eval $E(law::AbstractDistributionContext) = $E(law, _factor(get_shape_matrix(law)))
	@eval $E(covariance::SMatrix) = $E(GaussianContext(covariance))
end
const StaticError = Union{FrozenError, RedrawnError}

error_moments(e::StaticError, t) = _static_moments(e.law)
_static_moments(law::GaussianContext{2}) = (z = zero(law.covariance); ErrorMoments(law.covariance, z, z))
_static_moments(::CauchyContext) = error("A Cauchy error has no covariance, so its entries are not counted here; use RDProb.")
draw(rng, e::StaticError) = _draw(rng, e.law, e.factor)
_draw(rng, ::GaussianContext, F::SMatrix{N, N, T}) where {N, T} = F * randn(rng, SVector{N, T})
_draw(rng, ::CauchyContext, F::SMatrix{N, N, T}) where {N, T} = F * randn(rng, SVector{N, T}) / abs(randn(rng, T))
transition(::StaticError, h) = nothing
advance(rng, ::StaticError, state, step) = state
displace(x, ::StaticError, state) = x + state
is_static(::StaticError) = true
is_redrawn(::RedrawnError) = true
has_constant_moments(::StaticError) = true

"""
	SettledError(position, velocity)

Constant covariances, position and velocity independent. It describes one time only, so it can be counted but not simulated.
"""
struct SettledError{T} <: AbstractErrorModel
	position::SMatrix{2, 2, T, 4}
	velocity::SMatrix{2, 2, T, 4}
end
error_moments(e::SettledError, t) = ErrorMoments(e.position, zero(e.position), e.velocity)
draw(rng, ::SettledError) = error("SettledError has no dynamics to simulate; use TrackingLoop.")
has_constant_moments(::SettledError) = true

# --- Errors with a velocity: linear dynamics, the same on both axes ---

"""
	TrackingLoop(; Kp, Kd, position_std)

Tracking error of a robot with mass along each axis, `dv = (-Kp w - Kd v) dt + sqrt(noise) dB`, settled.
"""
struct TrackingLoop{T} <: AbstractErrorModel
	Kp::T
	Kd::T
	noise::T
end
TrackingLoop(; Kp, Kd, position_std) = TrackingLoop(promote(float(Kp), float(Kd), 2 * Kp * Kd * position_std^2)...)
position_variance(r::TrackingLoop) = r.noise / (2 * r.Kp * r.Kd)
velocity_variance(r::TrackingLoop) = r.noise / (2 * r.Kd)
error_moments(e::TrackingLoop{T}, t) where {T} = ErrorMoments(_isotropic(position_variance(e)), _isotropic(zero(T)), _isotropic(velocity_variance(e)))
has_constant_moments(::TrackingLoop) = true

"""
	ConstantVelocity(; position_std, velocity_std = 0, noise = 0)

Prediction error of an obstacle along each axis: initial errors of position and velocity, and a velocity that drifts
as a random walk of intensity `noise` (in m/s^1.5). With the defaults, an object that stands still at an unknown place.
"""
struct ConstantVelocity{T} <: AbstractErrorModel
	position::T
	velocity::T
	noise::T
end
ConstantVelocity(; position_std, velocity_std = 0.0, noise = 0.0) = ConstantVelocity(float(position_std)^2, float(velocity_std)^2, float(noise)^2)
"Variance of the position, covariance of position and velocity, and variance of the velocity along one axis."
axis_moments(o::ConstantVelocity, t) =
	(o.position + o.velocity * t^2 + o.noise * t^3 / 3, o.velocity * t + o.noise * t^2 / 2, o.velocity + o.noise * t)
error_moments(e::ConstantVelocity, t) = ErrorMoments(map(_isotropic, axis_moments(e, t))...)
"An obstacle that stands still at an unknown place."
has_constant_moments(e::ConstantVelocity) = iszero(e.velocity) && iszero(e.noise)

const LinearError = Union{TrackingLoop, ConstantVelocity}
_system(e::TrackingLoop) = (SMatrix{2, 2}(0.0, -e.Kp, 1.0, -e.Kd), e.noise)
_system(e::ConstantVelocity) = (SMatrix{2, 2}(0.0, 0.0, 1.0, 0.0), e.noise)
_initial_variances(e::TrackingLoop) = (position_variance(e), velocity_variance(e))
_initial_variances(e::ConstantVelocity) = (e.position, e.velocity)

# The state is a matrix: rows are position and velocity, columns the two axes.
_normal(rng) = randn(rng, SMatrix{2, 2, Float64, 4})
function draw(rng, e::LinearError)
	p, v = _initial_variances(e)
	return Diagonal(SVector(sqrt(p), sqrt(v))) * _normal(rng)
end
"Transition matrix and factor of the noise over a step `h`, by Van Loan's matrix exponential: exact for any step."
function transition(e::LinearError, h)
	A, s2 = _system(e)
	M = zeros(4, 4)
	M[1:2, 1:2] = -A
	M[2, 4] = s2
	M[3:4, 3:4] = A'
	E = exp(M * h)
	F = E[3:4, 3:4]'
	Q = F * E[1:2, 3:4]
	return SMatrix{2, 2, Float64, 4}(F), SMatrix{2, 2, Float64, 4}(cholesky(Symmetric((Q + Q') / 2 + 1e-18I)).L)
end
advance(rng, ::LinearError, z, (F, L)) = F * z + L * _normal(rng)
displace(x, ::LinearError, z) = x + z[1, :]

include("bicycle_error.jl")

end # module ErrorModels
