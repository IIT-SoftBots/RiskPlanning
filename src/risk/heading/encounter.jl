# Robot and one obstacle at one time.

"Nominal state at one time: pose, speed, curvature, moments of the robot error, obstacle relative to the robot."
struct Encounter{T, E <: BicycleError}
	pose::SVector{3, T}
	v::T
	κ::T
	moments::PoseMoments{T}
	offset::SVector{2, T}  # nominal position of the obstacle minus that of the robot
	velocity::SVector{2, T}
	# error of the obstacle along one axis: variance of the position, covariance with the velocity, variance of the velocity
	ww::T
	wv::T
	vv::T
	error::E
end
Encounter(error::BicycleError, pose, v, κ, moments, o::Obstacle, t) =
	Encounter(pose, v, κ, moments, nominal_position(o.motion, t) - SVector(pose[1], pose[2]), o.motion.velocity, _axis_moments(o.error, t)..., error)
_axis_moments(e::ConstantVelocity, t) = axis_moments(e, t)
_axis_moments(::NoError, t) = (0.0, 0.0, 0.0)
_axis_moments(e::AbstractErrorModel, t) = error("With an uncertain heading, the obstacle needs a ConstantVelocity error, not $(typeof(e)).")

"Mean and standard deviation of the heading error."
_heading(c::Encounter) = (c.moments.mean[3], sqrt(c.moments.cov[3, 3]))
_spin(c::Encounter) = c.v * c.κ
_turn_rates(c::Encounter) = turn_rates(c.error.dynamics, c.v, c.κ)

"Regression of the other errors `(ρ₁, ρ₂, δv, δφ)` on the heading error: slope, and covariance for a known heading."
function _given_heading(c::Encounter)
	P = c.moments.cov
	keep = SVector(1, 2, 4, 5)
	k = P[keep, 3] / P[3, 3]
	return k, P[keep, keep] - k * k' * P[3, 3]
end
