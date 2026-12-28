# Pose error of a bicycle that follows a path of arcs.

"""
	BicycleError(dynamics; speed_std, steer_std, memory = 0.3, along = 0, lateral = 0, heading = 0)

Speed and steering angle follow their commands with a delay `memory` and are disturbed. `speed_std` and `steer_std` are
the standard deviations that the disturbances alone would produce. The feedback corrects the speed by
`-along * (error ahead)` and the steering angle by `-lateral * (error to the left) - heading * (heading error)`.
With zero gains the pose error grows as in dead reckoning.

State of the linear error: `(ρ₁, ρ₂, θ, δv, δφ)`.
"""
struct BicycleError{T} <: AbstractErrorModel
	dynamics::BicycleDynamics{T}
	speed_std::T
	steer_std::T
	memory::T
	along::T
	lateral::T
	heading::T
end
BicycleError(d::BicycleDynamics; speed_std, steer_std, memory = 0.3, along = 0.0, lateral = 0.0, heading = 0.0) =
	BicycleError(d, promote(speed_std, steer_std, memory, along, lateral, heading)...)

"Rates of turn caused by an error of speed and by an error of steering angle, at speed `v` and curvature `κ`."
turn_rates(d::BicycleDynamics, v, κ) = SVector(κ, v * (1 + (κ * d.wheelbase)^2) / d.wheelbase)

"Matrix of the linear dynamics of the error state."
function drift_matrix(e::BicycleError{T}, v, κ) where {T}
	c = turn_rates(e.dynamics, v, κ)
	ω, m = v * κ, 1 / e.memory
	return SMatrix{5, 5, T, 25}(
		0, -ω, 0, -e.along * m, 0,
		ω, 0, 0, 0, -e.lateral * m,
		0, v, 0, 0, -e.heading * m,
		1, 0, c[1], -m, 0,
		0, 0, c[2], 0, -m,
	)
end

"""
	mean_drift(error, v, κ, P)

How fast noise moves the mean of the error state, to second order, if its covariance is `P`. With `ξ = (ρ, θ)` and the
errors `ν = (δv, 0, δω)` of speed and turn rate, the exact equation is `ξ̇ = -[ū, ξ] + ν + [ξ, ν] / 2 + ...`, and

- the turn rate is not linear: `δω ≈ κ δv + g δφ + (1 + κ²L²) (δv δφ + v κ L δφ²) / L`. Noise makes the vehicle turn more;
- poses compose by rotation: the term `[ξ, ν] / 2`;
- the feedback measures the position `ρ + θ J ρ / 2`, not `ρ`.
"""
function mean_drift(e::BicycleError{T}, v, κ, P) where {T}
	L = e.dynamics.wheelbase
	c, m = turn_rates(e.dynamics, v, κ), 1 / e.memory
	turn(i) = c[1] * P[4, i] + c[2] * P[5, i] # covariance of the turn rate with a component of the state
	return SVector{5, T}(
		turn(2) / 2,
		(P[3, 4] - turn(1)) / 2,
		(1 + (κ * L)^2) * (v * κ * P[5, 5] + P[4, 5] / L),
		e.along * m * P[3, 2] / 2,
		-e.lateral * m * P[3, 1] / 2,
	)
end

"Mean and covariance of the error state `(ρ₁, ρ₂, θ, δv, δφ)`."
struct PoseMoments{T}
	mean::SVector{5, T}
	cov::SMatrix{5, 5, T, 25}
end
"Independent errors of position and heading; speed and steering disturbed as in the steady state without feedback."
initial_moments(e::BicycleError; position_std, heading_std) =
	PoseMoments(zero(SVector{5, Float64}), SMatrix{5, 5}(Diagonal(SVector(position_std^2, position_std^2, heading_std^2, e.speed_std^2, e.steer_std^2))))

"""
	propagate_moments(error, moments, v, κ, dt)

Moments after `dt` at nominal speed `v` and curvature `κ`. The covariance follows the linear dynamics of the exponential
coordinates, the mean also the drift of second order (`mean_drift`). Not included: the skew, which is of the same order as
the drift, and corrections of the covariance, which are smaller.
"""
function propagate_moments(e::BicycleError, s::PoseMoments{T}, v, κ, dt; step = 0.05) where {T}
	dt <= 0 && return s
	A = drift_matrix(e, v, κ)
	Q = SMatrix{5, 5, T, 25}(Diagonal(SVector(0, 0, 0, 2e.speed_std^2 / e.memory, 2e.steer_std^2 / e.memory)))
	rate(m, P) = (A * m + mean_drift(e, v, κ, P), A * P + P * A' + Q)
	n = ceil(Int, dt / step)
	h = dt / n
	m, P = s.mean, s.cov
	for _ in 1:n
		m1, P1 = rate(m, P)
		m2, P2 = rate(m + h / 2 * m1, P + h / 2 * P1)
		m3, P3 = rate(m + h / 2 * m2, P + h / 2 * P2)
		m4, P4 = rate(m + h * m3, P + h * P3)
		m += h / 6 * (m1 + 2m2 + 2m3 + m4)
		P += h / 6 * (P1 + 2P2 + 2P3 + P4)
	end
	return PoseMoments(m, (P + P') / 2)
end

"Transition over a step `h`: decay of the disturbances and size of the kicks that keep their variance."
transition(e::BicycleError, h) = (h = h, decay = exp(-h / e.memory), kick = sqrt(1 - exp(-2h / e.memory)))
