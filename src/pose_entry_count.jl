"""
Entry count for a robot with an uncertain heading.

The pose error is Gaussian in exponential coordinates `ξ = (ρ, θ)`, so positions follow a banana. For a fixed heading
error `θ` the position error `V(θ) ρ` is an ordinary Gaussian, and the collision set is a polygon. The rules below
differ in how they treat the remaining integral over `θ`.
"""
module PoseEntryCount

using ..Geometry
using ..Dynamics
using ..EntryCount
using ..EntryCount: _phi, _psi, _nodes, _side_integral, _window, _mass, _truncated_mean, _log_psi
using LinearAlgebra
using StaticArrays

export BicycleError, PoseMoments, initial_moments, propagate_moments, PoseObstacle
export AbstractHeadingRule, HeadingGrid, PeakHeading, FlatFaces, FixedHeading, pose_entry_rate, pose_entry_count

const J2 = SMatrix{2, 2, Float64, 4}(0, 1, -1, 0)

# --- Error of a bicycle that follows a path ---

"""
	BicycleError(dynamics; speed_std, steer_std, memory = 0.3, along = 0, lateral = 0, heading = 0)

Speed and steering angle follow their commands with a delay `memory` and are disturbed. `speed_std` and `steer_std` are
the standard deviations that the disturbances alone would produce. The feedback corrects the speed by
`-along * (error ahead)` and the steering angle by `-lateral * (error to the left) - heading * (heading error)`.
With zero gains the pose error grows as in dead reckoning.

State of the linear error: `(ρ₁, ρ₂, θ, δv, δφ)`.
"""
struct BicycleError{T}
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

function _drift(e::BicycleError{T}, v, κ) where {T}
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

Moments after `dt` at nominal speed `v` and curvature `κ`, for the linear dynamics of the exponential coordinates. Terms
of second order (drift of the mean, skew) were tried and did not make the entry count more accurate.
"""
function propagate_moments(e::BicycleError, s::PoseMoments{T}, v, κ, dt; step = 0.05) where {T}
	dt <= 0 && return s
	A = _drift(e, v, κ)
	Q = SMatrix{5, 5, T, 25}(Diagonal(SVector(0, 0, 0, 2e.speed_std^2 / e.memory, 2e.steer_std^2 / e.memory)))
	rate(m, P) = (A * m, A * P + P * A' + Q)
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

"Obstacle of fixed orientation, predicted to move at constant velocity. `shape` is the obstacle itself."
struct PoseObstacle{M, T}
	position::SVector{2, T}
	velocity::SVector{2, T}
	shape::ConvexPolygon{M, T}
	error::ConstantVelocity{T}
	severity::T
end
PoseObstacle(p, v, S, e) = PoseObstacle(p, v, S, e, 1.0)

# --- Geometry of contact ---

_edge(S::ConvexPolygon{M}, i) where {M} = (S.vertices[i], S.vertices[mod1(i + 1, M)])
function _support(S::ConvexPolygon, n)
	best, k = -Inf, 1
	for i in eachindex(S.vertices)
		d = dot(S.vertices[i], n)
		d > best && ((best, k) = (d, i))
	end
	return S.vertices[k]
end

"""
Side `k` of the collision set `R(α) robot - obstacle`. Returns its start, tangent, normal, length, the arm on the robot
at the start, and `1` if the arm moves along the side (side of the robot) or `0` (side of the obstacle).
"""
@inline function _face(robot::ConvexPolygon{M}, shape, α, k) where {M}
	R = rotation(α)
	if k <= M
		p, q = _edge(robot, k)
		a, e = R * p, R * (q - p)
		l = norm(e)
		τ = e / l
		n = SVector(τ[2], -τ[1])
		b = -_support(shape, -n)
		return a + b, τ, n, l, a, 1.0
	end
	p, q = _edge(shape, k - M)
	e = p - q
	l = norm(e)
	τ = e / l
	n = SVector(τ[2], -τ[1])
	a = R * _support(robot, R' * n)
	return a - p, τ, n, l, a, 0.0
end
_faces(::ConvexPolygon{M}, ::ConvexPolygon{N}) where {M, N} = M + N

# --- One heading ---

"Nominal state at one time: pose, speed, curvature, moments of the robot error, obstacle relative to the robot."
struct Encounter{T, E}
	pose::SVector{3, T}
	v::T
	κ::T
	moments::PoseMoments{T}
	offset::SVector{2, T}  # nominal position of the obstacle minus that of the robot
	velocity::SVector{2, T}
	ww::T
	wv::T
	vv::T
	error::E
end
function Encounter(error::BicycleError, pose, v, κ, moments, ob::PoseObstacle, t)
	o = ob.error
	return Encounter(pose, v, κ, moments, ob.position + ob.velocity * t - SVector(pose[1], pose[2]), ob.velocity,
		o.position + o.velocity * t^2 + o.noise * t^3 / 3, o.velocity * t + o.noise * t^2 / 2, o.velocity + o.noise * t, error)
end
_heading(c::Encounter) = (c.moments.mean[3], sqrt(c.moments.cov[3, 3]))

const _I2 = SMatrix{2, 2, Float64, 4}(1, 0, 0, 1)

"""
	heading_flux(c, robot, shape, θ; rule, faces) -> density of θ times rate of entries for that heading error

`rule` integrates along the sides: `GaussPoints{N}()`, or `UpperBound()` for a bound.
"""
function heading_flux(c::Encounter, robot, shape, θ; rule = GaussPoints{3}(), banana = true, turn = true)
	G = -rotation(c.pose[3]) * (banana ? twist_translation(θ) : _I2)
	return sum(f -> _face_flux(c, robot, shape, θ, G, f, rule, turn), 1:_faces(robot, shape))
end
"Flux through side `f` for one heading error, times the density of that heading error."
function _face_flux(c::Encounter, robot, shape, θ, G, f, rule, turn)
	μ, P = c.moments.mean, c.moments.cov
	i, j, keep = SVector(1, 2), SVector(3, 4), SVector(1, 2, 4, 5)
	k = P[keep, 3] / P[3, 3]
	dθ = θ - μ[3]
	m = μ[keep] + k * dθ
	C = P[keep, keep] - k * k' * P[3, 3]
	Ci, Cx, Cu = C[i, i], C[i, j], C[j, j]
	mz = c.offset + G * m[i]
	Cz = G * Ci * G' + c.ww * _I2
	W = inv(Cz)
	x0, τ, n, l, a0, moving = _face(robot, shape, c.pose[3] + θ, f)
	s⊥ = sqrt(dot(n, Cz * n))
	q = 1 / sqrt(dot(τ, W * τ))
	s0 = -q^2 * dot(τ, W * (x0 - mz))
	A = _phi(dot(x0 - mz, n) / s⊥) / s⊥
	A *= exp(-dθ^2 / (2P[3, 3])) / sqrt(2π * P[3, 3])
	A < 1e-30 && return 0.0
	Ku = (G * Cx)' * W # speed and steering errors given the position
	Cuu = Cu - Ku * (G * Cx)
	Ko = c.wv * W # velocity error of the obstacle given the position
	Coo = c.vv * _I2 - c.wv * Ko
	Cuo = -c.wv * Ku
	rates = turn_rates(c.error.dynamics, c.v, c.κ)
	ω = c.v * c.κ
	ahead = SVector(cos(c.pose[3] + θ), sin(c.pose[3] + θ))
	# closing speed at arc length s: mean and variance are quadratic in s
	function closing(s)
		d = x0 + s * τ - mz
		arm = a0 + (moving * s) * τ
		r = turn ? dot(J2 * arm, n) : 0.0
		g = SVector(dot(ahead, n) + rates[1] * r, rates[2] * r)
		mean = c.v * dot(ahead, n) + ω * r + dot(g, m[j] + Ku * d) - dot(c.velocity + Ko * d, n)
		var = dot(g, Cuu * g) + dot(n, Coo * n) - 2dot(g, Cuo * n)
		return mean, max(var, 1e-12)
	end
	return A * _quadratic_side(rule, closing, s0, q, l)
end

"`∫ φ(u) E(closing speed)⁺ du` along a side, `u = (s - s0) / q`."
function _quadratic_side(::GaussPoints{N}, closing, s0, q, l) where {N}
	u0, u1 = _window(-s0 / q, (l - s0) / q, 0.0, Val(N))
	lo, hi = s0 + q * u0, s0 + q * u1
	x, w = _nodes(Val(N))
	t = 0.0
	for i in 1:N
		s = lo + (hi - lo) * x[i]
		m, v = closing(s)
		σ = sqrt(v)
		t += w[i] * _phi((s - s0) / q) * σ * _psi(m / σ)
	end
	return t * (hi - lo) / q
end
function _quadratic_side(rule::UpperBound, closing, s0, q, l)
	(m0, v0), (mh, _), (m1, v1) = closing(0.0), closing(l / 2), closing(l)
	σ = sqrt(max(v0, v1)) # the variance is convex in s, so it is largest at an end
	bend = 2 * (m0 - 2mh + m1) # mean(s) = m0 + b x + bend x², x = s / l
	b = m1 - m0 - bend
	if bend >= 0 # convex: below its chord
		start, slope = m0, m1 - m0
	else # concave: below any tangent; take the point closest to the peak of the density
		x = clamp(s0 / l, 0.0, 1.0)
		slope = b + 2bend * x
		start = m0 - bend * x^2
	end
	return σ * _side_integral(rule, (start + slope * s0 / l) / σ, slope * q / l / σ, -s0 / q, (l - s0) / q)
end

# --- Rules for the integral over the heading ---

"How the heading is integrated."
abstract type AbstractHeadingRule end
"`N` equally spaced headings within `width` standard deviations. Converges fast; the reference."
struct HeadingGrid{R} <: AbstractHeadingRule
	n::Int
	width::Float64
	side::R
end
HeadingGrid(n = 81; width = 7.0, side = GaussPoints{6}()) = HeadingGrid(n, width, side)
"`N` Gauss-Hermite nodes around the heading at which entries are most likely, scaled by the curvature there."
struct PeakHeading{N, R} <: AbstractHeadingRule
	side::R
end
PeakHeading{N}(side = GaussPoints{3}()) where {N} = PeakHeading{N, typeof(side)}(side)
"""
One tangent plane per pair of an edge and the corner that touches it, at the most likely contact of that pair: no
integral over the heading. A pair is in contact on a range of headings only.
"""
struct FlatFaces{R} <: AbstractHeadingRule
	side::R
end
FlatFaces() = FlatFaces(UpperBound())
"One Gaussian for the position, and the robot at its nominal heading."
struct FixedHeading <: AbstractHeadingRule end

function pose_entry_rate(r::HeadingGrid, c::Encounter, robot, shape; kw...)
	m, s = _heading(c)
	h = 2r.width / (r.n - 1)
	return h * s * sum(heading_flux(c, robot, shape, m + s * (-r.width + h * (i - 1)); rule = r.side, kw...) for i in 1:(r.n))
end

const _HERMITE = (
	(SVector(0.0), SVector(1.0)), nothing,
	(SVector(-sqrt(3), 0.0, sqrt(3)), SVector(1 / 6, 2 / 3, 1 / 6)), nothing,
	(SVector(-2.8569700138728056, -1.3556261799742659, 0.0, 1.3556261799742659, 2.8569700138728056), SVector(0.011257411327720693, 0.22207592200561266, 0.5333333333333333, 0.22207592200561266, 0.011257411327720693)),
)

function pose_entry_rate(r::PeakHeading{N}, c::Encounter, robot, shape) where {N}
	m, s = _heading(c)
	f(θ) = log(heading_flux(c, robot, shape, θ; rule = UpperBound()) + 1e-300) # smooth in θ
	# the peak lies between the mean and the heading that contact would need: start from the best of a few headings
	θ = m + s * argmax(z -> f(m + s * z), (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0))
	θ, w = _peak(f, θ, s)
	x, g = _HERMITE[N]
	return sum(g[i] * heading_flux(c, robot, shape, θ + w * x[i]; rule = r.side) * exp(x[i]^2 / 2) for i in 1:N) * sqrt(2π) * w
end
"Maximum of `f` near `θ` by Newton steps with finite differences, and the width of the Gaussian that fits there."
function _peak(f, θ, s; steps = 3)
	w = s / 2
	for _ in 1:steps
		h = w / 2
		a, b, d = f(θ - h), f(θ), f(θ + h)
		H = min((a - 2b + d) / h^2, -0.8 / s^2)
		θ += clamp(-(d - a) / (2h * H), -s, s)
		w = clamp(1 / sqrt(-H), 0.1s, 1.1s)
	end
	return θ, w
end

"""
Flat faces. The unknowns are `y = (ρ₁, ρ₂, θ, δv, δφ, w, ẇ)`, jointly Gaussian. On each side, the distance `N` to the
side, the position `T` along it and the closing speed are linearised at the most likely contact `y*`. They are then
jointly Gaussian, and the flux has the form of a side of a polygon that does not turn. The range of headings of the pair
enters as the probability that the heading lies in it, given the contact.
"""
function pose_entry_rate(r::FlatFaces, c::Encounter, robot, shape)
	μ, P = c.moments.mean, c.moments.cov
	mθ, sθ = _heading(c)
	R̄ = rotation(c.pose[3])
	rates, ω = turn_rates(c.error.dynamics, c.v, c.κ), c.v * c.κ
	k = P[SVector(1, 2), 3] / P[3, 3]
	Cρ = P[SVector(1, 2), SVector(1, 2)] - k * k' * P[3, 3]
	ρ̄ = μ[SVector(1, 2)]
	total = 0.0
	lo, hi = mθ - 6sθ, mθ + 6sθ
	cuts = _switches(robot, shape, c.pose[3], lo, hi)
	for f in 1:_faces(robot, shape), piece in 1:(length(cuts) - 1)
		θa, θb = cuts[piece] + 1e-9, cuts[piece + 1] - 1e-9
		θb > θa || continue
		# half the squared Mahalanobis distance of the contact, for a given heading error, and the contact itself
		function contact(θ)
			x0, τ, n, l, a0, moving = _face(robot, shape, c.pose[3] + θ, f)
			G = -R̄ * twist_translation(θ)
			dθ = θ - mθ
			mρ = ρ̄ + k * dθ
			mz = c.offset + G * mρ
			Cz = G * Cρ * G' + c.ww * _I2
			W = inv(Cz)
			s = clamp(-dot(τ, W * (x0 - mz)) / dot(τ, W * τ), 0.0, l)
			d = x0 + s * τ - mz
			return (dot(d, W * d) + (dθ / sθ)^2) / 2, s, mρ + Cρ * (G' * (W * d)), W * d
		end
		θ = _minimise(θ -> contact(θ)[1], θa, θb)
		contact(θ)[1] > 40 && continue
		_, s, ρ, _ = contact(θ)
		α = c.pose[3] + θ
		x0, τ, n, l, a0, moving = _face(robot, shape, α, f)
		V = twist_translation(θ)
		G = -R̄ * V
		arm = a0 + (moving * s) * τ
		x = x0 + s * τ # relative position of the contact
		w_ob = x - c.offset - G * ρ # error of the obstacle at the contact
		h = 1e-5
		dz = -R̄ * ((twist_translation(θ + h) - twist_translation(θ - h)) / 2h) * ρ
		# turning by dθ moves the contact point of the robot by J arm; a side of the robot also turns its own axes
		slip = dz - J2 * arm
		Nθ = dot(n, slip)
		Tθ = dot(τ, slip)
		ahead = SVector(cos(α), sin(α))
		i, i2 = SVector(1, 2), SVector(4, 5)
		# errors of speed and steering, and obstacle velocity, expected at the contact
		B = P[i2, SVector(1, 2, 3)] / P[SVector(1, 2, 3), SVector(1, 2, 3)]
		u = μ[i2] + B * (vcat(ρ, SVector(θ)) - μ[SVector(1, 2, 3)])
		ov = c.velocity + (c.wv / c.ww) * w_ob
		spin = ω + dot(rates, u)
		speed = c.v + u[1]
		S0 = speed * dot(ahead, n) + spin * dot(J2 * arm, n) - dot(ov, n)
		# a side of the robot turns with it, so only the obstacle changes direction; on a side of the obstacle, the robot does
		Sθ = moving == 1 ? -dot(ov, J2 * n) : speed * dot(J2 * ahead, n) - spin * dot(arm, n)
		ST = moving * spin * dot(J2 * τ, n) # the arm grows along the side of the robot
		Su = SVector(dot(ahead, n) + rates[1] * dot(J2 * arm, n), rates[2] * dot(J2 * arm, n))
		# rows of the linear map from y to (N, T, closing speed); T enters the last one through ST
		rowN = vcat(G' * n, SVector(Nθ, 0.0, 0.0), n, zero(n))
		rowT = vcat(G' * τ, SVector(Tθ, 0.0, 0.0), τ, zero(τ))
		rowS = vcat(zero(n), SVector(Sθ, Su[1], Su[2]), zero(n), -n) + ST * rowT
		cov(a, b) = dot(a[SVector(1, 2, 3, 4, 5)], P * b[SVector(1, 2, 3, 4, 5)]) + c.ww * dot(a[SVector(6, 7)], b[SVector(6, 7)]) +
			c.wv * (dot(a[SVector(6, 7)], b[SVector(8, 9)]) + dot(a[SVector(8, 9)], b[SVector(6, 7)])) + c.vv * dot(a[SVector(8, 9)], b[SVector(8, 9)])
		ystar = vcat(ρ, SVector(θ), u, w_ob, ov - c.velocity)
		ȳ = vcat(μ, zero(SVector{4, Float64}))
		mN, mT, mS = dot(rowN, ȳ - ystar), s + dot(rowT, ȳ - ystar), S0 + dot(rowS, ȳ - ystar)
		vN = cov(rowN, rowN)
		kT, kS = cov(rowT, rowN) / vN, cov(rowS, rowN) / vN
		mT, mS = mT - kT * mN, mS - kS * mN
		vT = cov(rowT, rowT) - kT^2 * vN
		cTS = cov(rowT, rowS) - kT * kS * vN
		vS = cov(rowS, rowS) - kS^2 * vN
		q = sqrt(vT)
		σ = sqrt(max(vS - cTS^2 / vT, 1e-12))
		a, b, u0, u1 = mS / σ, cTS / q / σ, -mT / q, (l - mT) / q
		flux = _phi(mN / sqrt(vN)) / sqrt(vN) * σ * _side_integral(r.side, a, b, u0, u1)
		# heading given the contact: conditional on N = 0 and on the likely place along the side, weighted by the closing speed
		rowθ = SVector(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
		kθ = cov(rowθ, rowN) / vN
		cθT, cθS = cov(rowθ, rowT) - kθ * kT * vN, cov(rowθ, rowS) - kθ * kS * vN
		û = clamp(_truncated_mean(u0, u1), u0, u1)
		_, slope, _ = _log_psi(a + b * û)
		û = clamp(û + b * slope, u0, u1)
		vθ = max(cov(rowθ, rowθ) - kθ^2 * vN - cθT^2 / vT, 1e-12)
		m = mθ - kθ * mN + cθT / q * û + (cθS - cθT * cTS / vT) * slope / σ
		inside = _mass((θa - m) / sqrt(vθ), (θb - m) / sqrt(vθ))
		total += flux * inside
	end
	return total
end
"Heading errors at which an edge of the robot is parallel to an edge of the obstacle: there the touching corner changes."
function _switches(robot::ConvexPolygon{M}, shape::ConvexPolygon{N}, heading, lo, hi) where {M, N}
	cuts = [lo, hi]
	for i in 1:M, j in 1:N
		(p, q), (a, b) = _edge(robot, i), _edge(shape, j)
		d = atan(a[2] - b[2], a[1] - b[1]) - atan(q[2] - p[2], q[1] - p[1]) - heading # opposite directions
		for k in ceil(Int, (lo - d) / 2π):floor(Int, (hi - d) / 2π)
			push!(cuts, d + 2π * k)
		end
	end
	sort!(cuts)
	return [x for (i, x) in enumerate(cuts) if i == 1 || x - cuts[i - 1] > 1e-7]
end
"Minimum of a function with one valley on `[a, b]`."
function _minimise(f, a, b)
	g = (sqrt(5) - 1) / 2
	x, y = b - g * (b - a), a + g * (b - a)
	fx, fy = f(x), f(y)
	while b - a > 1e-5
		if fx < fy
			b, y, fy = y, x, fx
			x = b - g * (b - a)
			fx = f(x)
		else
			a, x, fx = x, y, fy
			y = a + g * (b - a)
			fy = f(y)
		end
	end
	return (a + b) / 2
end

function pose_entry_rate(::FixedHeading, c::Encounter, robot, shape)
	P, R̄ = c.moments.cov, rotation(c.pose[3])
	pos = R̄ * SMatrix{2, 5, Float64, 10}(1, 0, 0, 1, 0, 0, 0, 0, 0, 0)
	vel = R̄ * SMatrix{2, 5, Float64, 10}(0, 0, 0, 0, 0, c.v, 1, 0, 0, 0)
	J = JointCovariance(pos * P * pos' + c.ww * _I2, vel * P * pos' + c.wv * _I2, vel * P * vel' + c.vv * _I2)
	S = minkowski_difference(ConvexPolygon([R̄ * v for v in robot.vertices]), shape)
	return entry_rate(GaussPoints{12}(), J, S, -c.offset, c.v * SVector(cos(c.pose[3]), sin(c.pose[3])) - c.velocity)
end

"""
	pose_entry_count(rule, error, robot, obstacles, start, speed, path, moments; nodes = 6, step = 0.5) -> (count, moments)

Expected entries along a path of `ArcSegment`s driven at constant speed. `robot` is the body, drawn around the rear
axle. The moments at the end of the path are returned, so that the next edge can start from them.
"""
function pose_entry_count(rule::AbstractHeadingRule, error::BicycleError, robot, obstacles, start::SVector{3}, speed, path, moments::PoseMoments; t0 = 0.0, nodes::Val{K} = Val(6), step = 0.5) where {K}
	x, w = _nodes(Val(K))
	total, t, pose = 0.0, t0, start
	for arc in path
		T = arc.length / speed
		pieces = max(1, ceil(Int, T / step))
		dt = T / pieces
		for _ in 1:pieces
			last, here = 0.0, moments
			for i in 1:K
				here = propagate_moments(error, here, speed, arc.curvature, (x[i] - last) * dt)
				last = x[i]
				p = propagate(pose, arc, speed * x[i] * dt)
				for ob in obstacles
					total += w[i] * dt * ob.severity * pose_entry_rate(rule, Encounter(error, p, speed, arc.curvature, here, ob, t + x[i] * dt), robot, ob.shape)
				end
			end
			moments = propagate_moments(error, moments, speed, arc.curvature, dt)
			pose = propagate(pose, arc, speed * dt)
			t += dt
		end
	end
	return total, moments
end

end # module PoseEntryCount
