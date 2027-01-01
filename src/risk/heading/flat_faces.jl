# One tangent plane per edge and corner.

"""
One tangent plane per pair of an edge and the corner that touches it, at the most likely contact of that pair: no
integral over the heading. A pair is in contact on a range of headings only.
"""
struct FlatFaces{R} <: AbstractHeadingRule
	side::R
end
FlatFaces() = FlatFaces(UpperBound())

"""
Flat faces. The unknowns are `y = (ρ₁, ρ₂, θ, δv, δφ, w, ẇ)`, jointly Gaussian. On each side, the distance `N` to the
side, the position `T` along it and the closing speed are linearised at the most likely contact `y*`. They are then
jointly Gaussian, and the flux has the form of a side of a polygon that does not turn. The range of headings of the pair
enters as the probability that the heading lies in it, given the contact.
"""
function pose_entry_rate(r::FlatFaces, c::Encounter, g::NamedTuple)
	(; robot, shape) = g
	m, s = _heading(c)
	cuts = _switches(robot, shape, c.pose[3], m - 6s, m + 6s)
	total = 0.0
	for f in 1:_faces(robot, shape), piece in 1:(length(cuts) - 1)
		θa, θb = cuts[piece] + 1e-9, cuts[piece + 1] - 1e-9
		θb > θa || continue
		θ = _minimise(θ -> _contact_at(c, robot, shape, f, θ)[1], θa, θb)
		distance, s, ρ = _contact_at(c, robot, shape, f, θ)
		distance > 40 && continue
		plane = _tangent_plane(c, robot, shape, f, θ, s, ρ)
		total += _plane_flux(r.side, c, plane, θa, θb)
	end
	return total
end

"Half the squared Mahalanobis distance of the likeliest contact on side `f` at heading error `θ`, its place on the side, and `ρ`."
function _contact_at(c::Encounter, robot, shape, f, θ)
	μ, P = c.moments.mean, c.moments.cov
	mθ, sθ = _heading(c)
	i = SVector(1, 2)
	k = P[i, 3] / P[3, 3]
	Cρ = P[i, i] - k * k' * P[3, 3]
	x0, τ, n, l, _, _ = _face(robot, shape, rotation(c.pose[3] + θ), f)
	G = -rotation(c.pose[3]) * twist_translation(θ)
	dθ = θ - mθ
	mρ = μ[i] + k * dθ
	mz = c.offset + G * mρ
	W = inv(G * Cρ * G' + c.ww * _I2)
	s = clamp(-dot(τ, W * (x0 - mz)) / dot(τ, W * τ), 0.0, l)
	d = x0 + s * τ - mz
	return (dot(d, W * d) + (dθ / sθ)^2) / 2, s, mρ + Cρ * (G' * (W * d))
end

"Rows of the linear maps from `y` to `(N, T, closing speed)` at the contact, and their values at the mean of `y`."
function _tangent_plane(c::Encounter, robot, shape, f, θ, s, ρ)
	μ, P = c.moments.mean, c.moments.cov
	R̄ = rotation(c.pose[3])
	rates, ω = _turn_rates(c), _spin(c)
	α = c.pose[3] + θ
	x0, τ, n, l, a0, moving = _face(robot, shape, rotation(α), f)
	G = -R̄ * twist_translation(θ)
	arm = a0 + (moving * s) * τ
	x = x0 + s * τ # relative position of the contact
	w_ob = x - c.offset - G * ρ # error of the obstacle at the contact
	h = 1e-5
	dz = -R̄ * ((twist_translation(θ + h) - twist_translation(θ - h)) / 2h) * ρ
	# turning by dθ moves the contact point of the robot by J arm; a side of the robot also turns its own axes
	slip = dz - J2 * arm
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
	rowN = vcat(G' * n, SVector(dot(n, slip), 0.0, 0.0), n, zero(n))
	rowT = vcat(G' * τ, SVector(dot(τ, slip), 0.0, 0.0), τ, zero(τ))
	rowS = vcat(zero(n), SVector(Sθ, Su[1], Su[2]), zero(n), -n) + ST * rowT # T enters the closing speed through ST
	gap = vcat(μ, zero(SVector{4, Float64})) - vcat(ρ, SVector(θ), u, w_ob, ov - c.velocity)
	return (; rowN, rowT, rowS, mN = dot(rowN, gap), mT = s + dot(rowT, gap), mS = S0 + dot(rowS, gap), length = l)
end

"Covariance of two linear functions of `y`."
function _covariance(c::Encounter, a, b)
	i, w, v = SVector(1, 2, 3, 4, 5), SVector(6, 7), SVector(8, 9)
	return dot(a[i], c.moments.cov * b[i]) + c.ww * dot(a[w], b[w]) + c.wv * (dot(a[w], b[v]) + dot(a[v], b[w])) + c.vv * dot(a[v], b[v])
end

"Flux through a tangent plane, times the probability that the heading lies in `[θa, θb]` given the contact."
function _plane_flux(rule, c::Encounter, p, θa, θb)
	cov(a, b) = _covariance(c, a, b)
	vN = cov(p.rowN, p.rowN)
	kT, kS = cov(p.rowT, p.rowN) / vN, cov(p.rowS, p.rowN) / vN
	mT, mS = p.mT - kT * p.mN, p.mS - kS * p.mN
	vT = cov(p.rowT, p.rowT) - kT^2 * vN
	cTS = cov(p.rowT, p.rowS) - kT * kS * vN
	vS = cov(p.rowS, p.rowS) - kS^2 * vN
	q = sqrt(vT)
	σ = sqrt(max(vS - cTS^2 / vT, 1e-12))
	a, b, u0, u1 = mS / σ, cTS / q / σ, -mT / q, (p.length - mT) / q
	flux = normal_pdf(p.mN / sqrt(vN)) / sqrt(vN) * σ * side_integral(rule, a, b, u0, u1)
	# heading given the contact: conditional on N = 0 and on the likely place along the side, weighted by the closing speed
	rowθ = SVector(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
	kθ = cov(rowθ, p.rowN) / vN
	cθT, cθS = cov(rowθ, p.rowT) - kθ * kT * vN, cov(rowθ, p.rowS) - kθ * kS * vN
	û = clamp(truncated_mean(u0, u1), u0, u1)
	_, slope, _ = log_positive_part(a + b * û)
	û = clamp(û + b * slope, u0, u1)
	vθ = max(cov(rowθ, rowθ) - kθ^2 * vN - cθT^2 / vT, 1e-12)
	m = c.moments.mean[3] - kθ * p.mN + cθT / q * û + (cθS - cθT * cTS / vT) * slope / σ
	return flux * normal_mass((θa - m) / sqrt(vθ), (θb - m) / sqrt(vθ))
end

"Heading errors at which an edge of the robot is parallel to an edge of the obstacle: there the touching corner changes."
function _switches(robot::ConvexPolygon{M}, shape::ConvexPolygon{N}, heading, lo, hi) where {M, N}
	cuts = [lo, hi]
	for i in 1:M, j in 1:N
		(p, q), (a, b) = edge(robot, i), edge(shape, j)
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
