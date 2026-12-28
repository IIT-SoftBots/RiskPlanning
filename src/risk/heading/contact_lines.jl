# The integrals in the other order: first the heading, for a fixed contact point, then the contact point.

"""
	ContactLines{N = 5}(side = LogQuadratic())

A robot point touches an obstacle point on a (nearly) straight line in the coordinates `(ρ, θ)`. Along it the density is
Gaussian in the heading, so that integral has the closed form that `side` evaluates. The rest is an integral over the
contact point with `N` Gauss points per side and per rounded corner. No search for the likeliest heading is needed.
"""
struct ContactLines{N, R <: AbstractSideRule} <: AbstractHeadingRule
	side::R
end
ContactLines{N}(side = LogQuadratic()) where {N} = ContactLines{N, typeof(side)}(side)
ContactLines() = ContactLines{5}()

"""
Contact points along one side or one rounded corner, in the nominal frame of the robot. At place `q` in `[0, length]`
the robot point `a` touches the obstacle point `β`. The normal of the contact turns with the robot (`turns`) or not.
`headings` are the heading errors for which this pair touches.
"""
struct ContactPoint{T}
	a::SVector{2, T}
	β::SVector{2, T}
	da::SVector{2, T} # derivatives by q
	dβ::SVector{2, T}
	normal::SVector{2, T} # outer normal of the robot
	turns::Bool
	headings::NTuple{2, T}
end

function pose_entry_rate(r::ContactLines, c::Encounter, robot::SimpleConvexSet, shape::SimpleConvexSet)
	A, B = _split_radius(robot, shape)
	return pose_entry_rate(r, c, A, B)
end
function pose_entry_rate(r::ContactLines, c::Encounter, robot::RoundedPolygon{M}, shape::ConvexPolygon{N}) where {M, N}
	m, s = _heading(c)
	range = (max(m - 7s, -3.0), min(m + 7s, 3.0))
	law = _contact_law(c)
	cones_a = ntuple(i -> corner_cone(robot.core, i), Val(M))
	cones_b = ntuple(j -> corner_cone(shape, j), Val(N))
	# A straight side has one contact direction for every opposing vertex.
	robot_sides = M > 1 ? ntuple(i -> _robot_edge(c, robot, i), Val(M)) : ()
	obstacle_sides = N > 1 ? ntuple(j -> _obstacle_edge(c, robot, shape, j), Val(N)) : ()
	vertices = map(b -> _seen(c, b), shape.vertices)
	total = 0.0
	for i in 1:M, j in 1:N
		cone_a, cone_b = cones_a[i], cones_b[j]
		M > 1 && (total += _contact_flux(r, c, law, _robot_side(robot_sides[i], vertices[j], cone_b), robot_sides[i].length, range))
		N > 1 && (total += _contact_flux(r, c, law, _obstacle_side(obstacle_sides[j], robot.core.vertices[i], cone_a), obstacle_sides[j].length, range))
		robot.radius > 0 && (total += _contact_flux(r, c, law, _corner(c, robot, shape, i, j, cone_a, cone_b), robot.radius * cone_a[2], range))
	end
	return total
end
# --- The three kinds of contact ---

"Obstacle corner in the nominal frame of the robot."
_seen(c::Encounter, b) = rotation(c.pose[3])' * (c.offset + b)
"Heading errors for which direction `angle` of the robot meets the cone of an obstacle corner, or the other way round."
_meets(cone, angle) = cone[2] >= 2π ? (-Inf, Inf) : (cone[1] - angle, cone[1] - angle + cone[2])

function _robot_edge(c, robot, i)
	p, q = edge(robot.core, i)
	len = norm(q - p)
	n = outer_normal(q - p)
	return (; a0 = p + robot.radius * n, τ = (q - p) / len, n, length = len,
		angle = atan(n[2], n[1]) + π + c.pose[3])
end
"Robot side against obstacle corner β."
function _robot_side(side, β, cone)
	(; a0, τ, n, angle) = side
	headings = _meets(cone, angle)
	return s -> ContactPoint(a0 + s * τ, β, τ, zero(τ), n, true, headings)
end
function _obstacle_edge(c, robot, shape, j)
	p, q = edge(shape, j)
	len = norm(q - p)
	ν = outer_normal(q - p)
	R = rotation(c.pose[3])'
	n = -(R * ν)
	return (; β0 = _seen(c, p + robot.radius * ν), dβ = R * ((q - p) / len), n,
		length = len, angle = atan(n[2], n[1]))
end
"Obstacle side against robot corner a."
function _obstacle_side(side, a, cone)
	(; β0, dβ, n, angle) = side
	headings = cone[2] >= 2π ? (-Inf, Inf) : (angle - cone[1] - cone[2], angle - cone[1])
	return s -> ContactPoint(a, β0 + s * dβ, zero(dβ), dβ, n, false, headings)
end
"Rounded corner `i` of the robot against corner `j` of the obstacle, by arc length."
function _corner(c, robot, shape, i, j, cone_a, cone_b)
	v, β = robot.core.vertices[i], _seen(c, shape.vertices[j])
	return function (s)
		angle = cone_a[1] + s / robot.radius
		n = SVector(cos(angle), sin(angle))
		return ContactPoint(v + robot.radius * n, β, J2 * n, zero(n), n, true, _meets(cone_b, angle + π + c.pose[3]))
	end
end

# --- Density and closing speed along a contact line ---

"The parts of the Gaussian law that do not depend on the contact."
function _contact_law(c::Encounter)
	k, C = _given_heading(c)
	i, j = SVector(1, 2), SVector(3, 4)
	μ = c.moments.mean
	return (; m = μ[3], v = c.moments.cov[3, 3], ρ = μ[i], kρ = k[i], u = μ[SVector(4, 5)], ku = k[j], Cρ = C[i, i], Cx = C[i, j], Cu = C[j, j],
		velocity = rotation(c.pose[3])' * c.velocity, rates = _turn_rates(c), ω = _spin(c), speed = c.v, ww = c.ww, wv = c.wv, vv = c.vv)
end

"`c(θ) = (θ/2) cot(θ/2)` with two derivatives: the contact line is `u(θ) = c(θ) (β - a) - (θ/2) J (β + a)`."
function _half_cotangent(θ)
	abs(θ) < 1e-2 && return 1 - θ^2 / 12, -θ / 6, -1 / 6 - θ^2 / 60
	s, k = sincos(θ / 2)
	return θ * k / 2s, (s * k - θ / 2) / (2s^2), (θ / 2 * k - s) / (2s^3)
end
"Matrix `V(θ)⁻¹`, the inverse of `twist_translation`."
_inverse_translation(θ, c) = SMatrix{2, 2, Float64, 4}(c, -θ / 2, θ / 2, c)

"Exponent `E` of the density at `θ` on a contact line, its two derivatives, and what it was made of."
@inline function _exponent(law, x::ContactPoint, θ)
	c, dc, ddc = _half_cotangent(θ)
	W = inv(law.Cρ + (c^2 + θ^2 / 4) * law.ww * _I2)
	d = c * (x.β - x.a) - θ / 2 * (J2 * (x.β + x.a)) - law.ρ - law.kρ * (θ - law.m)
	d1 = dc * (x.β - x.a) - (J2 * (x.β + x.a)) / 2 - law.kρ
	Wd = W * d
	E = (dot(d, Wd) + (θ - law.m)^2 / law.v) / 2
	return E, dot(d1, Wd) + (θ - law.m) / law.v, dot(d1, W * d1) + ddc * dot(x.β - x.a, Wd) + 1 / law.v, (; c, dc, W, Wd, d1)
end
"Likeliest heading on a contact line by Newton's method, and the width of the density around it."
@inline function _likeliest(law, x::ContactPoint, θ)
	for _ in 1:4
		E, E1, E2, parts = _exponent(law, x, θ)
		bend = max(E2, 1 / law.v)
		step = E1 / bend
		# within a hundredth of the width, the parabola gives the rest
		step^2 * bend < 1e-4 && return θ - step, 1 / sqrt(bend), E - E1 * step / 2, parts
		θ = clamp(θ - step, -3.0, 3.0)
	end
	E, _, E2, parts = _exponent(law, x, θ)
	return θ, 1 / sqrt(max(E2, 1 / law.v)), E, parts
end

"Mean and standard deviation of the closing speed at a contact with heading error `θ`."
@inline function _closing(law, x::ContactPoint, θ)
	c, _, _ = _half_cotangent(θ)
	Vi = _inverse_translation(θ, c)
	W = inv(law.Cρ + (c^2 + θ^2 / 4) * law.ww * _I2)
	d = c * (x.β - x.a) - θ / 2 * (J2 * (x.β + x.a)) - law.ρ - law.kρ * (θ - law.m)
	R = rotation(θ)
	n = x.turns ? R * x.normal : x.normal
	arm = dot(J2 * (R * x.a), n)
	g = SVector(dot(R[:, 1], n) + law.rates[1] * arm, law.rates[2] * arm)
	Wd = W * d
	mean = law.speed * dot(R[:, 1], n) + law.ω * arm - dot(law.velocity, n) +
		dot(g, law.u + law.ku * (θ - law.m) + law.Cx' * Wd) + law.wv * dot(n, Vi' * Wd)
	# the closing speed is g'(δv, δφ) - n'ẇ; `s` is its covariance with the position error in the coordinates of the line
	s = law.Cx * g + law.wv * (Vi * n)
	return mean, sqrt(max(dot(g, law.Cu * g) + law.vv - dot(s, W * s), 1e-12))
end

# --- Integrals ---

"Contacts whose density is below `exp(-_NEGLIGIBLE)` of its peak are left out."
const _NEGLIGIBLE = 35.0

"Integral over the heading for one contact point: rate per unit length of the side."
@inline function _line_flux(side, law, x::ContactPoint, headings, guess)
	θ, τ, E, parts = _likeliest(law, x, guess)
	u0, u1 = (headings[1] - θ) / τ, (headings[2] - θ) / τ
	E + max(u0, -u1, 0.0)^2 / 2 > _NEGLIGIBLE && return 0.0
	# the closing speed is linearised where the density has its mass
	center = clamp(0.0, u0, u1)
	z0, z1 = max(u0, center - 1), min(u1, center + 1)
	z1 - z0 > 1e-9 || return 0.0
	(m0, s0), (m1, s1) = _closing(law, x, θ + τ * z0), _closing(law, x, θ + τ * z1)
	y0, y1 = m0 / s0, m1 / s1
	b = (y1 - y0) / (z1 - z0)
	integral = _side_integral(side, y0 - b * z0, b, u0, u1)
	at = θ + τ * center
	density = (parts.c^2 + θ^2 / 4) * exp(-E) * sqrt(det(parts.W)) / (2π * sqrt(law.v))
	return density * τ * (s0 + s1) / 2 * integral
end

"Heading errors in both ranges. The pair may touch for angles that differ by a full turn, of which one is within reach."
@inline function _common(headings, range)
	isinf(headings[1]) && return range
	k = 2π * round(((range[1] + range[2]) - (headings[1] + headings[2])) / 4π)
	return max(headings[1] + k, range[1]), min(headings[2] + k, range[2])
end

"Integral over the contact point, on the part of the side that carries the density."
function _contact_flux(r::ContactLines{N}, c::Encounter, law, point::F, len, range) where {N, F}
	first_range, last_range = _common(point(0.0).headings, range), _common(point(len).headings, range)
	first_range[2] > first_range[1] || last_range[2] > last_range[1] || return 0.0
	# place of the likeliest contact and spread along the side, from the density alone
	q, width, θ = len / 2, len, law.m # `q` may leave the side: the density then only falls along it
	for _ in 1:2
		at = clamp(q, 0.0, len)
		x = point(at)
		headings = _common(x.headings, range)
		θ, τ, E, parts = _likeliest(law, x, θ)
		inside = clamp(θ, min(headings...), max(headings...))
		dq = parts.c * (x.dβ - x.da) - θ / 2 * (J2 * (x.dβ + x.da))
		cross = dot(dq, parts.W * parts.d1)
		slope = dot(dq, parts.Wd) + cross * (inside - θ) # E along q at the nearest allowed heading
		bend = dot(dq, parts.W * dq) - (inside == θ ? cross^2 * τ^2 : 0.0)
		bend > 0 || break
		q, width = at - slope / bend, 1 / sqrt(bend)
		nearest = E + ((inside - θ) / τ)^2 / 2 # exponent at `at`, before the step along the side
		nearest - slope^2 / 2bend > _NEGLIGIBLE + 10 && return 0.0
	end
	u0, u1 = _window(-q / width, (len - q) / width, 0.0, Val(N))
	x, w = _nodes(Val(N))
	total = 0.0
	for i in 1:N
		p = point(q + width * (u0 + (u1 - u0) * x[i]))
		headings = _common(p.headings, range)
		headings[2] > headings[1] || continue
		total += w[i] * _line_flux(r.side, law, p, headings, θ)
	end
	return total * (u1 - u0) * width
end
