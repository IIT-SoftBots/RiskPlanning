# The integrals in the other order: first the heading, for a fixed contact point, then the contact point.
#
# Why this is the rule of the search. In Cayley coordinates of the relative pose, the poses at which a given point of the
# robot touches a given point of the obstacle form a straight line, so the density along it is Gaussian in the heading and
# that integral has a closed form. In the exponential coordinates used here the line bends at third order only. The side is
# short and bounded, so a few points along it do. On 71 random routes it was within 2.5 % of the full integral and 20 times
# faster than `HeadingBound`, which is a bound and is kept for the path that was chosen.
#
# How many points. Five are the default and enough for the search. Where a whole side passes close to a well-known obstacle
# they can be too few: on a slalom with feedback 5 points were 11 % too high, 7 and more within 1 %. The path that was
# chosen is counted with 9.

"""
	ContactLines{N = 5}(side = LogQuadratic())

A robot point touches an obstacle point on a (nearly) straight line in the coordinates `(ρ, θ)`. Along it the density is
Gaussian in the heading, so that integral has the closed form that `side` evaluates. The rest is an integral over the
contact point with `N` Gauss points per side and per rounded corner. No search for the likeliest heading is needed.
Encounters beyond the combined bounding radii, mean position offset and twelve marginal position
standard deviations are skipped. This is a tail approximation for search.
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

function contact_geometry(::ContactLines, robot::SimpleConvexSet, shape::SimpleConvexSet)
	A, B = _split_radius(robot, shape)
	b = _features(B, A.radius)
	# Counterclockwise polygon normals give a sorted list after unwrapping.
	origin = first(b.cones)[1]
	starts = SVector(map(cone -> mod(cone[1] - origin, 2π), b.cones))
	return (; robot = A, shape = B, reach = bounding_radius(A) + bounding_radius(B),
		a = _features(A.core, A.radius), b, starts)
end

"Directions of the corners of a polygon, and its sides moved out by `radius`."
function _features(polygon::ConvexPolygon{N}, radius) where {N}
	cones = ntuple(i -> corner_cone(polygon, i), Val(N))
	sides = N == 1 ? () : ntuple(Val(N)) do i
		p, q = edge(polygon, i)
		len = norm(q - p)
		n = outer_normal(q - p)
		(; start = p + radius * n, τ = (q - p) / len, n, length = len, angle = atan(n[2], n[1]))
	end
	return (; cones, sides)
end

# The exponential-coordinate translation contracts distances. The largest absolute
# row sum bounds the position covariance eigenvalues. The L1 mean bounds its norm.
@inline function _distant(c, reach)
	P, μ = c.moments.cov, c.moments.mean
	variance = max(P[1, 1], P[2, 2]) + abs(P[1, 2]) + c.ww
	limit = reach + abs(μ[1]) + abs(μ[2]) + 12sqrt(variance)
	return dot(c.offset, c.offset) > limit^2
end

pose_entry_rate(r::ContactLines, c::Encounter, g::NamedTuple) = _distant(c, g.reach) ? 0.0 : _contact_rate(r, c, g)

# Either straight feature and every rounded contact at vertex i require overlap
# of the two normal cones. Widen the sweep slightly at ties, then clip exactly.
function _candidate_corners(starts::SVector{N}, origin, cone, heading, window) where {N}
	width = cone[2] + window[2] - window[1]
	if N < 8 || width >= 2π - 1e-10 || abs(heading) > 1e4
		return 1:N
	end
	lo = mod(cone[1] + heading + π + window[1] - origin - 1e-10, 2π)
	hi = lo + width + 2e-10
	first = searchsortedlast(starts, lo)
	last = hi >= 2π ? N + searchsortedlast(starts, hi - 2π) : searchsortedlast(starts, hi)
	return first:min(last, first + N - 1)
end

function _contact_rate(r, c, g)
	(; robot, shape, a, b) = g
	m, s = _heading(c)
	range = (max(m - 7s, -3.0), min(m + 7s, 3.0))
	law = _contact_law(c)
	R = rotation(c.pose[3])'
	vertices = map(v -> R * (c.offset + v), shape.vertices)
	obstacle_sides = map(side -> _seen_side(R, c.offset, side), b.sides)
	total = 0.0
	for i in eachindex(robot.core.vertices)
		cone_a = a.cones[i]
		corners = _candidate_corners(g.starts, b.cones[1][1], cone_a, c.pose[3], range)
		for k in corners
			j = k > length(b.cones) ? k - length(b.cones) : k
			cone_b = b.cones[j]
			if !isempty(a.sides)
				side = a.sides[i]
				interval = _common(_meets(cone_b, side.angle + π + c.pose[3]), range)
				if interval[2] > interval[1]
					point = _robot_side(side, vertices[j], interval)
					total += _contact_flux(r, law, point, side.length, range, interval)
				end
			end
			if !isempty(obstacle_sides)
				side = obstacle_sides[j]
				interval = _common(_against(cone_a, side.angle), range)
				if interval[2] > interval[1]
					point = _obstacle_side(side, robot.core.vertices[i], interval)
					total += _contact_flux(r, law, point, side.length, range, interval)
				end
			end
			if robot.radius > 0
				point = _corner(c, robot, vertices[j], i, cone_a, cone_b)
				len = robot.radius * cone_a[2]
				first_range = _common(point(0.0).headings, range)
				last_range = _common(point(len).headings, range)
				first_range[2] > first_range[1] || last_range[2] > last_range[1] || continue
				total += _contact_flux(r, law, point, len, range, nothing)
			end
		end
	end
	return total
end

# --- The three kinds of contact ---

_meets(cone, angle) = cone[2] >= 2π ? (-Inf, Inf) : (cone[1] - angle, cone[1] - angle + cone[2])
_against(cone, angle) = cone[2] >= 2π ? (-Inf, Inf) : (angle - cone[1] - cone[2], angle - cone[1])

function _seen_side(R, offset, side)
	n = -(R * side.n)
	return (; β0 = R * (offset + side.start), dβ = R * side.τ, n, length = side.length, angle = atan(n[2], n[1]))
end

"Robot side against obstacle corner β."
function _robot_side(side, β, headings)
	(; start, τ, n) = side
	return s -> ContactPoint(start + s * τ, β, τ, zero(τ), n, true, headings)
end
"Obstacle side against robot corner a."
function _obstacle_side(side, a, headings)
	(; β0, dβ, n) = side
	return s -> ContactPoint(a, β0 + s * dβ, zero(dβ), dβ, n, false, headings)
end
"Rounded corner `i` of the robot against corner `j` of the obstacle, by arc length."
function _corner(c, robot, β, i, cone_a, cone_b)
	v = robot.core.vertices[i]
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
	return (; m = μ[3], v = c.moments.cov[3, 3], precision = inv(c.moments.cov[3, 3]), ρ = μ[i], kρ = k[i], u = μ[SVector(4, 5)], ku = k[j], Cρ = C[i, i], Cx = C[i, j], Cu = C[j, j],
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

# W is a symmetric 2×2 precision. Keep its determinant for the density.
@inline function _precision(law, c, θ)
	shift = (c^2 + θ^2 / 4) * law.ww
	a, b, d = law.Cρ[1, 1] + shift, law.Cρ[1, 2], law.Cρ[2, 2] + shift
	scale = inv(a * d - b^2)
	return SMatrix{2, 2}(d, -b, -b, a) * scale, scale
end

"Exponent `E` of the density at `θ` on a contact line, its two derivatives, and what it was made of."
@inline function _exponent(law, delta, tangent, θ)
	c, dc, ddc = _half_cotangent(θ)
	W, determinant = _precision(law, c, θ)
	d = c * delta - θ * tangent - law.ρ - law.kρ * (θ - law.m)
	d1 = dc * delta - tangent - law.kρ
	Wd = W * d
	E = (dot(d, Wd) + (θ - law.m)^2 * law.precision) / 2
	return E, dot(d1, Wd) + (θ - law.m) * law.precision, dot(d1, W * d1) + ddc * dot(delta, Wd) + law.precision, (; c, dc, W, Wd, d1, determinant)
end
"Likeliest heading on a contact line by Newton's method, and the width of the density around it."
@inline function _likeliest(law, delta, tangent, θ)
	for _ in 1:4
		E, E1, E2, parts = _exponent(law, delta, tangent, θ)
		bend = max(E2, law.precision)
		step = E1 / bend
		# within a hundredth of the width, the parabola gives the rest
		step^2 * bend < 1e-4 && return θ - step, 1 / sqrt(bend), E - E1 * step / 2, parts
		θ = clamp(θ - step, -3.0, 3.0)
	end
	E, _, E2, parts = _exponent(law, delta, tangent, θ)
	return θ, 1 / sqrt(max(E2, law.precision)), E, parts
end
"""
One Newton step from a guess of the likeliest heading: the parabola through the guess gives mode, width and peak. The
other parts are those at the guess. Good enough where the guess is predicted from a nearby mode (see `_contact_flux`).

Far from the obstacle the exponent is no bowl: with an uncertain heading it has a hill at the planned heading and two valleys,
where the robot would have turned around. There, or if the step is longer than the width of the density, the parabola means
nothing (its bottom was once at -60, for a rate of `1e27` in place of `1e-60`), and the full search is used.
"""
@inline function _one_step(law, delta, tangent, θ)
	E, E1, E2, parts = _exponent(law, delta, tangent, θ)
	bend = max(E2, law.precision)
	step = E1 / bend
	return E2 <= 0 || step^2 * bend > 1 ? _likeliest(law, delta, tangent, θ) : (clamp(θ - step, -3.0, 3.0), 1 / sqrt(bend), E - E1 * step / 2, parts)
end

"Mean and standard deviation of the closing speed at a contact with heading error `θ`."
@inline function _closing(law, x::ContactPoint, delta, tangent, θ)
	sine, cosine = sincos(θ / 2)
	c = abs(θ) < 1e-2 ? 1 - θ^2 / 12 : θ * cosine / (2sine)
	Vi = _inverse_translation(θ, c)
	W, _ = _precision(law, c, θ)
	d = c * delta - θ * tangent - law.ρ - law.kρ * (θ - law.m)
	sinθ, cosθ = 2sine * cosine, cosine^2 - sine^2
	R = SMatrix{2, 2}(cosθ, sinθ, -sinθ, cosθ)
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

"Integral over the heading for one contact point, from a predicted likeliest heading `guess`: rate per unit length of the side."
@inline function _line_flux(side, law, x::ContactPoint, headings, guess)
	delta, tangent = x.β - x.a, J2 * (x.β + x.a) / 2
	θ, τ, E, parts = _one_step(law, delta, tangent, guess)
	u0, u1 = (headings[1] - θ) / τ, (headings[2] - θ) / τ
	E + max(u0, -u1, 0.0)^2 / 2 > _NEGLIGIBLE && return 0.0
	# the closing speed is linearised where the density has its mass
	center = clamp(0.0, u0, u1)
	z0, z1 = max(u0, center - 1), min(u1, center + 1)
	z1 - z0 > 1e-9 || return 0.0
	(m0, s0), (m1, s1) = _closing(law, x, delta, tangent, θ + τ * z0), _closing(law, x, delta, tangent, θ + τ * z1)
	y0, y1 = m0 / s0, m1 / s1
	b = (y1 - y0) / (z1 - z0)
	integral = side_integral(side, y0 - b * z0, b, u0, u1)
	density = (parts.c^2 + θ^2 / 4) * exp(-E) * sqrt(parts.determinant) / (2π * sqrt(law.v))
	return density * τ * (s0 + s1) / 2 * integral
end

"Heading errors in both ranges. The pair may touch for angles that differ by a full turn, of which one is within reach."
@inline function _common(headings, range)
	isinf(headings[1]) && return range
	k = 2π * round(((range[1] + range[2]) - (headings[1] + headings[2])) / 4π)
	return max(headings[1] + k, range[1]), min(headings[2] + k, range[2])
end

"Integral over the contact point, on the part of the side that carries the density."
function _contact_flux(r::ContactLines{N}, law, point::F, len, range, interval) where {N, F}
	# place of the likeliest contact and spread along the side, from the density alone
	q, width, θ = len / 2, len, law.m # `q` may leave the side: the density then only falls along it
	at, turn = q, 0.0
	for _ in 1:2
		at = clamp(q, 0.0, len)
		x = point(at)
		headings = isnothing(interval) ? _common(x.headings, range) : interval
		θ, τ, E, parts = _likeliest(law, x.β - x.a, J2 * (x.β + x.a) / 2, θ)
		inside = clamp(θ, min(headings...), max(headings...))
		dq = parts.c * (x.dβ - x.da) - θ / 2 * (J2 * (x.dβ + x.da))
		cross = dot(dq, parts.W * parts.d1)
		slope = dot(dq, parts.Wd) + cross * (inside - θ) # E along q at the nearest allowed heading
		bend = dot(dq, parts.W * dq) - (inside == θ ? cross^2 * τ^2 : 0.0)
		# how the likeliest heading turns along the side, by implicit differentiation of E_θ = 0: -E_θq / E_θθ
		dd1 = parts.dc * (x.dβ - x.da) - J2 * (x.dβ + x.da) / 2
		turn = -(dot(dd1, parts.Wd) + cross) * τ^2
		bend > 0 || break
		q, width = at - slope / bend, 1 / sqrt(bend)
		nearest = E + ((inside - θ) / τ)^2 / 2 # exponent at `at`, before the step along the side
		nearest - slope^2 / 2bend > _NEGLIGIBLE + 10 && return 0.0
	end
	u0, u1 = mass_window(-q / width, (len - q) / width, 0.0, Val(N))
	x, w = gauss_nodes(Val(N))
	total = 0.0
	for i in 1:N
		s = q + width * (u0 + (u1 - u0) * x[i])
		p = point(s)
		headings = isnothing(interval) ? _common(p.headings, range) : interval
		headings[2] > headings[1] || continue
		# the mode predicted from the last search is refined by one Newton step instead of a full search
		guess = clamp(θ + turn * (s - at), -3.0, 3.0)
		total += w[i] * _line_flux(r.side, law, p, headings, guess)
	end
	return total * (u1 - u0) * width
end
