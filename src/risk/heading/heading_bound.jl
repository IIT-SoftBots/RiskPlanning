# Upper bound on the collision probability over all headings, without quadrature over the heading.

"""
	HeadingBound(; Δθ = 0.05, Δs = 0.15, width = 6)

Encloses the collision set in the coordinates `(ρ, θ)` in a body with flat faces and counts the entries into that body.
A run that collides enters it, so the count, together with `start_bound`, bounds the collision probability.

Each side of the collision set is cut into cells of size `Δs` and `Δθ`. Over a cell the surface is a saddle whose four
borders are straight, up to the curvature of `c(θ)`, for which the robot is enlarged by a fraction of a millimetre. Two
flat triangles on the outer side replace it. A heading error beyond `width` standard deviations counts as a collision.

The bound holds for a pose error, relative to the obstacle, that is a Gaussian process in these coordinates: the error
of the obstacle is added to `ρ` without turning it. The cells do not move with the likeliest contact, because a body
that jumps could swallow runs that no entry counts. The integral over the time stays a quadrature.
"""
struct HeadingBound <: AbstractHeadingRule
	Δθ::Float64
	Δs::Float64
	width::Float64
end
HeadingBound(; Δθ = 0.05, Δs = 0.15, width = 6.0) = HeadingBound(Δθ, Δs, width)

# Contact lines bend by at most D Δθ² max|c″| / 8, where D = |β - a| is about the position error at the contact. Both
# limits are fixed, so that the enlargement of the robot does not change with time.
const _LARGEST_HEADING = 2.5
const _LARGEST_ERROR = 5.0
_largest_heading(r::HeadingBound, c::Encounter) = min(abs(c.moments.mean[3]) + r.width * sqrt(c.moments.cov[3, 3]), _LARGEST_HEADING)

"Law of the relative pose error `x = (ρ - w, θ)` and of its velocity given `x`."
struct RelativePose{T, C}
	mean::SVector{3, T}
	whiten::SMatrix{3, 3, T, 9}  # inverse of the Cholesky factor of the covariance of `x`
	cov::SMatrix{3, 3, T, 9}
	velocity::SVector{3, T}      # mean velocity at `mean`
	K::SMatrix{3, 3, T, 9}
	cond::SMatrix{3, 3, T, 9}
	seen::C                      # velocity of the obstacle point `β` in the nominal frame of the robot
end
function RelativePose(c::Encounter)
	i = SVector(1, 2, 3)
	P, μ, ω = c.moments.cov, c.moments.mean, _spin(c)
	A = drift_matrix(c.error, c.v, c.κ)[i, :]
	plane = SMatrix{3, 3}(Diagonal(SVector(1.0, 1.0, 0.0)))
	J = SMatrix{3, 3}(0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
	Σ = P[i, i] + c.ww * plane
	Cvx = A * P[:, i] + c.wv * plane - ω * c.ww * J # the nominal frame turns, and with it the error of the obstacle
	Cvv = A * P * A' + (c.vv + ω^2 * c.ww) * plane
	K = Cvx / Σ
	cond = Cvv - K * Cvx'
	drift = rotation(c.pose[3])' * c.velocity - SVector(c.v, 0.0)
	mean_velocity = A * μ + mean_drift(c.error, c.v, c.κ, P)[i]
	return RelativePose(μ[i], inv(SMatrix{3, 3}(cholesky(Symmetric(Σ)).L)), Σ, mean_velocity, K, (cond + cond') / 2, β -> drift - ω * (J2 * β))
end

function contact_geometry(r::HeadingBound, robot::SimpleConvexSet, shape::SimpleConvexSet)
	A, B = _split_radius(robot, shape)
	enlarged = RoundedPolygon(A.core, A.radius + _LARGEST_ERROR * r.Δθ^2 * abs(_half_cotangent(_LARGEST_HEADING)[3]) / 8)
	polygon = outer_polygon(enlarged; corner_sides = A.radius > 0 ? 3 : 0)
	return (; robot = polygon, shape = B, a = _features(polygon, 0.0), b = _features(B, 0.0))
end
"Entries into the body that encloses the collision set of two polygons."
function pose_entry_rate(r::HeadingBound, c::Encounter, g::NamedTuple)
	(; robot, shape, a, b) = g
	M, N = length(robot.vertices), length(shape.vertices)
	law = RelativePose(c)
	Θ = _largest_heading(r, c)
	total = _heading_escape(law, Θ)
	R = rotation(c.pose[3])'
	obstacle_sides = map(side -> _seen_side(R, c.offset, side), b.sides)
	vertices = map(v -> R * (c.offset + v), shape.vertices)
	for i in 1:M
		side = a.sides[i]
		for j in 1:N
			point = _robot_side(side, vertices[j], _meets(b.cones[j], side.angle + π + c.pose[3]))
			total += _face_bound(r, law, point, side.length, Θ, _spin(c))
			if N > 1
				other = _obstacle_side(obstacle_sides[j], robot.vertices[i], _against(a.cones[i], obstacle_sides[j].angle))
				total += _face_bound(r, law, other, obstacle_sides[j].length, Θ, _spin(c))
			end
		end
	end
	return total
end

"Rate at which the heading error grows past `±Θ`: Rice's formula on a line."
function _heading_escape(law::RelativePose, Θ)
	s2, m = law.cov[3, 3], law.mean[3]
	k = dot(law.velocity, SVector(0, 0, 1)), dot(law.K * law.cov[:, 3], SVector(0, 0, 1)) / s2
	full = law.cond + law.K * law.cov * law.K'
	σ = sqrt(max(full[3, 3] - k[2]^2 * s2, 1e-18))
	out(sign) = normal_pdf((sign * Θ - m) / sqrt(s2)) / sqrt(s2) * σ * mean_positive_part(sign * (k[1] + k[2] * (sign * Θ - m)) / σ)
	return out(1) + out(-1)
end

"One corner of a cell: its place `(ρ, θ)` and its velocity."
struct CellCorner
	x::SVector{3, Float64}
	v::SVector{3, Float64}
end
"Contact at heading error `θ`, a grid line, or the end of the range of the pair, which moves at the rate `slide`."
function _cell_corner(law::RelativePose, p::ContactPoint, θ, slide)
	c, dc, _ = _half_cotangent(θ)
	at(a, β) = c * (β - a) - θ / 2 * (J2 * (β + a))
	x = at(p.a, p.β)
	v = at(zero(p.a), law.seen(p.β)) + slide * (dc * (p.β - p.a) - J2 * (p.β + p.a) / 2)
	return CellCorner(vcat(x, SVector(θ)), vcat(v, SVector(slide)))
end

"Bound on the flux through the contacts of one side with one corner."
function _face_bound(r::HeadingBound, law, point::F, len, Θ, ω) where {F}
	first_point, last_point = point(0.0), point(len)
	lo, hi = _common(first_point.headings, (-Θ, Θ))
	hi > lo || return 0.0
	# the range of a pair is fixed in the world, so its ends move against the nominal turn
	slide_lo, slide_hi = lo > -Θ ? -ω : 0.0, hi < Θ ? -ω : 0.0
	cells = max(1, ceil(Int, len / r.Δs))
	total = 0.0
	θ0, slide0 = lo, slide_lo
	while θ0 < hi
		θ1 = r.Δθ * (floor(θ0 / r.Δθ + 1e-9) + 1)
		slide1 = 0.0
		θ1 >= hi && ((θ1, slide1) = (hi, slide_hi))
		if _strip_distance(law, first_point, last_point, θ0, θ1) > r.width + 3
			total += 1e-14 # far from any likely contact: more than the whole strip can carry
		else
			p = first_point
			a0, a1 = _cell_corner(law, p, θ0, slide0), _cell_corner(law, p, θ1, slide1)
			for k in 1:cells
				q = k == cells ? last_point : point(len * k / cells)
				b0, b1 = _cell_corner(law, q, θ0, slide0), _cell_corner(law, q, θ1, slide1)
				total += _cell_bound(law, p, q, a0, b0, a1, b1)
				p, a0, a1 = q, b0, b1
			end
		end
		θ0, slide0 = θ1, slide1
	end
	return total
end
"Lower bound on the distance of a strip of cells from the mean, in standard deviations."
function _strip_distance(law, p, q, θ0, θ1)
	θ = (θ0 + θ1) / 2
	a, b = _cell_corner(law, p, θ, 0.0).x, _cell_corner(law, q, θ, 0.0).x
	ya, yb = law.whiten * (a - law.mean), law.whiten * (b - law.mean)
	e = yb - ya
	y = ya + clamp(-dot(ya, e) / dot(e, e), 0.0, 1.0) * e # nearest point of the middle line
	# half the height of the strip, seen from its middle line
	side = max(norm(law.whiten * (_cell_corner(law, p, θ1, 0.0).x - a)), norm(law.whiten * (_cell_corner(law, q, θ1, 0.0).x - b)))
	return norm(y) - 1.1side
end

"Two triangles on the outer side of a cell. `a`, `b` are the ends of the side, `0`, `1` the two headings."
function _cell_bound(law, p, q, a0, b0, a1, b1)
	θ = (a0.x[3] + b1.x[3]) / 2
	# outer normal of the collision set at the middle heading, in the coordinates ρ
	c, _, _ = _half_cotangent(θ)
	n = p.turns ? rotation(θ) * p.normal : p.normal
	out = -(_inverse_translation(θ, c) * n) # moving the robot along its normal leads into the obstacle, so out is the other way
	i = SVector(1, 2)
	if dot(a0.x[i] + b1.x[i] - b0.x[i] - a1.x[i], out) > 0
		return _triangle_flux(law, b1, a0, b0, out) + _triangle_flux(law, a0, a1, b1, out)
	else
		return _triangle_flux(law, a1, a0, b0, out) + _triangle_flux(law, b0, a1, b1, out)
	end
end

"""
Bound on the inward flux through the triangle with corners `P`, `Q`, `S`, of which `Q` and `S` share a heading. The closing speed is Gaussian with a mean that is linear on the triangle, and `log ψ` lies below its tangents.
"""
function _triangle_flux(law, P, Q, S, out)
	normal = cross(Q.x - P.x, S.x - P.x)
	area2 = norm(normal)
	area2 > 1e-12 || return 0.0
	unit = normal / area2
	ν = dot(unit[SVector(1, 2)], out) < 0 ? -unit : unit
	σ = sqrt(max(dot(ν, law.cond * ν), 1e-18))
	speed(C) = dot(C.v - law.velocity - law.K * (C.x - law.mean), ν) / σ
	yP, yQ, yS = (law.whiten * (C.x - law.mean) for C in (P, Q, S))
	m = SVector(speed(P), speed(Q), speed(S))
	# tangent point: the average place of the density on the corners
	e = SVector(dot(yP, yP), dot(yQ, yQ), dot(yS, yS)) / 2
	w = exp.(minimum(e) .- e) .+ 0.05
	x̂ = w / sum(w)
	ψ, h, _ = log_positive_part(dot(x̂, m))
	# exp(h (speed - speed(x̂))) is linear in the exponent: it moves the mean of the Gaussian along `z`
	E1, E2 = yQ - yP, yS - yP
	G = SMatrix{2, 2}(dot(E1, E1), dot(E1, E2), dot(E1, E2), dot(E2, E2))
	t = G \ SVector(m[2] - m[1], m[3] - m[1])
	z = h * (t[1] * E1 + t[2] * E2)
	shift = dot(z, z) / 2 - dot(z, x̂[1] * yP + x̂[2] * yQ + x̂[3] * yS)
	usable = norm(z) < 20 # a steep tangent overflows
	flux = usable ? ψ * _triangle_mass(shift, yP - z, yQ - z, yS - z) : Inf
	# on a coarse triangle the tangent may be poor; the largest closing speed, at a corner, is a bound too
	if !usable || h * (maximum(m) - minimum(m)) > 0.5
		flux = min(flux, mean_positive_part(maximum(m)) * _triangle_mass(0.0, yP, yQ, yS))
	end
	return σ * area2 * det(law.whiten) * flux
end

"""
`exp(c)` times the average of a unit Gaussian density over a triangle, halved. Along the side `QS` it is a difference of error
functions. Across it there is no closed form, so it is computed numerically, like an error function: the number of Gauss
points grows with the size of the triangle and keeps the relative error below `1e-7` up to four standard deviations (checked
on 20 000 random triangles per size). Four points for every size, as before, were up to 2 % off at two standard deviations.
"""
function _triangle_mass(c, P, Q, S)
	size = max(norm(Q - P), norm(S - P))
	return size < 1 ? _triangle_mass(c, P, Q, S, Val(6)) : size < 2 ? _triangle_mass(c, P, Q, S, Val(8)) : _triangle_mass(c, P, Q, S, Val(12))
end
function _triangle_mass(c, P, Q, S, ::Val{N}) where {N}
	x, w = gauss_nodes(Val(N))
	e = S - Q
	l = norm(e)
	total = 0.0
	for i in 1:N
		a = P + x[i] * (Q - P)
		τ = dot(a, e) / l
		d2 = max(dot(a, a) - τ^2, 0.0)
		total += w[i] * scaled_normal_mass(c - d2 / 2, τ, τ + x[i] * l)
	end
	return total / l / (2π)
end

"Bound on the probability that the run starts in collision with an obstacle, or with a heading error beyond the range."
function start_bound(r::HeadingBound, scene::Scene, path::ArcPath, moments::PoseMoments; t0 = 0.0)
	κ = isempty(path.arcs) ? 0.0 : first(path.arcs).curvature
	return sum(scene.obstacles) do o
		c = Encounter(scene.robot.error, path.start, path.speed, κ, moments, o, t0)
		sum(((A, B),) -> _shape_start(r, c, A, B), _pairs(scene.robot.shape, o.shape))
	end
end
function _shape_start(r::HeadingBound, c::Encounter, robot, shape)
	A, B = _split_radius(robot, shape)
	polygon = outer_polygon(A; corner_sides = 3)
	m, s = _heading(c)
	k, C = _given_heading(c)
	i = SVector(1, 2)
	cells, total = 48, 2 * normal_mass(r.width, Inf)
	# in each range of headings the probability of being in contact is below that of being behind any one side
	for z in range(-r.width, r.width; length = cells + 1)[1:cells]
		θ = m + s * (z + r.width / cells)
		G, R = -rotation(c.pose[3]) * twist_translation(θ), rotation(c.pose[3] + θ)
		mz = c.offset + G * (c.moments.mean[i] + k[i] * (θ - m))
		Cz = G * C[i, i] * G' + c.ww * _I2
		behind = minimum(1:_faces(polygon, B)) do f
			x0, _, n, _, _, _ = _face(polygon, B, R, f)
			normal_mass(-Inf, dot(x0 - mz, n) / sqrt(dot(n, Cz * n)))
		end
		total += behind * normal_mass(z, z + 2r.width / cells)
	end
	return total
end
