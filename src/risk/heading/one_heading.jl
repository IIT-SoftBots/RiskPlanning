# Flux for one given heading error: the collision set is a polygon.

"""
Side `k` of the collision set `R(α) robot - obstacle`. Returns its start, tangent, normal, length, the arm on the robot
at the start, and `1` if the arm moves along the side (side of the robot) or `0` (side of the obstacle).
"""
@inline function _face(robot::ConvexPolygon{M}, shape, α, k) where {M}
	R = rotation(α)
	if k <= M
		p, q = edge(robot, k)
		a, e = R * p, R * (q - p)
		l = norm(e)
		τ = e / l
		n = SVector(τ[2], -τ[1])
		b = -support(shape, -n)
		return a + b, τ, n, l, a, 1.0
	end
	p, q = edge(shape, k - M)
	e = p - q
	l = norm(e)
	τ = e / l
	n = SVector(τ[2], -τ[1])
	a = R * support(robot, R' * n)
	return a - p, τ, n, l, a, 0.0
end
_faces(::ConvexPolygon{M}, ::ConvexPolygon{N}) where {M, N} = N == 1 ? M : M + N # a point has no sides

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
	k, C = _given_heading(c)
	dθ = θ - μ[3]
	m = μ[keep] + k * dθ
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
	rates = _turn_rates(c)
	ω = _spin(c)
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


"One Gaussian for the position, and the robot at its nominal heading."
struct FixedHeading <: AbstractHeadingRule end
function pose_entry_rate(::FixedHeading, c::Encounter, robot::ConvexPolygon, shape::ConvexPolygon)
	P, R̄ = c.moments.cov, rotation(c.pose[3])
	pos = R̄ * SMatrix{2, 5, Float64, 10}(1, 0, 0, 1, 0, 0, 0, 0, 0, 0)
	vel = R̄ * SMatrix{2, 5, Float64, 10}(0, 0, 0, 0, 0, c.v, 1, 0, 0, 0)
	J = JointCovariance(pos * P * pos' + c.ww * _I2, vel * P * pos' + c.wv * _I2, vel * P * vel' + c.vv * _I2)
	S = minkowski_difference(ConvexPolygon([R̄ * v for v in robot.vertices]), shape)
	return entry_rate(GaussPoints{12}(), J, Boundary(S), -c.offset, c.v * SVector(cos(c.pose[3]), sin(c.pose[3])) - c.velocity)
end
