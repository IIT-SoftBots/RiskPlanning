# An upper bound on the collision probability of a path, with the integral over the time included.
#
# Everywhere else the time is a quadrature, which can come out too low. Here it is not, for a robot that does not turn.
#
# 1. Take a short piece of time on which robot and obstacle have constant nominal velocities. If the covariance of position
#    and velocity error is constant too, or changes linearly, `exp(-z' S(t)⁻¹ z / 2)` is log-concave in time and error
#    together, because `z' S⁻¹ z` is jointly convex. The closing speed `x⁺` of a linear function is log-concave as well.
#    Integrals over some of the variables keep this (Prékopa), so the flux through a side is log-concave in time.
# 2. A log-concave function lies below its tangent, taken in the logarithm. The integral of that tangent is the value in the
#    middle of the piece times `sinh(x) / x`: the same rule as along a side (`OnePointTilted`).
# 3. The covariance of a pedestrian grows like t³. On a piece it is replaced by a slightly larger one that is linear: its
#    chord plus a term of second order in the length of the piece. A larger covariance makes `exp(-z' S⁻¹ z / 2)` larger.
#
# So every number of pieces gives an upper bound, and it falls to the expected entries as the pieces get shorter.
# This needs a flux with an exact formula, which holds when the covariances are isotropic or position and velocity independent
# (`b = 0` in `side_rules.jl`). A robot that turns has a frame that turns, and step 1 fails: its time stays a quadrature.

"""
	collision_bound(scene, path; step = 1 / 16) -> (; start, entries)

Two bounds whose sum is above the collision probability of a path of states `(x, y, t)`: on the probability of starting in
collision, and on the expected entries. Nothing in it is a quadrature. `step` is the longest piece of time, in seconds;
pieces on which the bound is loose are halved. Obstacles count once, whatever their severity.
"""
function collision_bound(scene::Scene, path::AbstractVector{<:SVector{3}}; step = 1 / 16)
	laws = map(o -> PieceLaw(scene.robot.error, o.error), scene.obstacles)
	sets = map(o -> minkowski_difference(scene.robot.shape, o.shape), scene.obstacles)
	entries = sum(zip(scene.obstacles, sets, laws)) do (o, set, law)
		boundary = Boundary(set)
		sum(_edge_bound(law, o.motion, boundary, path[i], path[i + 1], step) for i in 1:(length(path) - 1))
	end
	x0 = path[1]
	start = sum(zip(scene.obstacles, sets)) do (o, set)
		cov = joint_covariance(scene.robot.error, o.error, x0[3])
		sum(part -> _start_bound(cov, Boundary(part), SVector(x0[1], x0[2]) - nominal_position(o.motion, x0[3])), parts(set))
	end
	return (; start, entries)
end

"""
Bound on the probability that `-g` plus the error lies in the convex set. The set lies between each of its sides and the
parallel line through the farthest corner, and, seen along that side, between two perpendicular lines. That is a rectangle
around the set, and the mass of a Gaussian on it is a product if the errors along and across are independent. The best of the
rectangles is taken; for a rectangle it is exact.
"""
function _start_bound(cov, S::Boundary, g)
	corners = map(s -> g + s.x0, S.sides)
	mass(d) = (s = sqrt(dot(d, cov.ww * d)); q = map(x -> dot(x, d) / s, corners); normal_mass(minimum(q), maximum(q)))
	return minimum(S.sides) do s
		across, along = mass(s.n), mass(s.τ)
		abs(dot(s.n, cov.ww * s.τ)) < 1e-12 * tr(cov.ww) ? across * along : min(across, along)
	end
end

# --- The covariance on a piece of time ---

"Errors whose joint covariance is the same at every time."
struct ConstantLaw{C}
	cov::C
end
"Isotropic errors with the axis moments `(ww + b t² + q t³/3, b t + q t²/2, vv + q t)`: `b` and `q` belong to the obstacle."
struct GrowingLaw
	ww::Float64
	vv::Float64
	b::Float64
	q::Float64
end
function PieceLaw(robot::AbstractErrorModel, obstacle::AbstractErrorModel)
	has_constant_moments(robot) || throw(ArgumentError("the bound needs a robot whose error has a constant covariance"))
	m = error_moments(robot, 0.0)
	if has_constant_moments(obstacle)
		total = m + error_moments(obstacle, 0.0)
		isotropic = total.ww ≈ total.ww[1, 1] * I && total.vw ≈ total.vw[1, 1] * I
		isotropic || iszero(total.vw) || throw(ArgumentError("the bound needs isotropic errors, or positions independent of velocities"))
		return ConstantLaw(JointCovariance(total))
	end
	obstacle isa ConstantVelocity && iszero(m.vw) && m.ww ≈ m.ww[1, 1] * I && m.vv ≈ m.vv[1, 1] * I ||
		throw(ArgumentError("no bound in time for these errors"))
	return GrowingLaw(m.ww[1, 1] + obstacle.position, m.vv[1, 1], obstacle.velocity, obstacle.noise)
end
_axis(l::GrowingLaw, t) = SVector(l.ww + l.b * t^2 + l.q * t^3 / 3, l.b * t + l.q * t^2 / 2, l.vv + l.b + l.q * t)
_det(s) = s[1] * s[3] - s[2]^2

"""
Covariance on the piece `[t1, t2]` as a function of the time, and the logarithm of a factor, such that the true Gaussian
density is at most the factor times the Gaussian density with this covariance, and the product is log-concave.
"""
_majorant(l::ConstantLaw, t1, t2) = t -> (l.cov, zero(t))
function _majorant(l::GrowingLaw, t1, t2)
	h = t2 - t1
	s1, s2 = _axis(l, t1), _axis(l, t2)
	# chord - S = (t - t1)(t2 - t) S″ / 2. Only the mixed entry S″_wv = q can break the order; `c` on the diagonal repairs it
	c, η = h^2 / 8 * l.q, sqrt(s1[1] / s1[3])
	slack = SVector(c * η, 0.0, c / η)
	# -log det S(t) lies below its chord plus h²/8 max (log det S)″, and (log det S)″ <= (ww″ vv + 2 ww′ vv′) / det, which
	# grows with the time in the numerator; det S does not fall
	bend = ((2l.b + 2l.q * t2) * s2[3] + 2 * (2l.b * t2 + l.q * t2^2) * l.q) / _det(s1)
	d1, d2 = -log(_det(s1)), -log(_det(s2))
	return function (t)
		share = (t - t1) / h
		s = s1 + (s2 - s1) * share + slack
		ww, vw, vv = (x * SMatrix{2, 2}(1.0, 0.0, 0.0, 1.0) for x in s)
		return JointCovariance(ww, vw, vv), d1 + (d2 - d1) * share + h^2 / 8 * bend + log(_det(s))
	end
end

# --- The integral over the time ---

function _edge_bound(law, motion, S::Boundary, a, b, step)
	h = b[3] - a[3]
	h > 0 || return 0.0
	v = (SVector(b[1], b[2]) - SVector(a[1], a[2])) / h
	relative(t) = SVector(a[1], a[2]) + v * (t - a[3]) - nominal_position(motion, t)
	dg = v - motion.velocity
	n = ceil(Int, h / step)
	reach = maximum(s -> max(norm(s.x0), norm(s.x0 + s.l * s.τ)), S.sides)
	return sum(1:n) do i
		t1, t2 = a[3] + h * (i - 1) / n, a[3] + h * i / n
		majorant = _majorant(law, t1, t2)
		_far(majorant, relative, norm(dg), reach, t1, t2) && return FAR_RATE * (t2 - t1)
		sum(s -> _piece_bound(majorant, s, relative, dg, t1, t2, 0), S.sides)
	end
end

"""
Added per second and obstacle where the density on the collision set is below `exp(-45)` of its peak. What is left out there
is the density times the length of the boundary and the closing speed: some `1e-17` per second for bodies, errors and speeds
of everyday size.
"""
const FAR_RATE = 1e-15
"Is the collision set that far away during the whole piece?"
function _far(majorant, relative, speed, reach, t1, t2)
	middle = (t1 + t2) / 2
	gap = norm(relative(middle)) - speed * (t2 - t1) / 2 - reach
	precision = min(smallest_precision(majorant(t1)[1]), smallest_precision(majorant(t2)[1]))
	return gap > 0 && precision * gap^2 > 90
end

"Integral of the tangent of the log flux through one side on `[t1, t2]`. A loose tangent is replaced by two shorter ones."
function _piece_bound(majorant, side, relative, dg, t1, t2, depth)
	h, middle = t2 - t1, (t1 + t2) / 2
	function log_flux(t)
		cov, factor = majorant(t)
		return log(side_flux(UpperBound(), cov, side, relative(t), dg)) + factor
	end
	y = log_flux(Dual(middle, 1.0))
	value, x = ForwardDiff.value(y), ForwardDiff.partials(y, 1) * h / 2
	if !(isfinite(value) && isfinite(x)) # the flux is below what the computer can represent, and its tangent unknown
		depth >= 6 && return FAR_RATE * h
	elseif abs(x) < 0.5 || value + abs(x) + log(h) < -30 || depth >= 6
		return h * exp(value) * (abs(x) < 1e-6 ? 1.0 : (exp(x) - exp(-x)) / 2x)
	end
	return _piece_bound(majorant, side, relative, dg, t1, middle, depth + 1) + _piece_bound(majorant, side, relative, dg, middle, t2, depth + 1)
end
