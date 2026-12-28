# Quadrature over the heading: a fixed grid, or a few nodes around the most likely heading.

"`N` equally spaced headings within `width` standard deviations. Converges fast; the reference."
struct HeadingGrid{R} <: AbstractHeadingRule
	n::Int
	width::Float64
	side::R
end
HeadingGrid(n = 81; width = 7.0, side = GaussPoints{6}()) = HeadingGrid(n, width, side)
function pose_entry_rate(r::HeadingGrid, c::Encounter, robot::ConvexPolygon, shape::ConvexPolygon; kw...)
	m, s = _heading(c)
	h = 2r.width / (r.n - 1)
	return h * s * sum(heading_flux(c, robot, shape, m + s * (-r.width + h * (i - 1)); rule = r.side, kw...) for i in 1:(r.n))
end

"`N` Gauss-Hermite nodes around the heading at which entries are most likely, scaled by the curvature there."
struct PeakHeading{N, R} <: AbstractHeadingRule
	side::R
end
PeakHeading{N}(side = GaussPoints{3}()) where {N} = PeakHeading{N, typeof(side)}(side)

const _HERMITE = (
	(SVector(0.0), SVector(1.0)), nothing,
	(SVector(-sqrt(3), 0.0, sqrt(3)), SVector(1 / 6, 2 / 3, 1 / 6)), nothing,
	(SVector(-2.8569700138728056, -1.3556261799742659, 0.0, 1.3556261799742659, 2.8569700138728056), SVector(0.011257411327720693, 0.22207592200561266, 0.5333333333333333, 0.22207592200561266, 0.011257411327720693)),
)

function pose_entry_rate(r::PeakHeading{N}, c::Encounter, robot::ConvexPolygon, shape::ConvexPolygon) where {N}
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
