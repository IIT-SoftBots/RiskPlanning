# Shapes, halos and colours shared by the views of a scene.

const INK = colorant"#1C2B33"
const PATH_COLOR = colorant"#2B55A2"
const CONTACT_COLOR = colorant"#B23A3A"
const FURNITURE = colorant"#8A949C"
"For the obstacles that matter most, in fixed order; the others are grey."
const OBSTACLE_COLORS = (colorant"#D9653B", colorant"#2E9E78", colorant"#8E4E9E")
const TIME_COLORS = cgrad([colorant"#F6C9A8", colorant"#D9653B", colorant"#5E2412"])
const COST_COLORS = cgrad([colorant"#C3D8F2", colorant"#5B86C4", colorant"#24406E"])

_directions(n = 72) = [SVector(cospi(2k / n), sinpi(2k / n)) for k in 0:(n - 1)]
_moves(o::Obstacle) = !iszero(o.motion.velocity)
_is_uncertain(o::Obstacle, t) = tr(error_moments(o.error, t).ww) > 0

"Outlines of a shape at a pose `(x, y, θ)`, one per convex part."
function outlines(shape, pose)
	R, p = rotation(Float64(pose[3])), SVector(pose[1], pose[2])
	return [[Point2f(p + R * v) for v in Tuple(outer_polygon(rounded(S); corner_sides = 12).vertices)] for S in parts(shape)]
end
"A share in per cent, with two digits."
percent(x) = (y = 100x; y >= 10 ? string(round(Int, y)) : string(round(y; sigdigits = 2))) * " %"
"What a simulation of the whole plan gives: how many runs collide, and their share with its standard error."
function collisions_text(scene, path, start...; runs)
	runs > 0 || return "not simulated"
	sim = simulate(scene, path, start...; runs)
	p, n = sim.collision, sim.runs
	return "simulated: $(round(Int, p * n)) of $n runs collide, $(percent(p)) ± $(percent(sqrt(p * (1 - p) / n)))"
end
at_rest(p) = SVector(p[1], p[2], 0.0)

"How far the body reaches along the unit vector `n`, plus two standard deviations of its position."
_grown_reach(S::RoundedPolygon, Σ, n) = reach(S.core, n) + S.radius + 2sqrt(max(dot(n, Σ * n), 0.0))
"Outline of a body grown by two standard deviations of its position, one per convex part."
function halos(shape, pose, Σ)
	R, p = rotation(Float64(pose[3])), SVector(pose[1], pose[2])
	return map(collect(parts(shape))) do part
		S = rounded(part)
		map(_directions()) do n
			spread = sqrt(max(dot(n, Σ * n), 1e-12))
			Point2f(p + R * support(S.core, R' * n) + S.radius * n + 2Σ * n / spread)
		end
	end
end

"Covariance of the position in the world, to first order."
function position_law(line::SceneTimeline, i)
	x, xy = line.nominal[i], SVector(1, 2)
	R = rotation(x[3])
	return pose_compose(x, line.mean[i]), SMatrix{2, 2}(R * line.cov[i][xy, xy] * R')
end

"Colour of each obstacle: the ones with most expected entries stand out."
function obstacle_colors(line::SceneTimeline)
	total = expected_entries(line)[end, :]
	colors = fill(FURNITURE, length(total))
	for (k, j) in zip(eachindex(OBSTACLE_COLORS), sortperm(total; rev = true))
		total[j] > 0 && (colors[j] = OBSTACLE_COLORS[k])
	end
	return colors
end

"""
Edges of a graph as pairs of points `(x, y, t)`, with the cost to colour each. A tree has its cost to come, a candidate
path its whole cost.
"""
function graph_edges(solution::PlannerSolution)
	points, costs = Point3f[], Float64[]
	for (u, v) in tree_edges(solution.tree)
		for (a, b) in _pieces(solution.states[u], solution.states[v])
			push!(points, a, b)
			push!(costs, solution.costs_to_come[v])
		end
	end
	return points, costs
end
_pieces(a::SVector{3}, b::SVector{3}) = ((Point3f(a), Point3f(b)),)
"An edge of a bicycle is bent: a curve with the headings of its two ends (a cubic, close enough to the biarc for a picture)."
function _pieces(a::SVector{4}, b::SVector{4})
	p, q, reach = SVector(a[1], a[2]), SVector(b[1], b[2]), hypot(b[1] - a[1], b[2] - a[2]) / 3
	c, d = p + reach * SVector(cos(a[3]), sin(a[3])), q - reach * SVector(cos(b[3]), sin(b[3]))
	at(s) = (x = (1 - s)^3 * p + 3s * (1 - s)^2 * c + 3s^2 * (1 - s) * d + s^3 * q; Point3f(x[1], x[2], a[4] + s * (b[4] - a[4])))
	return (((at((k - 1) / 6), at(k / 6)) for k in 1:6)...,)
end
function graph_edges(candidates::AbstractVector{<:Tuple{ArcPath, Real}})
	points, costs = Point3f[], Float64[]
	for (path, cost) in candidates
		at(t) = (x = state_at(path, t)[1]; Point3f(x[1], x[2], t))
		line = at.(range(0, duration(path); length = 40))
		for k in 2:length(line)
			push!(points, line[k - 1], line[k])
			push!(costs, cost)
		end
	end
	return points, costs
end
"A path as a curve in the plane, for the ways around the obstacles that were not chosen."
curve(path::TimedPath) = Point2f.(path.points)
curve(path::ArcPath) = [Point2f(state_at(path, t)[1][1:2]...) for t in range(0, duration(path); length = 80)]
function draw_graph!(ax, graph; alpha = 0.7)
	points, costs = graph_edges(graph)
	order = sortperm(costs; rev = true) # cheap edges on top
	# most edges run into something; the colours are for those that a plan would use
	top = max(quantile(costs, 0.6), 1.05minimum(costs), 1e-9)
	flat(p) = ax isa Axis3 ? p : Point2f(p[1], p[2])
	pairs = [flat(points[2k - i]) for k in order for i in (1, 0)]
	return linesegments!(ax, pairs; color = costs[order], colormap = COST_COLORS, alpha, colorrange = (minimum(costs), top), highclip = (colorant"#D5DBE0", alpha), linewidth = 0.8, transparency = ax isa Axis3)
end

"Limits of a picture that holds the room, or the plan and the obstacles near it."
function _limits(scene, line, room; margin = 1.2)
	room === nothing || return (room.lo[1] - 0.2, room.hi[1] + 0.2, room.lo[2] - 0.2, room.hi[2] + 0.2)
	points = [SVector(x[1], x[2]) for x in line.nominal]
	for o in scene.obstacles
		_moves(o) || push!(points, nominal_position(o.motion, 0.0))
	end
	lo, hi = reduce((a, b) -> min.(a, b), points) .- margin, reduce((a, b) -> max.(a, b), points) .+ margin
	middle, half = (lo + hi) / 2, max.((hi - lo) / 2, SVector(0.0, 2.8))
	return (middle[1] - half[1], middle[1] + half[1], middle[2] - half[2], middle[2] + half[2])
end
function _plane_axis(position, scene, line, room; kw...)
	ax = Axis(position; xlabel = "x [m]", ylabel = "y [m]", aspect = DataAspect(), limits = _limits(scene, line, room),
		xgridvisible = false, ygridvisible = false, rightspinevisible = false, topspinevisible = false, kw...)
	room === nothing || lines!(ax, room; color = INK, linewidth = 2.5)
	return ax
end

draw_walls!(ax::Axis, walls) = foreach(w -> poly!(ax, outlines(w, SVector(0.0, 0.0, 0.0)); color = INK), walls)
"Obstacles that stand still: black if their place is certain, else grey with a halo."
function draw_furniture!(ax::Axis, scene; colors = fill(FURNITURE, length(scene.obstacles)))
	for (o, color) in zip(scene.obstacles, colors)
		_moves(o) && continue
		x, Σ = at_rest(nominal_position(o.motion, 0.0)), error_moments(o.error, 0.0).ww
		_is_uncertain(o, 0.0) && poly!(ax, halos(o.shape, x, Σ); color = (color, 0.2), strokecolor = (color, 0.7), strokewidth = 0.8)
		poly!(ax, outlines(o.shape, x); color = _is_uncertain(o, 0.0) ? (color, 0.75) : INK)
	end
end
_walls(walls) = walls
_walls(checker::CollisionChecker) = (checker.boxes..., checker.balls...)
