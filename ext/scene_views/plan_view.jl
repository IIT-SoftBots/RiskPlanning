# A plan among moving obstacles in one picture, on the plane or in space and time.

plot_plan(scene::Scenes.Scene, solution::PlannerSolution; kw...) = plot_plan(scene, space_time_path(solution.path); graph = solution, kw...)
function plot_plan(scene::Scenes.Scene, path, start...; graph = nothing, others = (), walls = (), room = nothing, view = :plane, snapshots = 5, runs = 10_000, fontsize = 15)
	views = (plane = _plane_view, spacetime = _space_time_view, uncertainty = _uncertainty_view)
	haskey(views, view) || throw(ArgumentError("view is one of $(keys(views)), not :$view"))
	line = scene_timeline(scene, path, start...)
	title = "$(round(line.times[end] - line.times[1]; digits = 1)) s   |   expected entries $(_entries(line))   |   $(collisions_text(scene, path, start...; runs))"
	return with_theme(theme_latexfonts(); fontsize) do
		views[view](scene, line, graph, others, _walls(walls), room, snapshots, title)
	end
end

_entries(line) = percent(sum(expected_entries(line)[end, :]))
function _colorbars!(fig, line, edges)
	bars = fig[1, 2] = GridLayout()
	Colorbar(bars[1, 1]; colormap = TIME_COLORS, limits = extrema(line.times), label = "time [s]", width = 14)
	edges === nothing || Colorbar(bars[2, 1], edges; label = "cost", width = 14)
	return nothing
end

function _plane_view(scene, line, graph, others, walls, room, snapshots, title)
	limits = _limits(scene, line, room)
	width = 950
	fig = Figure(size = (width + 130, round(Int, width * (limits[4] - limits[3]) / (limits[2] - limits[1])) + 110))
	ax = _plane_axis(fig[1, 1], scene, line, room; title, subtitle = "same colour, same time; bands and halos: body grown by 2 standard deviations")
	edges = graph === nothing ? nothing : draw_graph!(ax, graph)
	draw_walls!(ax, walls)
	draw_furniture!(ax, scene)
	color = (colormap = TIME_COLORS, colorrange = extrema(line.times))
	at(t) = get(TIME_COLORS, (t - line.times[1]) / (line.times[end] - line.times[1]))
	moments = range(line.times[1], line.times[end]; length = snapshots + 2)[2:(end - 1)]
	for o in filter(_moves, collect(scene.obstacles))
		_band!(ax, o, line.times; color...)
		for t in moments
			x = at_rest(nominal_position(o.motion, t))
			_is_uncertain(o, t) && lines!(ax, _closed(halos(o.shape, x, error_moments(o.error, t).ww)); color = at(t), linewidth = 1)
			poly!(ax, outlines(o.shape, x); color = at(t), strokecolor = :white, strokewidth = 1)
		end
	end
	foreach(path -> lines!(ax, curve(path); color = (INK, 0.55), linewidth = 1.5, linestyle = :dash), others)
	points = [Point2f(x[1], x[2]) for x in line.nominal]
	lines!(ax, points; color = :white, linewidth = 7)
	lines!(ax, points; color = line.times, color..., linewidth = 4)
	for t in moments
		i = argmin(abs.(line.times .- t))
		poly!(ax, outlines(scene.robot.shape, line.nominal[i]); color = (at(t), 0.25), strokecolor = at(t), strokewidth = 2)
	end
	for t in moments # above everything else
		p = points[argmin(abs.(line.times .- t))]
		textlabel!(ax, p; text = "$(round(t; digits = 1)) s", background_color = (:white, 0.85), strokewidth = 0, padding = 2, text_color = INK, fontsize = 12, font = :bold)
	end
	scatter!(ax, points[[1, end]]; color = INK, marker = [:circle, :star5], markersize = [10, 18], strokecolor = :white, strokewidth = 1.5)
	_colorbars!(fig, line, edges)
	return fig
end
"Closed curves, one after the other in one line."
_closed(curves) = reduce(vcat, [[c; c[1:1]; [Point2f(NaN)]] for c in curves])

"Ground that a moving body may cover, grown by two standard deviations, with the time as colour."
function _band!(ax, o::Obstacle, times; colormap, colorrange)
	side = normalize(SVector(-o.motion.velocity[2], o.motion.velocity[1]))
	for part in parts(o.shape)
		S, vertices, colors = rounded(part), Point2f[], Float64[]
		for t in times
			x, Σ = nominal_position(o.motion, t), error_moments(o.error, t).ww
			push!(vertices, x + side * _grown_reach(S, Σ, side), x - side * _grown_reach(S, Σ, -side))
			push!(colors, t, t)
		end
		faces = [f for k in 1:2:(length(vertices) - 3) for f in (GLTriangleFace(k, k + 1, k + 2), GLTriangleFace(k + 1, k + 3, k + 2))]
		mesh!(ax, vertices, faces; color = colors, colormap, alpha = 0.35, colorrange, shading = NoShading)
	end
end

# --- Uncertainty over the time ---

function _uncertainty_view(scene, line, graph, others, walls, room, snapshots, title)
	largest(Σ) = 100sqrt(max(eigmax(Symmetric(Matrix(Σ))), 0.0))
	fig = Figure(size = (900, 420))
	ax = Axis(fig[1, 1]; xlabel = "time [s]", ylabel = "largest std. dev.\nof the position [cm]", title, limits = (extrema(line.times), (0, nothing)),
		rightspinevisible = false, topspinevisible = false, xgridvisible = false)
	for (j, (o, color)) in enumerate(zip(scene.obstacles, obstacle_colors(line)))
		lines!(ax, line.times, [largest(error_moments(o.error, t).ww) for t in line.times]; color, linewidth = 2, label = "obstacle $j", linestyle = color == FURNITURE ? :dot : :solid)
	end
	lines!(ax, line.times, [largest(last(position_law(line, i))) for i in eachindex(line.times)]; color = PATH_COLOR, linewidth = 3, label = "robot")
	Legend(fig[1, 2], ax; framevisible = false)
	return fig
end

# --- Space and time ---

function _space_time_view(scene, line, graph, others, walls, room, snapshots, title)
	fig = Figure(size = (1080, 820))
	l = _limits(scene, line, room)
	top = line.times[end]
	ax = Axis3(fig[1, 1]; xlabel = "x [m]", ylabel = "y [m]", zlabel = "time [s]", title, limits = (l..., line.times[1], top),
		aspect = (l[2] - l[1], l[4] - l[3], 0.8top), azimuth = -0.35π, elevation = 0.14π, protrusions = 60)
	edges = graph === nothing ? nothing : draw_graph!(ax, graph; alpha = 0.35)
	inside(p) = l[1] < p[1] < l[2] && l[3] < p[2] < l[4]
	foreach(w -> _tube!(ax, _ -> outlines(w, SVector(0.0, 0.0, 0.0)), (0.0, top); color = INK), walls)
	for o in scene.obstacles
		if _moves(o)
			times = filter(t -> inside(nominal_position(o.motion, t)), line.times)
			length(times) > 1 || continue
			times = times[round.(Int, range(1, length(times); length = 40))]
			pose(t) = at_rest(nominal_position(o.motion, t))
			_tube!(ax, t -> outlines(o.shape, pose(t)), times; colormap = TIME_COLORS, colorrange = extrema(line.times))
			_tube!(ax, t -> halos(o.shape, pose(t), error_moments(o.error, t).ww), times; color = (OBSTACLE_COLORS[1], 0.18), transparency = true)
		else
			x = at_rest(nominal_position(o.motion, 0.0))
			sure = !_is_uncertain(o, 0.0)
			_tube!(ax, _ -> outlines(o.shape, x), (0.0, top); color = sure ? INK : FURNITURE)
			sure || _tube!(ax, _ -> halos(o.shape, x, error_moments(o.error, 0.0).ww), (0.0, top); color = (FURNITURE, 0.2), transparency = true)
		end
	end
	points = [Point3f(x[1], x[2], t) for (x, t) in zip(line.nominal, line.times)]
	lines!(ax, points; color = PATH_COLOR, linewidth = 6, overdraw = true) # seen through the obstacles
	scatter!(ax, points[[1, end]]; color = INK, markersize = 14, overdraw = true)
	_colorbars!(fig, line, edges)
	return fig
end

"Surface that the outlines `shape(t)` sweep over the `times`, coloured by the time unless `color` is given."
function _tube!(ax, shape, times; kw...)
	sections = [shape(t) for t in times]
	for part in eachindex(sections[1])
		curves = [_closed(s[part:part])[1:(end - 1)] for s in sections]
		grid(f) = [f(curves[k][i], t) for i in eachindex(curves[1]), (k, t) in enumerate(times)]
		coloured = haskey(kw, :color) ? (;) : (; color = grid((p, t) -> Float64(t)))
		surface!(ax, grid((p, t) -> Float64(p[1])), grid((p, t) -> Float64(p[2])), grid((p, t) -> Float64(t)); coloured..., _surface_colors(; kw...)...)
	end
end
_surface_colors(; color = nothing, kw...) = color === nothing ? kw : (; colormap = [Makie.to_color(color), Makie.to_color(color)], colorrange = (0, 1), kw...)
