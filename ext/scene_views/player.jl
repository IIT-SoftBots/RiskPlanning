# One simulated run on top of the predictions, as a player or as a video.

"What the player shows. `time` moves everything; `run` can be replaced by another run."
struct Player{L, S}
	figure::Figure
	time::Observable{Float64}
	run::Observable{S}
	seed::Base.RefValue{Int}
	line::L
end

"Picture at `time`. The layout below row 3 is free for buttons."
function _player(scene, path, start...; graph = nothing, walls = (), room = nothing, seed = 1, dt = 0.02, ghosts = 40, runs = 10_000)
	line = scene_timeline(scene, path, start...; dt)
	run = Observable(simulate_run(scene, path, start...; dt, seed))
	time, seed = Observable(line.times[1]), Ref(seed)
	step = @lift clamp(searchsortedlast(line.times, $time + 1e-9), 1, length(line.times))
	colors = obstacle_colors(line)
	limits = _limits(scene, line, room)
	fig = Figure(size = (1000, round(Int, 900 * (limits[4] - limits[3]) / (limits[2] - limits[1])) + 450), figure_padding = (15, 30, 15, 15))
	ax = _plane_axis(fig[1, 1], scene, line, room; title = _status(line, run, step, seed),
		subtitle = "solid: this run.  dashed: the plan.  halo: body grown by 2 standard deviations")
	graph === nothing || draw_graph!(ax, graph; alpha = 0.25)
	draw_walls!(ax, _walls(walls))
	lines!(ax, [Point2f(x[1], x[2]) for x in line.nominal]; color = (PATH_COLOR, 0.6), linestyle = :dash, linewidth = 1.5)
	for (j, o) in enumerate(scene.obstacles)
		_play_obstacle!(ax, o, j, line, run, step, colors[j])
	end
	_play_robot!(ax, scene.robot, line, run, step, ghosts)
	risk = _risk_axis!(fig[3, 1], line, colors, time)
	risk.title = "whole plan: expected entries $(_entries(line))   |   $(collisions_text(scene, path, start...; runs))"
	risk.titlefont = :regular
	Legend(fig[2, 1], risk; orientation = :horizontal, framevisible = false, padding = (0, 0, 0, 0))
	rowsize!(fig.layout, 3, Fixed(160))
	rowgap!(fig.layout, 2, 0)
	return Player(fig, time, run, seed, line)
end

function _status(line, run, step, seed)
	total = vec(sum(expected_entries(line); dims = 2))
	return lift(run, step) do r, i
		first_contact = findfirst(any, r.touching)
		contact = first_contact === nothing ? "no collision in this run" : i < first_contact ? "a collision comes in this run" : "collision at $(round(r.times[first_contact]; digits = 1)) s"
		"t = $(rpad(round(r.times[i]; digits = 1), 3, '0')) s   |   expected entries so far $(percent(total[i]))   |   run $(seed[]): $contact"
	end
end

function _play_obstacle!(ax, o::Obstacle, j, line, run, step, color)
	plan = lift(i -> at_rest(nominal_position(o.motion, line.times[i])), step)
	if _is_uncertain(o, line.times[end])
		poly!(ax, lift((i, x) -> halos(o.shape, x, error_moments(o.error, line.times[i]).ww), step, plan); color = (color, 0.18), strokecolor = (color, 0.6), strokewidth = 0.8)
	end
	truth = lift((r, i) -> outlines(o.shape, at_rest(r.obstacles[i][j])), run, step)
	hit = lift((r, i) -> r.touching[i][j] ? CONTACT_COLOR : _is_uncertain(o, line.times[end]) ? color : INK, run, step)
	poly!(ax, truth; color = hit, alpha = 0.85)
	lines!(ax, lift(x -> _closed(outlines(o.shape, x)), plan); color = INK, linestyle = :dash, linewidth = 1)
	text!(ax, lift((r, i) -> Point2f(r.obstacles[i][j]), run, step); text = string(j), align = (:center, :center), color = :white, font = :bold, fontsize = 13)
	return nothing
end

function _play_robot!(ax, robot, line, run, step, ghosts)
	law = lift(i -> position_law(line, i), step)
	poly!(ax, lift(l -> halos(robot.shape, l[1], l[2]), law); color = (PATH_COLOR, 0.15), strokecolor = (PATH_COLOR, 0.6), strokewidth = 0.8)
	if any(P -> P[3, 3] > 0, line.cov)
		normals = [randn(Xoshiro(k), SVector{3, Float64}) for k in 1:ghosts] # the same numbers at all times, so that they move smoothly
		bodies = lift(step) do i
			L = cholesky(Symmetric(line.cov[i] + 1e-12I)).L
			reduce(vcat, [_closed(outlines(robot.shape, pose_compose(line.nominal[i], line.mean[i] + SVector{3}(L * z)))) for z in normals])
		end
		lines!(ax, bodies; color = (PATH_COLOR, 0.25), linewidth = 0.7)
	end
	lines!(ax, lift((r, i) -> [Point2f(x[1], x[2]) for x in r.robot[1:i]], run, step); color = PATH_COLOR, linewidth = 2.5)
	hit = lift((r, i) -> any(r.touching[i]) ? CONTACT_COLOR : PATH_COLOR, run, step)
	poly!(ax, lift((r, i) -> outlines(robot.shape, r.robot[i]), run, step); color = hit, alpha = 0.85)
	lines!(ax, lift(i -> _closed(outlines(robot.shape, line.nominal[i])), step); color = INK, linestyle = :dash, linewidth = 1)
	return nothing
end

"Expected entries per second over the time, for the obstacles that matter, with the current time."
function _risk_axis!(position, line, colors, time)
	ax = Axis(position; xlabel = "time [s]", ylabel = "expected entries\nper second [%]", limits = (extrema(line.times), (0, nothing)),
		rightspinevisible = false, topspinevisible = false, xgridvisible = false)
	rest = [j for j in eachindex(colors) if colors[j] == FURNITURE]
	for j in eachindex(colors)
		j in rest || lines!(ax, line.times, 100line.rates[:, j]; color = colors[j], linewidth = 2, label = "obstacle $j")
	end
	isempty(rest) || lines!(ax, line.times, 100vec(sum(line.rates[:, rest]; dims = 2)); color = FURNITURE, linewidth = 2, label = "all others")
	vlines!(ax, time; color = INK, linewidth = 1.5)
	return ax
end

# --- Playing ---

play_plan(scene::Scenes.Scene, solution::PlannerSolution; kw...) = play_plan(scene, space_time_path(solution.path); graph = solution, kw...)
function play_plan(scene::Scenes.Scene, path, start...; speed = 1.0, dt = 0.02, kw...)
	return with_theme(theme_latexfonts(); fontsize = 15) do
		player = _player(scene, path, start...; dt, kw...)
		_controls!(player, seed -> simulate_run(scene, path, start...; dt, seed), speed)
		player.figure
	end
end

function _controls!(player::Player, new_run, speed)
	first_time, last_time = extrema(player.line.times)
	row = player.figure[4, 1] = GridLayout()
	play = Button(row[1, 1]; label = "Play", width = 70)
	slider = Slider(row[1, 2]; range = range(first_time, last_time; length = 1001), startvalue = first_time)
	again = Button(row[1, 3]; label = "Another run")
	search = Button(row[1, 4]; label = "Next collision")
	speeds = Menu(row[1, 5]; options = [("$(s)x", s) for s in sort!(unique([0.25, 0.5, 1.0, 2.0, speed]))], default = "$(speed)x", width = 80)
	playing = Observable(false)
	clock = Ref(first_time) # finer than the steps of the slider
	on(playing) do p
		play.label[] = p ? "Pause" : "Play"
	end
	on(slider.value) do t
		abs(t - clock[]) > (last_time - first_time) / 900 && (clock[] = t) # moved by hand
		player.time[] = t
	end
	on(play.clicks) do _
		clock[] >= last_time && (clock[] = first_time)
		playing[] = !playing[]
	end
	on(events(player.figure).tick) do tick
		playing[] || return
		clock[] = min(clock[] + tick.delta_time * speeds.selection[], last_time)
		set_close_to!(slider, clock[])
		clock[] >= last_time && (playing[] = false)
	end
	on(_ -> _replace_run!(player, new_run, player.seed[] + 1), again.clicks)
	on(search.clicks) do _
		for seed in (player.seed[] + 1):(player.seed[] + 5_000)
			run = new_run(seed)
			collided(run) && return _replace_run!(player, _ -> run, seed)
		end
		@info "No collision in 5000 more runs."
	end
	return nothing
end
function _replace_run!(player, new_run, seed)
	run = new_run(seed)
	player.seed[] = seed # before the run, whose observers read it
	player.run[] = run
	return nothing
end

record_plan(file, scene::Scenes.Scene, solution::PlannerSolution; kw...) = record_plan(file, scene, space_time_path(solution.path); graph = solution, kw...)
function record_plan(file, scene::Scenes.Scene, path, start...; framerate = 30, speed = 1.0, kw...)
	with_theme(theme_latexfonts(); fontsize = 15) do
		player = _player(scene, path, start...; kw...)
		first_time, last_time = extrema(player.line.times)
		frames = range(first_time, last_time; step = speed / framerate)
		record(t -> player.time[] = t, player.figure, file, frames; framerate)
	end
	return file
end
