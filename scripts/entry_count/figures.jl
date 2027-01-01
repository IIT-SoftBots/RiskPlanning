# Data of the figures of the working note, as TikZ macros. The drawings themselves are in the folder `figs` of the note and
# use the colours of the paper.
# Usage: julia --project=. scripts/entry_count/figures.jl <results of scenes.jl run, *.json> <results of bicycle_scenes.jl, *.json> <output folder>
include("steering.jl")
include("scene_planning.jl")

at(p) = @sprintf("(%.3f,%.3f)", p[1], p[2])
line(points) = join(map(at, points), " -- ")
outline(polygon) = line(polygon.vertices) * " -- cycle"
macro_line(name, body) = "\\def\\$name{$body}\n"
letter(k) = string('A' + k - 1)

# --- The bicycle and its seven cases ---

"Rear axle of a simulated bicycle every `skip` steps."
function driven(rng, scene, path, moments; dt = 0.01, skip = 20)
	MC, e = RiskPlanning.MonteCarlo, scene.robot.error
	grid, nominal = MC.sample_path(path, dt)
	controls = MC._controls(e, nominal)
	step = RiskPlanning.ErrorModels.transition(e, grid[2])
	ξ = cholesky(Symmetric(moments.cov)).L * randn(rng, SVector{5})
	x, δ = pose_compose(nominal[1][1], SVector(ξ[1], ξ[2], ξ[3])), SVector(ξ[4], ξ[5])
	out = [x]
	for i in 1:(length(nominal) - 1)
		x, δ = MC._drive(rng, e, x, δ, controls[i], step)
		(i % skip == 0 || i == length(nominal) - 1) && push!(out, x)
	end
	return out
end
body_at(pose) = outline(ConvexPolygon(map(v -> rotation(pose[3]) * v + SVector(pose[1], pose[2]), BODY.vertices)))

function bicycle_data(io)
	for (k, case) in enumerate(cases())
		scene, path, moments = problem(case)
		o, T = scene.obstacles[1], duration(path)
		pose(t) = state_at(path, t)[1]
		distance(t, o) = (x = pose(t); hypot((x[1] + 0.3cos(x[3]), x[2] + 0.3sin(x[3])) .- Tuple(nominal_position(o.motion, t))...))
		closest = [(argmin(t -> distance(t, o), range(0, T; length = 701)), o) for o in scene.obstacles]
		all_of(f) = join((f(t, o) for (t, o) in closest), " ")
		std(t, o) = sqrt(RiskPlanning.ErrorModels.axis_moments(o.error, t)[1])
		rng, n = Xoshiro(1), letter(k)
		write(io, macro_line("bkPath$n", line(pose.(range(0, T; length = 60)))), macro_line("bkDriven$n", join([line(driven(rng, scene, path, moments)) for _ in 1:40], " ")),
			macro_line("bkStart$n", body_at(START)), macro_line("bkClose$n", all_of((t, o) -> body_at(pose(t)))), macro_line("bkEnd$n", body_at(pose(T))),
			macro_line("bkPerson$n", all_of((t, o) -> outline(translate(PERSON, nominal_position(o.motion, t))))), macro_line("bkHalo$n", all_of((t, o) -> at(nominal_position(o.motion, t)) * @sprintf(" circle (%.3f)", 2std(t, o)))),
			macro_line("bkFrom$n", at(nominal_position(o.motion, 0.0))), macro_line("bkTo$n", at(nominal_position(o.motion, T))))
	end
end

# --- Dubins paths against biarcs ---

function steering_data(io)
	_, arcs, obstacle = PATHS[1]
	pose(p, s) = end_pose(START, truncate_path(p, s))
	points(p) = line(pose(p, s) for s in range(0, path_length(p); length = 120))
	function steps(p) # curvature over the arc length
		s, out = 0.0, String[]
		for a in p
			push!(out, @sprintf("(%.4f,%.4f) (%.4f,%.4f)", s, a.curvature, s + a.length, a.curvature))
			s += a.length
		end
		return join(out, " ")
	end
	first_error = initial_moments(NOISY; position_std = P0, heading_std = H0)
	entries(p) = pose_entry_count(FULL, Scene(Robot(BODY, NOISY), (obstacle,)), ArcPath(START, 1.0, p), first_error)[1]
	numbers = (1, 2, 4, 8, 16, 32, 64)
	curve(connect) = join((@sprintf("(%d,%.5f)", n, 100entries(chain(connect, arcs, n))) for n in numbers), " ")
	dubins, gentle = chain(steer, arcs, 4), chain(biarc, arcs, 4)
	write(io, macro_line("stPath", points(arcs)), macro_line("stDubins", points(dubins)), macro_line("stDubinsSteps", steps(dubins)), macro_line("stBiarcSteps", steps(gentle)),
		macro_line("stMax", @sprintf("%.4f", κMAX)), macro_line("stPoses", join((at(pose(arcs, 4.0k / 4)) for k in 0:4), ",")), macro_line("stEnd", body_at(pose(arcs, 4.0))), macro_line("stStart", body_at(START)),
		macro_line("stPerson", outline(translate(PERSON, nominal_position(obstacle.motion, 0.0)))), macro_line("stDubinsCount", curve(steer)), macro_line("stBiarcCount", curve(biarc)), macro_line("stExact", @sprintf("%.5f", 100entries(arcs))))
	goal = SVector(5.0, 1.5, 0.0)
	write(io, macro_line("stLaneDubins", points(steer(BIKE, START, goal))), macro_line("stLaneBiarc", points(biarc(BIKE, START, goal))))
end

# --- The bicycle in the scenes ---

"Plans of bicycle_scenes.jl for the first scenes: the set of routes, and the graph with the body every second."
function bicycle_scene_data(io, rows; scenes = 1:6)
	for (k, r) in enumerate(rows[scenes])
		n = letter(k)
		drive(p) = ArcPath(SVector{3, Float64}(p["start"]), [a[3] for a in p["arcs"]], [ArcSegment(a[1], a[2]) for a in p["arcs"]])
		routes, graph = drive(r["routes"]), drive(r["graph 10000, again"])
		points(p) = line(state_at(p, t)[1] for t in range(0, duration(p); length = 90))
		write(io, macro_line("bsScene$n", scene_drawing(paper_scene(r["scene"]), (4.0,); horizon = min(9.0, duration(graph)))), macro_line("bsRoutes$n", points(routes)), macro_line("bsGraph$n", points(graph)),
			macro_line("bsBodies$n", join((body_at(state_at(graph, t)[1]) for t in 0:1:duration(graph)), " ")), macro_line("bsNow$n", body_at(state_at(graph, 4.0)[1])),
			macro_line("bsRoutesRisk$n", percent(r["routes"]["N"]) * " / " * percent(r["routes"]["P"])), macro_line("bsGraphRisk$n", percent(r["graph 10000, again"]["N"]) * " / " * percent(r["graph 10000, again"]["P"])))
	end
end

# --- Scenes ---

position_at(path, t) = (k = clamp(searchsortedlast([x[3] for x in path], t), 1, length(path) - 1); s = clamp((t - path[k][3]) / (path[k + 1][3] - path[k][3]), 0, 1); path[k] + s * (path[k + 1] - path[k]))
"All that is drawn of a scene, as TikZ commands with the styles `box`, `vague`, `walker`, `spread` and `way` of the note."
function scene_drawing(scene, times; horizon)
	out = String[]
	for o in scene.obstacles
		p, std = nominal_position(o.motion, 0.0), sqrt(o.error.position)
		if iszero(o.motion.velocity)
			corner = o.shape.vertices[argmax(sum.(o.shape.vertices))]
			grown = box_polygon(2(corner[1] + std), 2(corner[2] + std))
			std > 0.05 && push!(out, "\\fill[vague] $(outline(translate(grown, p)));")
			push!(out, "\\path[box] $(outline(translate(o.shape, p)));")
		else
			push!(out, "\\draw[way] $(at(p)) -- $(at(nominal_position(o.motion, horizon)));")
			for t in times
				radius = 2sqrt(RiskPlanning.ErrorModels.axis_moments(o.error, t)[1])
				push!(out, @sprintf("\\path[spread] %s circle (%.3f);\\path[walker] %s circle (.12);", at(nominal_position(o.motion, t)), radius, at(nominal_position(o.motion, t))))
			end
		end
	end
	return join(out)
end

"A probability in per cent, with two digits."
percent(x) = x >= 0.1 ? @sprintf("%.0f\\%%", 100x) : x >= 0.01 ? @sprintf("%.1f\\%%", 100x) : x >= 0.001 ? @sprintf("%.2f\\%%", 100x) : @sprintf("%.3f\\%%", 100x)
const PLANS = ("rd" => "Rd", "mid" => "Mid", "count" => "Count", "rd_refined" => "RdFix", "mid_refined" => "MidFix", "ways" => "Ways")
states(row, name) = [SVector{3, Float64}(x) for x in row[name]["path"]]
function scene_data(io, D)
	function drawing(n, scene, row, times)
		write(io, macro_line("jsScene$n", scene_drawing(scene, times; horizon = min(9.0, row["count"]["T"]))))
		for (name, short) in PLANS
			path = states(row, name)
			write(io, macro_line("js$short$n", line(path)), macro_line("js$(short)Risk$n", percent(row[name]["N"]) * " / " * percent(row[name]["P"])))
			for (k, t) in enumerate(times)
				write(io, macro_line("js$short$(n)At$(letter(k))", at(position_at(path, t))[2:(end - 1)]))
			end
		end
	end
	drawing("Drawn", drawn_scene(), D["drawn"], (3.0, 5.0))
	scenes = D["source"] == "paper" ? first.(paper_scenes()) : [random_scene(r["scene"]) for r in D["scenes"]]
	for k in 1:min(6, length(scenes))
		drawing(letter(k), scenes[k], D["scenes"][k], (4.0,))
	end
	for (name, short) in PLANS # share of the scenes in which the plan is within a factor of the best one
		loss = sort([max(1.0, r[name]["J"] / r["best"]) for r in D["scenes"]])
		share(x) = count(<=(x), loss) / length(loss)
		inner = [(x, k / length(loss)) for (k, x) in enumerate(loss) if 1.0005 < x < 20]
		write(io, macro_line("jsCdf$short", join((@sprintf("(%.4f,%.3f)", x, y) for (x, y) in vcat((1.0, share(1.0005)), inner, (20.0, share(20.0)))), " ")))
	end
end

if abspath(PROGRAM_FILE) == @__FILE__
	results, bicycles, folder = ARGS
	mkpath(folder)
	for (name, f) in ("bicycle" => bicycle_data, "steering" => steering_data, "scenes" => io -> scene_data(io, JSON.parsefile(results)), "bicycle_scenes" => io -> bicycle_scene_data(io, JSON.parsefile(bicycles)))
		open(joinpath(folder, "data_$name.tex"), "w") do io
			write(io, "% written by scripts/entry_count/figures.jl of RiskPlanning\n")
			f(io)
		end
	end
end
