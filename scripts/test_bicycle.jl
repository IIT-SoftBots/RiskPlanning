# Run the cells in order in VS Code, or include this file in a Julia REPL.
using DrWatson
@quickactivate "RiskPlanning"
using RiskPlanning, StaticArrays, LinearAlgebra
using CairoMakie: Figure, Axis, DataAspect, Point2f, poly!, lines!, axislegend, rowsize!, Relative

module BicycleExamples
include("entry_count/random_scenes.jl")
end

## Scene and controls
# Choose :drawn, :random or :paper. Only the obstacle descriptions are reused.
scene_source = :drawn
seed = 4221
paper_index = 1
# How many of each, for :random: boxes known within 2 to 30 cm are uncertain
pedestrians = 2
uncertain = 4
certain = 0
speed = 1.4
time_weight = 0.01
risk_limit = 0.05 # soft limit on the expected entries of the whole path; Inf for none
steepness = 10.0 # exceeding the limit by 100 % is as bad as this many more seconds
show_graph = true
show_uncertainty = true
snapshots = 6

function bicycle_scene(source, seed, index; numbers...)
	examples = BicycleExamples
	layout = if source == :drawn
		examples.drawn_scene()
	elseif source == :random
		examples.random_scene(seed; numbers...)
	elseif source == :paper
		first(examples.paper_scenes()[index])
	else
		error("Choose :drawn, :random or :paper")
	end
	bike = BicycleDynamics(0.7, 0.6)
	model = BicycleError(bike; speed_std = 0.15, steer_std = 0.12, along = 0.8, lateral = 0.6, heading = 1.2)
	body = RiskPlanning.translate(box_polygon(1.2, 0.5), SVector(0.3, 0.0))
	return RiskPlanning.Scene(Robot(body, model), layout.obstacles)
end

scene = bicycle_scene(scene_source, seed, paper_index; pedestrians, uncertain, certain)
initial = initial_moments(scene.robot.error; position_std = 0.05, heading_std = 0.03)

## Search a small graph through two rows of intermediate poses.
# Each route is evaluated in one pass so arrival time and belief carry across the join.
function bicycle_routes(bike, speed)
	start, goal = SVector(0.0, 0.0, 0.0), SVector(BicycleExamples.GOAL..., 0.0)
	paths = ArcPath{Float64}[]
	for y1 in -3.2:0.4:3.2, y2 in -3.2:0.4:3.2
		a, b = SVector(3.3, y1, 0.0), SVector(6.7, y2, 0.0)
		left, middle, right = biarc(bike, start, a), biarc(bike, a, b), biarc(bike, b, goal)
		any(isnothing, (left, middle, right)) && continue
		push!(paths, ArcPath(start, speed, vcat(left, middle, right)))
	end
	return paths
end

routes = bicycle_routes(scene.robot.error.dynamics, speed)
scores = pose_entry_counts(ContactLines(), scene, routes, initial)
objective = SoftRiskLimit(risk_limit; steepness, time_weight)
costs = path_value.(Ref(objective), first.(scores), duration.(routes))
best = argmin(costs)
path = routes[best]
bound_rule = HeadingBound()
bound = start_bound(bound_rule, scene, path, initial) + first(pose_entry_count(bound_rule, scene, path, initial))
@show length(routes) duration(path) costs[best] first(scores[best]) bound

## Static graph and synchronized 2σ position snapshots
function bicycle_view(scene, routes, path, initial; show_graph, show_uncertainty, snapshots)
	fig = Figure(size = (1100, 820))
	ax = Axis(fig[1, 1]; xlabel = "x (m)", ylabel = "y (m)", aspect = DataAspect(),
		title = "Bicycle and pedestrians  •  matching times from light to dark",
		subtitle = show_uncertainty ? "Dashed contours show 2σ position uncertainty" : "")
	unc = Axis(fig[2, 1]; xlabel = "Time (s)", ylabel = "Largest position σ (m)")
	robot_color = :steelblue4
	palette = (:darkorange2, :purple4)
	function footprint(shape, center, R, color, alpha)
		poly!(ax, [Point2f(center + R * v) for v in Tuple(shape.vertices)];
			color = (color, alpha / 3), strokecolor = (color, alpha), strokewidth = 1.5)
	end
	function ellipse(center, covariance, color, alpha)
		show_uncertainty || return
		L = cholesky(Symmetric(covariance)).L
		points = [Point2f(center + 2L * SVector(cos(t), sin(t))) for t in range(0, 2π; length = 81)]
		lines!(ax, points; color = (color, alpha), linestyle = :dash)
	end
	pose_at(p, t) = end_pose(p.start, truncate_path(p.arcs, t * p.speed))
	trace(p) = [Point2f(pose_at(p, t)[1:2]) for t in range(0, duration(p); length = 121)]
	if show_graph
		for p in routes
			lines!(ax, trace(p); color = (:slategray, 0.07))
		end
	end
	times = range(0, duration(path); length = snapshots)
	for (i, o) in enumerate(scene.obstacles)
		at(t) = nominal_position(o.motion, t)
		if iszero(o.motion.velocity)
			footprint(o.shape, at(0), I, :gray35, 0.9)
			continue
		end
		color = palette[mod1(i, length(palette))]
		lines!(ax, Point2f.(at.(times)); color, linestyle = :dot)
		for (k, t) in enumerate(times)
			alpha = 0.25 + 0.75k / snapshots
			footprint(o.shape, at(t), I, color, alpha)
			ellipse(at(t), error_moments(o.error, t).ww, color, alpha)
		end
		lines!(unc, times, [sqrt(error_moments(o.error, t).ww[1, 1]) for t in times];
			color, label = "Pedestrian $i", linestyle = isodd(i) ? :solid : :dash)
	end
	lines!(ax, trace(path); color = robot_color, linewidth = 3)
	function belief(t)
		m = initial
		for arc in truncate_path(path.arcs, t * path.speed)
			m = propagate_moments(scene.robot.error, m, path.speed, arc.curvature, arc.length / path.speed)
		end
		return m
	end
	xy = SVector(1, 2)
	for (k, t) in enumerate(times)
		x, m = pose_at(path, t), belief(t)
		R = RiskPlanning.rotation(x[3])
		alpha = 0.25 + 0.75k / snapshots
		footprint(scene.robot.shape, x[xy], R, robot_color, alpha)
		# First-order projection of the rear axle position in the nominal body frame.
		ellipse(x[xy] + R * m.mean[xy], R * m.cov[xy, xy] * R', robot_color, alpha)
	end
	grid = range(0, duration(path); length = 101)
	lines!(unc, grid, [sqrt(maximum(eigvals(Symmetric(belief(t).cov[xy, xy])))) for t in grid];
		color = robot_color, linewidth = 2, label = "Bicycle rear axle")
	axislegend(unc; position = :lt)
	rowsize!(fig.layout, 2, Relative(0.24))
	return fig
end

fig = bicycle_view(scene, routes, path, initial; show_graph, show_uncertainty, snapshots)
display(fig)

## The candidates and the chosen path in one picture (view = :spacetime for the time as an axis), and the player
using GLMakie: GLMakie
GLMakie.activate!()
display(GLMakie.Screen(), plot_plan(scene, path, initial; graph = collect(zip(routes, costs))))
display(GLMakie.Screen(), play_plan(scene, path, initial))
