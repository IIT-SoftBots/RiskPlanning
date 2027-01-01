"""
Not a search: the best of a fixed set of routes for a bicycle. A baseline for `SpaceTimeGraph`, which plans for one too.
"""
module FixedRoutesPlanner

using ..Geometry
using ..Dynamics
using ..ErrorModels
using ..PlanningCore
using ..PathObjectives
using ..PoseEntryCount
using ..SceneProblems
using ..SceneProblems: body_fits, top_speed, solved, failed
using StaticArrays

export FixedRoutes

"""
	FixedRoutes(; speed = 1.4, width = 3.2, spacing = 0.4, time_points = 4)

Biarcs through two rows of poses, at one and two thirds of the way to the goal and up to `width` to the side, driven at
constant `speed`. Those that keep the body in the workspace are scored, and the best is returned. The scores use
`time_points` points in time per half second: 4 are within 1.4 % for nine routes in ten, at two thirds of the cost of the 6
with which the chosen route is counted again.
"""
Base.@kwdef struct FixedRoutes <: AbstractPlanner
	speed::Float64 = 1.4
	width::Float64 = 3.2
	spacing::Float64 = 0.4
	time_points::Int = 4
end

function PlanningCore.plan!(planner::FixedRoutes, problem::SceneProblem; refine::Bool = false)
	problem.scene.robot.error isa BicycleError || throw(ArgumentError("FixedRoutes is for a bicycle. For a robot that does not turn, use SpaceTimeGraph()."))
	refine && throw(ArgumentError("the paths of a bicycle cannot be refined yet"))
	planner.speed <= top_speed(problem) || throw(ArgumentError("the routes are faster than the robot"))
	routes, scores = nothing, nothing
	seconds = @elapsed begin
		routes = filter(r -> duration(r) <= problem.horizon && body_fits(problem, r), _routes(planner, problem))
		scores = pose_entry_counts(ContactLines(), problem.scene, routes, problem.first_error; nodes = Val(planner.time_points))
	end
	values = [path_value(problem.objective, first(s), duration(r)) for (r, s) in zip(routes, scores)]
	graph = collect(zip(routes, values))
	return isempty(routes) ? failed(graph, seconds) : solved(problem, [(routes[argmin(values)], minimum(values))], graph, seconds, 0.0)
end

function _routes(planner::FixedRoutes, problem::SceneProblem)
	bike = problem.scene.robot.error.dynamics
	way = problem.goal - SVector(problem.start[1], problem.start[2])
	θ = atan(way[2], way[1])
	goal = SVector(problem.goal[1], problem.goal[2], θ)
	function pose(share, side)
		p = SVector(problem.start[1], problem.start[2]) + share * way + rotation(θ) * SVector(0.0, side)
		return SVector(p[1], p[2], θ)
	end
	sides = (-planner.width):planner.spacing:planner.width
	paths = ArcPath{Float64}[]
	for y1 in sides, y2 in sides
		a, b = pose(1 / 3, y1), pose(2 / 3, y2)
		parts = biarc(bike, problem.start, a), biarc(bike, a, b), biarc(bike, b, goal)
		any(isnothing, parts) || push!(paths, ArcPath(problem.start, planner.speed, vcat(parts...)))
	end
	return paths
end

end # module FixedRoutesPlanner
