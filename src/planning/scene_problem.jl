"Planning among obstacles that move: the question and the answer, for a robot that slides or drives."
module SceneProblems

using ..Geometry
using ..Geometry: rounded, reach
using ..Dynamics
using ..ErrorModels
using ..Scenes
using ..CollisionChecking
using ..PlanningCore
using ..PathObjectives
using ..EntryCount
using ..EntryCountCosts
using ..PoseEntryCount
using LinearAlgebra: dot
using StaticArrays

import ..SolutionUtils: is_successful

export SceneProblem, SceneSolution

"""
	SceneProblem(scene; start = (0, 0, 0), goal = (10, 0), horizon = 14.0, objective = SoftRiskLimit(0.01),
		workspace = AxisAlignedBox(SVector(-1.1, -4.75), SVector(11.1, 4.75)), first_error)

Drive the robot of the `scene` from the pose `start` to the point `goal`, within its speed limits, before the time `horizon`.
The whole planned body stays in the room `workspace`, not only its reference point. This says nothing about errors: to count
the risk of touching a wall, add the wall to the scene as an obstacle with `NoError`.
`objective` says what is best: `SoftRiskLimit(limit)`, the fastest path with a soft limit on its risk, or
`WeightedTime(weight)`, expected entries plus weighted time. `first_error` is the law of the first pose error of a bicycle.
"""
struct SceneProblem{S <: Scene, O <: AbstractPathObjective, E}
	scene::S
	start::SVector{3, Float64}
	goal::SVector{2, Float64}
	workspace::AxisAlignedBox{2, Float64}
	horizon::Float64
	objective::O
	first_error::E
end
SceneProblem(scene::Scene; start = (0.0, 0.0, 0.0), goal = (10.0, 0.0), horizon = 14.0, objective = SoftRiskLimit(0.01),
	workspace = AxisAlignedBox(SVector(-1.1, -4.75), SVector(11.1, 4.75)), first_error = _first_error(scene.robot.error)) =
	_checked(SceneProblem(scene, SVector{3, Float64}(start), SVector{2, Float64}(goal), workspace, Float64(horizon), objective, first_error))
"The highest speed that a plan may use."
top_speed(p::SceneProblem) = p.scene.robot.speeds[2]
function _checked(p::SceneProblem)
	isfinite(top_speed(p)) || throw(ArgumentError("a planner needs a robot with a top speed: Robot(shape, error; speeds = (0, 1.5))"))
	turns = p.scene.robot.error isa BicycleError
	body_fits(p, turns ? p.start : SVector(p.start[1], p.start[2], 0.0)) || throw(ArgumentError("the robot does not fit into the workspace at the start"))
	# the heading at the goal is free for a robot that turns: the planner checks the pose it chooses
	(turns ? p.goal in p.workspace : body_fits(p, SVector(p.goal[1], p.goal[2], 0.0))) || throw(ArgumentError("the robot does not fit into the workspace at the goal"))
	return p
end
_first_error(::AbstractErrorModel) = nothing
_first_error(e::BicycleError) = initial_moments(e; position_std = 0.05, heading_std = 0.03)

# --- The room ---

"""
	reference_region(room, shape, heading) -> AxisAlignedBox

Where the reference point may be so that the whole body, at this `heading`, is in the room. For a box it is a box again:
each wall moves inwards by how far the body reaches towards it. It depends on the heading, so for a robot that turns it is
a different box for every pose.
"""
function reference_region(room::AxisAlignedBox{2}, shape, heading)
	back = rotation(float(heading))'
	reaches(n) = maximum(S -> reach(S.core, back * n) + S.radius, map(rounded, parts(shape)))
	x, y = SVector(1.0, 0.0), SVector(0.0, 1.0)
	return AxisAlignedBox(room.lo + SVector(reaches(-x), reaches(-y)), room.hi - SVector(reaches(x), reaches(y)))
end

"Is the whole body in the room at the pose `(x, y, θ)`? The tolerance forgives rounding."
function body_fits(p::SceneProblem, pose; tolerance = 1e-9)
	region = reference_region(p.workspace, p.scene.robot.shape, pose[3])
	return all(region.lo .- tolerance .<= SVector(pose[1], pose[2]) .<= region.hi .+ tolerance)
end
"The same for all poses along a path of arcs, tested every `step` metres."
function body_fits(p::SceneProblem, path::ArcPath; step = 0.05)
	pose = path.start
	for arc in path.arcs
		n = max(1, ceil(Int, arc.length / step))
		all(k -> body_fits(p, propagate(pose, arc, arc.length * k / n)), 0:n) || return false
		pose = propagate(pose, arc)
	end
	return true
end

# --- Walls ---

"""
One convex part of the robot and one of an obstacle whose place is certain (`NoError`), for the test of the planned body.

Why edges through such an obstacle are rejected before they are priced. The count does not forbid them: it charges about one
entry for going in, and nothing for staying inside. But a planned body that touches the obstacle collides with a probability of
tens of per cent, so no useful plan does it. The test is far cheaper than the count, and paths through an obstacle would take
places from real ways around it. An uncertain obstacle is left to the count, since an overlap with its nominal place says
less.
"""
struct Wall{A, B, N, M}
	robot::A
	shape::B
	robot_normals::N
	motion::M
	radius::Float64
	reach::Float64
end
function Wall(a, b, motion)
	A, B = rounded(a), rounded(b)
	return Wall(A.core, B.core, side_normals(A.core), motion, Float64(A.radius + B.radius), Float64(bounding_radius(A) + bounding_radius(B)))
end
walls(scene::Scene) = Tuple(Wall(a, b, o.motion) for o in scene.obstacles if o.error isa NoError for a in parts(scene.robot.shape) for b in parts(o.shape))
function touches(w::Wall, pose, t)
	z = nominal_position(w.motion, t) - SVector(pose[1], pose[2])
	dot(z, z) <= w.reach^2 || return false
	back = rotation(pose[3])'
	return overlap(w.robot, ConvexPolygon(map(v -> back * v, w.shape.vertices)), back * z, w.radius; normals_A = w.robot_normals)
end
"Does the planned body touch a wall on a path that starts at time `t0`? Tested every `step` metres."
function touches_wall(walls::Tuple, path::ArcPath, t0; step = 0.05)
	isempty(walls) && return false
	pose, t = path.start, t0
	for (arc, v) in zip(path.arcs, path.speeds)
		n = max(1, ceil(Int, arc.length / step))
		for k in 0:n
			s = arc.length * k / n
			x = propagate(pose, arc, s)
			any(w -> touches(w, x, t + s / v), walls) && return true
		end
		pose, t = propagate(pose, arc), t + arc.length / v
	end
	return false
end

"Region of the reference point of a robot that does not turn."
sliding_region(p::SceneProblem) = reference_region(p.workspace, p.scene.robot.shape, 0.0)

"""
	SceneSolution

- `status`: `:success` or `:failed`.
- `path`: a `TimedPath`, or an `ArcPath` for a bicycle; `nothing` without a solution.
- `entries`: expected entries of the path, counted again with many points in time.
- `value`: value of the objective of the problem.
- `graph`: what the planner searched: the `PlannerSolution` of a graph, or pairs `(path, cost)` of candidates.
- `ways`: the path and the others that the planner improved, one for each way around the obstacles, as `(path, value)` with the
  value that the planner saw, the best first.
- `planning_time`, `refinement_time`: seconds.
"""
struct SceneSolution{P, G}
	status::Symbol
	path::P
	entries::Float64
	value::Float64
	graph::G
	ways::Vector{Tuple{P, Float64}}
	planning_time::Float64
	refinement_time::Float64
end
is_successful(s::SceneSolution) = s.status == :success

"A path and, for a bicycle, the law of its first error: what the count, the simulation and the plots take."
plan_arguments(problem::SceneProblem, path) = problem.first_error === nothing ? (path,) : (path, problem.first_error)

"Expected entries of a path, with many points in time."
function careful_entries(problem::SceneProblem, path::TimedPath)
	states = [SVector(p[1], p[2], t) for (p, t) in zip(path.points, path.times)]
	return entry_count(EntryCountCost(problem.scene; nodes = Val(6), step = 0.5), states)
end
careful_entries(problem::SceneProblem, path::ArcPath) = first(pose_entry_count(ContactLines{9}(), problem.scene, path, problem.first_error))

travel_time(path::TimedPath) = path.times[end] - path.times[1]
travel_time(path::ArcPath) = duration(path)

"The solution with the best of some paths, given as `(path, value)`. Its risk is counted here."
function solved(problem::SceneProblem, paths, graph, planning_time, refinement_time)
	ways = sort(paths; by = last)
	path = ways[1][1]
	entries = careful_entries(problem, path)
	return SceneSolution(:success, path, entries, path_value(problem.objective, entries, travel_time(path)), graph, ways, planning_time, refinement_time)
end
failed(graph, planning_time) = SceneSolution(:failed, nothing, NaN, Inf, graph, Tuple{Nothing, Float64}[], planning_time, 0.0)

"""
Cost of an edge in the search: its expected entries, and a tiny price `effort` on `∫ |v|² dt`. All paths to a state in space
and time take the same time, and where there is no risk they would all cost the same: the graph would zigzag for nothing.
The effort settles such ties in favour of the straight path at constant speed. It is too small to buy any risk.
"""
struct TieBreaker{C <: EntryCountCost, W <: Tuple} <: CostFunctional
	entries::C
	effort::Float64
	walls::W # collision sets and motions of the obstacles whose place is certain
end
function TieBreaker(scene::Scene, effort)
	walls = map(o -> (minkowski_difference(scene.robot.shape, o.shape), o.motion), filter(o -> o.error isa NoError, scene.obstacles))
	return TieBreaker(EntryCountCost(scene), effort, walls)
end
"Does the nominal body touch an obstacle whose place is certain? See `Wall` for the reason to ask."
function _blocked(c::TieBreaker, a, b)
	from(motion, x) = nominal_position(motion, x[3]) - SVector(x[1], x[2])
	return any(((set, motion),) -> sweep_intersecting(set, from(motion, a), from(motion, b)), c.walls)
end
_effort(c::TieBreaker, a, b) = c.effort * ((b[1] - a[1])^2 + (b[2] - a[2])^2) / (b[3] - a[3])
(c::TieBreaker)(a::SVector{3}, b::SVector{3}) = _blocked(c, a, b) ? oftype(c.effort, Inf) : c.entries(a, b) + _effort(c, a, b)
Dynamics.edge_lower_bound(c::TieBreaker, a, b) = edge_lower_bound(c.entries, a, b) + _effort(c, a, b)

"The problem of a sliding robot as a search for states `(x, y, t)`, with edges of at most `reach` seconds."
function search_problem(p::SceneProblem, reach; effort = 1e-6)
	p.scene.robot.error isa BicycleError && throw(ArgumentError("this search is for a robot that slides; the one of a bicycle is set up by plan!(::SpaceTimeGraph, problem)"))
	region = sliding_region(p)
	lo, hi = region.lo, region.hi
	return PlanningProblem(SVector(p.start[1], p.start[2], 0.0), GoalState(SVector(p.goal[1], p.goal[2], 0.0), 1e-9),
		AxisAlignedBox(SVector(lo[1], lo[2], 0.0), SVector(hi[1], hi[2], p.horizon)), CollisionChecker(AxisAlignedBox{3, Float64}[]),
		SpaceTimeSteering(TieBreaker(p.scene, effort), top_speed(p), reach))
end

end # module SceneProblems
