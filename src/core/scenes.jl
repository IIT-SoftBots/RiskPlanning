"""
The simulated world: shapes, nominal motions and errors of a robot and of obstacles. Costs approximate a scene and the
Monte Carlo simulates it, so that both start from the same description.
"""
module Scenes

using ..Geometry
using ..ErrorModels
using ..RiskCostsDefinitions
using ..RiskCostsDefinitions: uncertain_obstacles
using StaticArrays

export LinearMotion, Obstacle, Robot, Scene, nominal_position

"Predicted motion of a reference point at constant velocity, zero by default."
struct LinearMotion{N, T}
	position::SVector{N, T}
	velocity::SVector{N, T}
end
LinearMotion(position::SVector) = LinearMotion(position, zero(position))
nominal_position(m::LinearMotion, t) = m.position + m.velocity * t

"""
	Obstacle(shape, motion, error = NoError(); severity = 1)

Four independent parts: what it looks like (in its own frame), where it should be, how wrong that can be, and how bad a
collision is. The obstacle keeps its orientation. `motion` may be a position.
"""
struct Obstacle{S, M <: LinearMotion, E <: AbstractErrorModel, T}
	shape::S
	motion::M
	error::E
	severity::T
end
Obstacle(shape, motion::LinearMotion, error::AbstractErrorModel = NoError(); severity = 1.0) = Obstacle(shape, motion, error, severity)
Obstacle(shape, position::SVector, error::AbstractErrorModel = NoError(); severity = 1.0) = Obstacle(shape, LinearMotion(position), error, severity)

"""
	Robot(shape, error = NoError())

`shape` is drawn around the reference point that the planned path moves, for instance the rear axle.
"""
struct Robot{S, E <: AbstractErrorModel}
	shape::S
	error::E
end
Robot(shape) = Robot(shape, NoError())

"""
	Scene(robot, obstacles)

A robot and the uncertain obstacles around it. The error of the robot is shared by all obstacles.
"""
struct Scene{R <: Robot, O <: Tuple}
	robot::R
	obstacles::O
end
Scene(robot::Robot, obstacles::AbstractVector) = Scene(robot, Tuple(obstacles))

"""
	Scene(cost::RiskCosts; error = FrozenError)

World that a Risk Density cost describes: a point and balls that stand still at uncertain places. `error` turns the law
of a position into an error model: `FrozenError` (H3) or `RedrawnError` (H2).
"""
function Scene(cost::RiskCosts; error = FrozenError)
	obstacles = map(Tuple(uncertain_obstacles(cost))) do o
		Obstacle(Ball(zero(o.mean), o.radius), LinearMotion(o.mean), error(o.context), o.severity)
	end
	N, T = length(first(cost.obstacles).mean), typeof(first(cost.obstacles).radius)
	return Scene(Robot(Ball(zero(SVector{N, T}), zero(T))), obstacles)
end

end # module Scenes
