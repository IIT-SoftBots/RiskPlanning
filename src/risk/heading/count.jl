# Integral over the time along a path.

"""
	pose_entry_count(rule, scene, path, moments; nodes = 6, step = 0.5) -> (count, moments)

Expected entries along an `ArcPath`, driven at constant speed by a robot with a `BicycleError`. The moments at the end of
the path are returned, so that the next edge can start from them.
"""
function pose_entry_count(rule::AbstractHeadingRule, scene::Scene, path::ArcPath, moments::PoseMoments; t0 = 0.0, nodes::Val = Val(6), step = 0.5)
	robot = scene.robot
	total = 0.0
	final = _walk(robot.error, path, moments, nodes, step) do weight, pose, κ, here, t
		for o in scene.obstacles
			c = Encounter(robot.error, pose, path.speed, κ, here, o, t0 + t)
			total += weight * o.severity * _shape_rate(rule, c, robot.shape, o.shape)
		end
	end
	return total, final
end

"Call `f(weight, pose, curvature, moments, time)` at Gauss points in time along the path; returns the moments at its end."
function _walk(f, error::BicycleError, path::ArcPath, moments, ::Val{K}, step) where {K}
	x, w = _nodes(Val(K))
	t, pose = 0.0, path.start
	for arc in path.arcs
		T = arc.length / path.speed
		pieces = max(1, ceil(Int, T / step))
		dt = T / pieces
		for _ in 1:pieces
			last, here = 0.0, moments
			for i in 1:K
				here = propagate_moments(error, here, path.speed, arc.curvature, (x[i] - last) * dt)
				last = x[i]
				f(w[i] * dt, propagate(pose, arc, path.speed * x[i] * dt), arc.curvature, here, t + x[i] * dt)
			end
			moments = propagate_moments(error, moments, path.speed, arc.curvature, dt)
			pose = propagate(pose, arc, path.speed * dt)
			t += dt
		end
	end
	return moments
end

# A compound shape is summed over its parts, which counts a move from one part to the next as an entry: never too low.
_shape_rate(rule, c, robot, shape) = pose_entry_rate(rule, c, robot, shape)
_shape_rate(rule, c, robot::CompoundShape, shape) = sum(p -> _shape_rate(rule, c, p, shape), robot.parts)
_shape_rate(rule, c, robot::CompoundShape, shape::CompoundShape) = sum(p -> _shape_rate(rule, c, p, shape), robot.parts)
_shape_rate(rule, c, robot, shape::CompoundShape) = sum(p -> _shape_rate(rule, c, robot, p), shape.parts)

# Rules without rounded corners of their own see a polygon around the shape. The radius of both shapes goes to the robot.
function pose_entry_rate(rule::AbstractHeadingRule, c::Encounter, robot::SimpleConvexSet, shape::SimpleConvexSet)
	A, B = _split_radius(robot, shape)
	return pose_entry_rate(rule, c, outer_polygon(A; corner_sides = 3), B)
end
"The same pair of shapes with all rounding on the robot: `(rounded robot, core of the obstacle)`."
function _split_radius(robot, shape)
	A, B = rounded(robot), rounded(shape)
	return RoundedPolygon(A.core, A.radius + B.radius), B.core
end
