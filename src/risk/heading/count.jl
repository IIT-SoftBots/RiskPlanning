# Integral over the time along a path.

"""
	pose_entry_count(rule, scene, path, moments; nodes = 6, step = 0.5) -> (count, moments)

Expected entries along an `ArcPath`, driven at constant speed by a robot with a `BicycleError`. The moments at the end of
the path are returned, so that the next edge can start from them.
"""
function pose_entry_count(rule::AbstractHeadingRule, scene::Scene, path::ArcPath, moments::PoseMoments; t0 = 0.0, nodes::Val = Val(6), step = 0.5)
	targets = _targets(rule, scene)
	return _count_targets(rule, scene.robot.error, targets, path, moments, nodes, step, t0)
end

function _targets(rule, scene)
	return map(scene.obstacles) do o
		(o, _prepare(rule, scene.robot.shape, o.shape))
	end
end

"""
	pose_entry_counts(rule::ContactLines, scene, paths, moments; threaded = true, t0 = 0.0, nodes = Val(6), step = 0.5)

Score independent bicycle paths from a common time and initial belief. Share immutable
contact geometry and return (count, final moments) pairs in input order.
"""
function pose_entry_counts(rule::ContactLines, scene::Scene, paths::AbstractVector{<:ArcPath}, moments::PoseMoments;
	threaded = true, t0 = 0.0, nodes::Val = Val(6), step = 0.5)
	targets = _targets(rule, scene)
	score(path) = _count_targets(rule, scene.robot.error, targets, path, moments, nodes, step, t0)
	return threaded && Threads.nthreads() > 1 && length(paths) > 1 ? tmap(score, paths) : map(score, paths)
end

# Keep the size of a polygon built at runtime concrete throughout the time walk.
function _count_targets(rule, error, targets, path, moments, nodes, step, t0)
	return _walk(error, path, moments, nodes, step) do pose, κ, here, t
		sum(targets) do (o, geometry)
			c = Encounter(error, pose, path.speed, κ, here, o, t0 + t)
			o.severity * _prepared_rate(rule, c, geometry)
		end
	end
end

_prepare(rule, robot, shape) = (robot, shape)
_prepared_rate(rule, c, geometry) = _shape_rate(rule, c, geometry...)

"Integral of `f(pose, curvature, moments, time)` over the time along the path, and the moments at its end."
function _walk(f, error::BicycleError, path::ArcPath, moments, ::Val{K}, step) where {K}
	x, w = _nodes(Val(K))
	t, pose, total = 0.0, path.start, 0.0
	for arc in path.arcs
		T = arc.length / path.speed
		pieces = max(1, ceil(Int, T / step))
		dt = T / pieces
		for _ in 1:pieces
			last, here = 0.0, moments
			for i in 1:K
				here = propagate_moments(error, here, path.speed, arc.curvature, (x[i] - last) * dt)
				last = x[i]
				total += w[i] * dt * f(propagate(pose, arc, path.speed * x[i] * dt), arc.curvature, here, t + x[i] * dt)
			end
			moments = propagate_moments(error, moments, path.speed, arc.curvature, dt)
			pose = propagate(pose, arc, path.speed * dt)
			t += dt
		end
	end
	return total, moments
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
