# What every rule shares: the geometry of a pair of shapes, and the integral over the time along a path.

"""
	contact_geometry(rule, robot, shape)

All that a rule needs to know about a pair of shapes, computed once for a whole path. By default a polygon around the robot,
with the radius of both shapes, and the core of the obstacle. For compound shapes, a tuple with one entry for each pair of
their parts.
"""
contact_geometry(rule::AbstractHeadingRule, robot, shape) = map(((A, B),) -> contact_geometry(rule, A, B), _pairs(robot, shape))
function contact_geometry(::AbstractHeadingRule, robot::SimpleConvexSet, shape::SimpleConvexSet)
	A, B = _split_radius(robot, shape)
	return (; robot = outer_polygon(A; corner_sides = 3), shape = B)
end
_pairs(robot, shape) = Tuple((A, B) for A in parts(robot) for B in parts(shape))
"The same pair of shapes with all rounding on the robot: `(rounded robot, core of the obstacle)`."
function _split_radius(robot, shape)
	A, B = rounded(robot), rounded(shape)
	return RoundedPolygon(A.core, A.radius + B.radius), B.core
end

"""
	pose_entry_rate(rule, encounter, geometry)
	pose_entry_rate(rule, encounter, robot, shape)

Rate of entries into one obstacle at one time. Every rule has a method for its own `contact_geometry`. A compound shape is
summed over its parts, which counts a move from one part to the next as an entry: never too low.
"""
pose_entry_rate(rule::AbstractHeadingRule, c::Encounter, pairs::Tuple) = sum(g -> pose_entry_rate(rule, c, g), pairs)
pose_entry_rate(rule::AbstractHeadingRule, c::Encounter, robot, shape; kw...) = pose_entry_rate(rule, c, contact_geometry(rule, robot, shape); kw...)

"""
	pose_entry_count(rule, scene, path, moments; nodes = 6, step = 0.5) -> (count, moments)

Expected entries along an `ArcPath`, driven at constant speed by a robot with a `BicycleError`. The moments at the end of
the path are returned, so that the next edge can start from them.
"""
pose_entry_count(rule::AbstractHeadingRule, scene::Scene, path::ArcPath, moments::PoseMoments; t0 = 0.0, nodes::Val = Val(6), step = 0.5) =
	_count_along(rule, scene.robot.error, _targets(rule, scene), path, moments, nodes, step, t0)

"""
	pose_entry_counts(rule, scene, paths, moments; threaded = true, t0 = 0.0, nodes = Val(6), step = 0.5)

Score independent bicycle paths from a common time and initial belief. Share immutable
contact geometry and return (count, final moments) pairs in input order.
"""
function pose_entry_counts(rule::ContactLines, scene::Scene, paths::AbstractVector{<:ArcPath}, moments::PoseMoments;
	threaded = true, t0 = 0.0, nodes::Val = Val(6), step = 0.5)
	targets = _targets(rule, scene)
	score(path) = _count_along(rule, scene.robot.error, targets, path, moments, nodes, step, t0)
	return threaded && Threads.nthreads() > 1 && length(paths) > 1 ? tmap(score, paths) : map(score, paths)
end

"The obstacles with the geometry of their contacts."
_targets(rule, scene) = map(o -> (o, contact_geometry(rule, scene.robot.shape, o.shape)), scene.obstacles)

# A function of its own, so that the size of a polygon built at runtime is known throughout the walk.
function _count_along(rule, error, targets, path, moments, nodes, step, t0)
	return walk_path(error, path, moments, nodes, step) do pose, κ, here, t
		sum(targets) do (o, geometry)
			o.severity * pose_entry_rate(rule, Encounter(error, pose, path.speed, κ, here, o, t0 + t), geometry)
		end
	end
end

"Integral of `f(pose, curvature, moments, time)` over the time along the path, and the moments at its end."
function walk_path(f, error::BicycleError, path::ArcPath, moments, ::Val{K}, step) where {K}
	x, w = gauss_nodes(Val(K))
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
