# Shortest forward paths of a bicycle.

# Dubins formulas use distances normalized by the minimum turning radius.
@inline function _dubins_angle(angle::T) where {T}
	wrapped = mod2pi(angle)
	return wrapped > T(2π) - T(1e-9) ? zero(T) : wrapped
end

# An infeasible candidate cannot win the length comparison.
@inline _infeasible_dubins_lengths(distance::T) where {T} = (T(Inf), zero(T), zero(T))

# Curve, straight, curve with both turns in the same direction.
@inline function _dubins_same_turn(geometry, direction)
	(; distance, start_heading, goal_heading, sin_start, cos_start, sin_goal, cos_goal, cos_difference) = geometry
	offset = distance + direction * (sin_start - sin_goal)
	line_squared = 2 + distance^2 - 2cos_difference + 2distance * (direction * (sin_start - sin_goal))
	line_squared >= 0 || return _infeasible_dubins_lengths(distance)
	heading = atan(direction * (cos_goal - cos_start), offset)
	return (
		_dubins_angle(direction * (heading - start_heading)),
		sqrt(line_squared),
		_dubins_angle(direction * (goal_heading - heading)),
	)
end

# Curve, straight, curve with turns in opposite directions.
@inline function _dubins_opposite_turn(geometry, direction)
	(; distance, start_heading, goal_heading, sin_start, cos_start, sin_goal, cos_goal, cos_difference) = geometry
	offset = distance + direction * (sin_start + sin_goal)
	line_squared = -2 + distance^2 + 2cos_difference + 2distance * (direction * (sin_start + sin_goal))
	line_squared >= 0 || return _infeasible_dubins_lengths(distance)
	line = sqrt(line_squared)
	heading = atan(-direction * (cos_start + cos_goal), offset) -
		atan(-oftype(distance, 2) * direction, line)
	return (
		_dubins_angle(direction * (heading - start_heading)),
		line,
		_dubins_angle(direction * (heading - goal_heading)),
	)
end

# Three alternating curves. The cosine test rules out an unreachable middle turn.
@inline function _dubins_three_turns(geometry, direction)
	(; distance, start_heading, goal_heading, sin_start, cos_start, sin_goal, cos_goal, cos_difference) = geometry
	turn_offset = direction * (sin_goal - sin_start)
	middle_cosine = (6 - distance^2 + 2cos_difference + 2distance * turn_offset) / 8
	abs(middle_cosine) <= 1 || return _infeasible_dubins_lengths(distance)
	middle = _dubins_angle(oftype(distance, 2π) - acos(middle_cosine))
	first = _dubins_angle(-direction * start_heading -
		atan(cos_start - cos_goal, distance - turn_offset) + middle / 2)
	last = _dubins_angle(direction * (goal_heading - start_heading) - first + middle)
	return (first, middle, last)
end

"""
	steer(dynamics::BicycleDynamics, x0, xf) -> Vector{ArcSegment}

Shortest forward path between two poses with bounded curvature (Dubins): at most three pieces, each a straight line or
an arc of minimal radius. The steering angle jumps between pieces. For a cost that depends on the risk use `biarc`: chains
of Dubins paths overestimate the risk of a gentle turn, however dense the poses are.
"""
function steer(d::BicycleDynamics{T}, x0::SVector{3,T}, xf::SVector{3,T}) where {T}
	radius = min_turning_radius(d)
	dx, dy = xf[1] - x0[1], xf[2] - x0[2]
	distance = hypot(dx, dy) / radius
	bearing = atan(dy, dx)
	start_heading = _dubins_angle(x0[3] - bearing)
	goal_heading = _dubins_angle(xf[3] - bearing)
	sin_start, cos_start = sincos(start_heading)
	sin_goal, cos_goal = sincos(goal_heading)
	geometry = (; distance, start_heading, goal_heading, sin_start, cos_start,
		sin_goal, cos_goal, cos_difference = cos(start_heading - goal_heading))

	candidates = (
		(_dubins_same_turn(geometry, 1), (1, 0, 1)),
		(_dubins_same_turn(geometry, -1), (-1, 0, -1)),
		(_dubins_opposite_turn(geometry, 1), (1, 0, -1)),
		(_dubins_opposite_turn(geometry, -1), (-1, 0, 1)),
		(_dubins_three_turns(geometry, -1), (-1, 1, -1)),
		(_dubins_three_turns(geometry, 1), (1, -1, 1)),
	)
	best_length = T(Inf)
	best_lengths = (zero(T), zero(T), zero(T))
	best_turns = (0, 0, 0)
	for (lengths, turns) in candidates
		total = sum(lengths)
		if total < best_length
			best_length = total
			best_lengths = lengths
			best_turns = turns
		end
	end

	minimum_length = T(1e-9)
	path = Vector{ArcSegment{T}}(undef, count(length -> length > minimum_length, best_lengths))
	segment = 0
	for i in 1:3
		best_lengths[i] > minimum_length || continue
		segment += 1
		path[segment] = ArcSegment(T(best_turns[i]) / radius, best_lengths[i] * radius)
	end
	return path
end
