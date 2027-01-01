# Nominal paths: arcs driven at constant speed, or points reached at given times.

"""
	ArcSegment(curvature, length)

Piece of a path with constant curvature, positive to the left.
"""
struct ArcSegment{T}
	curvature::T
	length::T
end
propagate(x::SVector{3}, a::ArcSegment, s = a.length) = pose_compose(x, SVector(s, zero(s), a.curvature * s))
path_length(path) = sum(a -> a.length, path; init = 0.0)

"Shorten a path of arcs to length `s`."
function truncate_path(path, s)
	out = empty(path)
	for a in path
		s <= 0 && break
		push!(out, ArcSegment(a.curvature, min(a.length, s)))
		s -= a.length
	end
	return out
end

"Pose at the end of a path of arcs that starts at `x`."
end_pose(x::SVector{3}, path) = foldl((p, a) -> propagate(p, a), path; init = x)

"""
	ArcPath(start, speeds, arcs)
	ArcPath(start, speed, arcs)

Path of a bicycle: pieces of constant curvature from the pose `start`, each driven at its own constant speed, or all at the
same one.
"""
struct ArcPath{T}
	start::SVector{3, T}
	speeds::Vector{T}
	arcs::Vector{ArcSegment{T}}
	function ArcPath(start::SVector{3, T}, speeds::AbstractVector, arcs::Vector{ArcSegment{T}}) where {T}
		length(speeds) == length(arcs) || throw(ArgumentError("a path needs one speed for each arc"))
		all(>(0), speeds) || throw(ArgumentError("the speeds of a path must be positive"))
		return new{T}(start, speeds, arcs)
	end
end
ArcPath(start::SVector{3}, speed::Real, arcs) = ArcPath(start, fill(speed, length(arcs)), arcs)
duration(p::ArcPath) = sum(((a, v),) -> a.length / v, zip(p.arcs, p.speeds); init = 0.0)

"Planned pose, speed and curvature of a path at time `t`."
function state_at(p::ArcPath, t)
	pose = p.start
	for (k, (arc, v)) in enumerate(zip(p.arcs, p.speeds))
		T = arc.length / v
		(t <= T || k == length(p.arcs)) && return propagate(pose, arc, v * t), v, arc.curvature
		pose, t = propagate(pose, arc), t - T
	end
	throw(ArgumentError("the path has no arcs"))
end

"""
	TimedPath(times, points)

Path of a point that moves on straight lines and reaches `points[i]` at `times[i]`.
"""
struct TimedPath{N, T}
	times::Vector{T}
	points::Vector{SVector{N, T}}
end
"Path of a planner in space-time, from its states `(x, y, t)`."
space_time_path(states::AbstractVector{SVector{3, T}}) where {T} = TimedPath([x[3] for x in states], [SVector(x[1], x[2]) for x in states])
"Path through points at speed one, for errors that do not depend on the time."
function unit_speed_path(points::AbstractVector{SVector{N, T}}) where {N, T}
	times = accumulate(+, [i == 1 ? zero(T) : norm(points[i] - points[i - 1]) for i in eachindex(points)])
	return TimedPath(times, collect(points))
end
