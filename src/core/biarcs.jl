# Gentle forward connections of a bicycle: two arcs that share a tangent where they meet.
#
# Why not Dubins. A Dubins path is the shortest one, and it always turns at full steering. A gentle turn of curvature κ is
# then driven as short pieces at ±κmax and straight pieces in between. With denser samples the positions converge to the
# gentle turn, but the steering goes on switching. That does not matter for the length. It matters for the risk: an error
# of the steering angle turns the robot at the rate v (1 + (κ L)²) / L (`turn_rates`), and the average of κ² over the
# switching is |κ| κmax, not κ². So the risk of a chain of Dubins paths converges to a wrong value, which is too high,
# however dense the samples are. On an arc at half the largest curvature the expected entries came out about 60% too high
# (scripts/entry_count/steering.jl). A biarc follows the gentle turn itself: its curvature converges too, it consists of
# `ArcSegment`s, so the entry counts take it as it is, and it has a closed form.
#
# Limits. The robot only drives forward (no cusps as in Reeds-Shepp paths), and the steering angle still jumps where two
# arcs meet, by less and less as the poses get closer. Clothoids would remove the jumps, but their curvature varies along
# the path, which the counts do not support yet.

"""
	biarc(dynamics::BicycleDynamics, x0, xf) -> Vector{ArcSegment} or nothing

Forward path of two arcs from the pose `x0` to the pose `xf`, with the same tangent where they meet. Of the family of
such paths it is the one whose control polygon has equal first and last sides. Returns `nothing` if it needs more
curvature than the steering allows, or if one of the arcs turns by more than half a circle, which is a detour.
"""
function biarc(d::BicycleDynamics{T}, x0::SVector{3, T}, xf::SVector{3, T}) where {T}
	t0, t1 = SVector(cos(x0[3]), sin(x0[3])), SVector(cos(xf[3]), sin(xf[3]))
	chord = SVector(xf[1] - x0[1], xf[2] - x0[2])
	squared = dot(chord, chord)
	squared > 0 || return dot(t0, t1) >= 1 - 4eps(T) ? ArcSegment{T}[] : nothing
	# the arcs meet at `x0 + leg * t0 + (half of the middle side)`, where `leg` solves
	# opening * leg² + 2 ahead * leg = squared: the middle side is as long as the two legs together
	ahead, opening = dot(chord, t0 + t1), 2 * (1 - dot(t0, t1))
	root = sqrt(ahead^2 + opening * squared)
	# two forms of the positive solution, each without cancellation for one sign of `ahead`
	leg = ahead > 0 ? squared / (ahead + root) : (root - ahead) / opening
	isfinite(leg) || return nothing
	first_chord = (chord + leg * (t0 - t1)) / 2
	first_arc, last_arc = _arc_from(t0, first_chord), _arc_to(t1, chord - first_chord)
	limit = (1 + 8eps(T)) / min_turning_radius(d)
	for arc in (first_arc, last_arc)
		abs(arc.curvature) <= limit && abs(arc.curvature) * arc.length <= T(π) + sqrt(eps(T)) || return nothing
	end
	return [arc for arc in (first_arc, last_arc) if arc.length > 0]
end

"Arc that starts along the unit vector `t` and has the chord `w`. It turns by twice the angle from `t` to `w`."
function _arc_from(t::SVector{2, T}, w::SVector{2, T}) where {T}
	side, ahead = t[1] * w[2] - t[2] * w[1], dot(t, w)
	len = norm(w)
	half_turn = atan(side, ahead)
	# length of the arc over its chord: half_turn / sin(half_turn)
	stretch = abs(half_turn) < T(1e-4) ? 1 + half_turn^2 / 6 : abs(half_turn) * len / abs(side)
	return len == 0 ? ArcSegment(zero(T), zero(T)) : ArcSegment(2side / len^2, len * stretch)
end
"Arc that ends along the unit vector `t` and has the chord `w`: the one that starts there, driven backwards."
function _arc_to(t, w)
	arc = _arc_from(-t, -w)
	return ArcSegment(-arc.curvature, arc.length)
end
