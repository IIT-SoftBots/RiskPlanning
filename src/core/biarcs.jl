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
	biarc(dynamics::BicycleDynamics, x0, xf; any_split = false) -> Vector{ArcSegment} or nothing

Forward path of two arcs from the pose `x0` to the pose `xf`, with the same tangent where they meet. Of the family of
such paths it is the one whose control polygon has equal first and last sides. Returns `nothing` if it needs more
curvature than the steering allows, or if one of the arcs turns by more than half a circle, which is a detour.

With `any_split = true` the other members of the family are tried in that case, and the one with the gentlest sharpest arc is
taken if the steering allows it. The equal sides give nearly the least `∫ κ² ds`, which drives the risk, so they come first.
But the limit is on the sharpest arc, and a different split connects more poses: of random poses within 3 m, 10 % in place of
7 %. A graph with few possible parents needs them.
"""
function biarc(d::BicycleDynamics{T}, x0::SVector{3, T}, xf::SVector{3, T}; any_split = false) where {T}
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
	arcs = (_arc_from(t0, first_chord), _arc_to(t1, chord - first_chord))
	limit = (1 + 8eps(T)) / min_turning_radius(d)
	if !_drivable(arcs, limit) && any_split
		arcs = argmin(_sharpest, map(k -> _split_arcs(t0, t1, chord, leg * T(2)^(k / 2)), ntuple(k -> k - 7, Val(13))))
	end
	return _drivable(arcs, limit) ? [arc for arc in arcs if arc.length > 0] : nothing
end

_sharpest(arcs) = max(abs(arcs[1].curvature), abs(arcs[2].curvature))
_drivable(arcs, limit) = all(arc -> abs(arc.curvature) <= limit && abs(arc.curvature) * arc.length <= oftype(limit, π) + sqrt(eps(limit)), arcs)
"""
The member of the family whose control polygon has the first side `leg`. The last side `l` follows from the middle side being
as long as the two together: `|chord - leg t0 - l t1| = leg + l`. Infinitely sharp if there is no such `l`.
"""
function _split_arcs(t0::SVector{2, T}, t1, chord, leg) where {T}
	last_leg = (dot(chord, chord) / 2 - leg * dot(chord, t0)) / (dot(chord, t1) + leg * (1 - dot(t0, t1)))
	0 < last_leg < Inf || return (ArcSegment(T(Inf), zero(T)), ArcSegment(T(Inf), zero(T)))
	first_chord = leg * t0 + leg / (leg + last_leg) * (chord - leg * t0 - last_leg * t1)
	return _arc_from(t0, first_chord), _arc_to(t1, chord - first_chord)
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

"""
	arc_line_arc(dynamics::BicycleDynamics, x0, xf; radii = (4, 2.5, 1.6, 1), detour = 1.5) -> Vector{ArcSegment} or nothing

Two arcs with a straight piece between them. The `radii` are tried in this order, in multiples
of the smallest turning radius, so the turns are as gentle as they can be: a Dubins path always turns at full steering, which
makes its risk too high. Nothing if an arc would turn by more than half a circle, or if the path is longer than `detour`
times the distance.
"""
function arc_line_arc(d::BicycleDynamics{T}, x0::SVector{3, T}, xf::SVector{3, T}; radii = (4.0, 2.5, 1.6, 1.0), detour = 1.5) where {T}
	distance = hypot(xf[1] - x0[1], xf[2] - x0[2])
	for r in radii
		# the same vehicle with less steering: its shortest path has turns of this radius
		arcs = steer(BicycleDynamics(d.wheelbase, T(atan(tan(d.max_steer) / r))), x0, xf)
		path_length(arcs) <= detour * distance && all(a -> abs(a.curvature) * a.length <= T(π) + sqrt(eps(T)), arcs) && return arcs
	end
	return nothing
end
