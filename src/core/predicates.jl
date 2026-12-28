# Do two shapes overlap, and does a point that moves along a segment touch a shape?

function Base.in(x::SVector{2}, S::ConvexPolygon{M}) where {M}
	M < 3 && return _distance_squared(x, S) <= 0
	for i in 1:M
		a, b = edge(S, i)
		cross2(b - a, x - a) < 0 && return false
	end
	return true
end
Base.in(x::SVector{2}, S::RoundedPolygon) = _distance_squared(x, S.core) <= S.radius^2

@inline function _segment_distance_squared(x, a, b)
	e = b - a
	l2 = dot(e, e)
	d = l2 > 0 ? x - a - clamp(dot(x - a, e) / l2, 0, 1) * e : x - a
	return dot(d, d)
end
"Squared distance of a point to a polygon, zero inside."
@inline function _distance_squared(x, S::ConvexPolygon{M}) where {M}
	best = oftype(x[1], Inf)
	inside = M > 2
	for i in 1:M
		a, b = edge(S, i)
		inside &= cross2(b - a, x - a) >= 0
		best = min(best, _segment_distance_squared(x, a, b))
	end
	return inside ? zero(best) : best
end
@inline _segments_cross(a, b, p, q) =
	cross2(b - a, p - a) * cross2(b - a, q - a) < 0 && cross2(q - p, a - p) * cross2(q - p, b - p) < 0
"Squared distance of the segment `p -> q` to a polygon."
@inline function _distance_squared(p, q, S::ConvexPolygon{M}) where {M}
	best = min(_distance_squared(p, S), _distance_squared(q, S))
	for i in 1:M
		a, b = edge(S, i)
		_segments_cross(a, b, p, q) && return zero(best)
		best = min(best, _segment_distance_squared(a, p, q))
	end
	return best
end

"Outer normals of all sides. A point has none."
side_normals(S::ConvexPolygon{M, T}) where {M, T} = M == 1 ? SVector{0, SVector{2, T}}() : SVector{M}(ntuple(M) do i
	a, b = edge(S, i)
	outer_normal(b - a)
end)

"""
	overlap(A, B, z, r = 0; normals_A, normals_B)

Do two convex polygons come within `r` of each other when the second one is moved by `z`? Separating axes, and the
distance from corner to corner if `r > 0`.
"""
function overlap(A::ConvexPolygon, B::ConvexPolygon, z, r = 0.0; normals_A = side_normals(A), normals_B = side_normals(B))
	for n in normals_A
		dot(z, n) > reach(A, n) + reach(B, -n) + r && return false
	end
	for m in normals_B
		-dot(z, m) > reach(A, -m) + reach(B, m) + r && return false
	end
	return r <= 0 || _near(A, B, z, r)
end
"Are two polygons, not separated by their sides, within `r` of each other? If they are apart, a corner is nearest."
function _near(A::ConvexPolygon{M}, B::ConvexPolygon{N}, z, r) where {M, N}
	for a in A.vertices
		_distance_squared(a - z, B) <= r^2 && return true
	end
	for b in B.vertices
		_distance_squared(b + z, A) <= r^2 && return true
	end
	for i in 1:M, j in 1:N
		(p, q) = edge(B, j)
		_segments_cross(edge(A, i)..., p + z, q + z) && return true
	end
	return false
end

"""
	sweep_intersecting(shape, x0, xf) -> Bool

Does a point that moves from `x0` to `xf` along a straight line touch the shape?
"""
sweep_intersecting(S::ConvexPolygon, x0::SVector{2}, xf::SVector{2}) = _distance_squared(x0, xf, S) <= 0
sweep_intersecting(S::RoundedPolygon, x0::SVector{2}, xf::SVector{2}) = _distance_squared(x0, xf, S.core) <= S.radius^2
sweep_intersecting(S::CompoundShape, x0::SVector, xf::SVector) = any(p -> sweep_intersecting(p, x0, xf), S.parts)

function sweep_intersecting(B::Ball, x0::S, xf::S) where {S <: AbstractVector{<:Number}}
    x0 in B && return true
    xf in B && return true
    d = xf - x0
    oc = x0 - B.c
    a = dot(d, d)
    b = 2 * dot(oc, d)
    c = dot(oc, oc) - B.r^2
    discriminant = b^2 - 4*a*c
    if discriminant < 0
        return false # No real intersection
    end
    # Check if intersection lies on the segment [0, 1]
    sqrt_d = sqrt(discriminant)
    t1 = (-b - sqrt_d) / (2a)
    t2 = (-b + sqrt_d) / (2a)
    return (0 <= t1 <= 1) || (0 <= t2 <= 1)
end

function sweep_intersecting(B::AxisAlignedBox{N,T}, x0::S, xf::S) where {N,T,S <: AbstractVector{T}}
    d = xf - x0
    t_near = T(0.0)
    t_far = T(1.0)

    for i in 1:N
        # If the ray is parallel to the slab
        if abs(d[i]) < 1e-9
            # If the start point is not inside the slab, it's a miss
            if x0[i] < B.lo[i] || x0[i] > B.hi[i]
                return false
            end
            # Otherwise, this slab doesn't constrain the intersection
        else
            # Calculate intersection times with the slab planes
            t1 = (B.lo[i] - x0[i]) / d[i]
            t2 = (B.hi[i] - x0[i]) / d[i]

            # Ensure t1 is the entrance time and t2 is the exit time
            if t1 > t2
                t1, t2 = t2, t1
            end

            # Update the overall intersection interval
            t_near = max(t_near, t1)
            t_far = min(t_far, t2)

            # If the interval is invalid, there's no collision
            if t_near > t_far
                return false
            end
        end
    end

    # If the intersection interval is valid, a collision occurs.
    return true
end

# --- Boxes and balls in any dimension ---

"""
    intersects(ball::Ball, box::AxisAlignedBox) -> Bool

Checks if a sphere and an axis-aligned box overlap.
"""
function intersects(ball::Ball{N,T}, box::AxisAlignedBox{N,T}) where {N,T}
    # Find the squared distance from the sphere's center to the closest point in the box
    dist_squared = T(0)
    for i in 1:N
        # Find the closest coordinate on the box's axis i
        box_coord = max(box.lo[i], min(ball.c[i], box.hi[i]))
        dist_squared += (ball.c[i] - box_coord)^2
    end
    return dist_squared <= ball.r^2
end
intersects(box::AxisAlignedBox, ball::Ball) = intersects(ball, box)

"""
    intersects(b1::AxisAlignedBox, b2::AxisAlignedBox) -> Bool
"""
function intersects(b1::AxisAlignedBox{N,T}, b2::AxisAlignedBox{N,T}) where {N,T}
    # For each axis, check if the boxes are separated. If they are on any axis, no overlap.
    for i in 1:N
        if b1.hi[i] < b2.lo[i] || b1.lo[i] > b2.hi[i]
            return false
        end
    end
    return true # No separating axis found, so they overlap.
end

"""
    intersects(b1::Ball, b2::Ball) -> Bool
"""
intersects(b1::Ball, b2::Ball) = norm(b1.c - b2.c) <= b1.r + b2.r
