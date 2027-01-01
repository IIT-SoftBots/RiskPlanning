# Planar shapes. Robots and obstacles are described in their own frame, around a reference point.

"""
	ConvexPolygon(vertices)

Convex polygon with vertices in counterclockwise order. One vertex is a point, two are a segment.
"""
struct ConvexPolygon{M, T} <: SimpleConvexSet
	vertices::SVector{M, SVector{2, T}}
end
ConvexPolygon(v::AbstractVector{SVector{2, T}}) where {T} = ConvexPolygon(SVector{length(v), SVector{2, T}}(v))
dimension(::ConvexPolygon) = 2

"""
	RoundedPolygon(core, radius)

All points within `radius` of a convex polygon. This one shape covers disks (the core is a point), capsules (a segment)
and boxes with a safety margin, and it is closed: the collision set of two rounded polygons is a rounded polygon.
"""
struct RoundedPolygon{M, T} <: SimpleConvexSet
	core::ConvexPolygon{M, T}
	radius::T
end
dimension(::RoundedPolygon) = 2

"""
	CompoundShape(parts)

Union of convex shapes that move together, for instance an L-shaped desk.
"""
struct CompoundShape{P <: Tuple}
	parts::P
end
CompoundShape(parts::AbstractVector) = CompoundShape(Tuple(parts))
dimension(S::CompoundShape) = dimension(first(S.parts))
"The convex parts of a shape, as a tuple: one for a shape that is convex itself."
parts(S::CompoundShape) = S.parts
parts(S) = (S,)
Base.in(x::SVector, S::CompoundShape) = any(p -> x in p, S.parts)

"Rectangle of size `a` x `b` centred at the origin, rotated by `θ`."
function box_polygon(a::T, b::T, θ::T = zero(T)) where {T}
	s, c = sincos(θ)
	R = SMatrix{2, 2, T}(c, s, -s, c)
	return ConvexPolygon(SVector{4}(R * SVector(a, b) / 2, R * SVector(-a, b) / 2, R * SVector(-a, -b) / 2, R * SVector(a, -b) / 2))
end

"Regular polygon with `M` vertices on a circle of radius `r`, one side facing the x axis. It lies inside the disk."
regular_polygon(::Val{M}, r::T) where {M, T} =
	ConvexPolygon(SVector{M}(ntuple(i -> r * SVector(cospi((2i - 1) / M), sinpi((2i - 1) / M)), M)))

"Polygon with one vertex."
point_polygon(c::SVector{2, T}) where {T} = ConvexPolygon(SVector{1, SVector{2, T}}((c,)))
"Disk of radius `r` around the reference point."
disk(r::T) where {T} = RoundedPolygon(point_polygon(zero(SVector{2, T})), r)
"Segment from `p` to `q`, thickened by `r`."
capsule(p::SVector{2, T}, q::SVector{2, T}, r::T) where {T} = RoundedPolygon(ConvexPolygon(SVector(p, q)), r)

"Shape moved by `v`, for instance to draw a car around its rear axle."
translate(S::ConvexPolygon, v) = ConvexPolygon(map(x -> x + v, S.vertices))
translate(S::RoundedPolygon, v) = RoundedPolygon(translate(S.core, v), S.radius)
translate(S::CompoundShape, v) = CompoundShape(map(p -> translate(p, v), S.parts))
translate(S::AxisAlignedBox, v) = AxisAlignedBox(S.lo + v, S.hi + v)
translate(S::Ball, v) = Ball(S.c + v, S.r)

"Shape as a rounded polygon, `(core, radius)`."
rounded(S::ConvexPolygon{M, T}) where {M, T} = RoundedPolygon(S, zero(T))
rounded(S::RoundedPolygon) = S
rounded(S::Ball{2}) = RoundedPolygon(point_polygon(S.c), S.r)
rounded(S::AxisAlignedBox{2}) = rounded(ConvexPolygon(SVector(S.hi, SVector(S.lo[1], S.hi[2]), S.lo, SVector(S.hi[1], S.lo[2]))))

# --- Sides and corners ---

cross2(a, b) = a[1] * b[2] - a[2] * b[1]
edge(S::ConvexPolygon{M}, i) where {M} = (S.vertices[i], S.vertices[mod1(i + 1, M)])
"Outer normal of an edge direction, for counterclockwise polygons."
outer_normal(e) = SVector(e[2], -e[1]) / norm(e)

"Vertex of the polygon that lies farthest along `n`."
@inline function support(S::ConvexPolygon, n)
	best, k = -Inf, 1
	for i in eachindex(S.vertices)
		d = dot(S.vertices[i], n)
		d > best && ((best, k) = (d, i))
	end
	return S.vertices[k]
end
"Largest extent of the shape along `n`."
@inline function reach(S::ConvexPolygon, n)
	h = -Inf
	for v in S.vertices
		h = max(h, v[1] * n[1] + v[2] * n[2])
	end
	return h
end
"Radius of the smallest disk around the reference point that holds the shape."
bounding_radius(S::ConvexPolygon) = maximum(norm, S.vertices)
bounding_radius(S::RoundedPolygon) = bounding_radius(S.core) + S.radius
bounding_radius(S::CompoundShape) = maximum(bounding_radius, S.parts)
bounding_radius(S::Ball) = norm(S.c) + S.r
bounding_radius(S::AxisAlignedBox) = norm(max.(abs.(S.lo), abs.(S.hi)))

"""
	outer_polygon(shape; corner_sides = 2)

Smallest polygon around a rounded polygon that keeps its sides and cuts each rounded corner with `corner_sides` tangents.
Counts for the larger polygon still bound the collision probability of the shape.
"""
outer_polygon(S::ConvexPolygon; corner_sides = 2) = S
function outer_polygon(S::RoundedPolygon{M, T}; corner_sides::Int = 2) where {M, T}
	S.radius > 0 || return S.core
	points = SVector{2, T}[]
	for i in 1:M
		first_angle, turn = corner_cone(S.core, i)
		n = M == 1 ? max(4, 4corner_sides) : corner_sides + 1
		step = turn / n
		# neighbouring tangents, `step` apart, meet on the bisector
		for k in 1:n
			s, c = sincos(first_angle + (k - T(0.5)) * step)
			push!(points, S.core.vertices[i] + S.radius / cos(step / 2) * SVector(c, s))
		end
	end
	return ConvexPolygon(points)
end

"Directions in which corner `i` is the farthest point: first angle and opening."
function corner_cone(S::ConvexPolygon{M, T}, i) where {M, T}
	M == 1 && return zero(T), T(2π)
	a, b = edge(S, mod1(i - 1, M)), edge(S, i)
	n, m = outer_normal(a[2] - a[1]), outer_normal(b[2] - b[1])
	turn = atan(cross2(n, m), dot(n, m))
	return atan(n[2], n[1]), turn < 0 || M == 2 ? mod2pi(turn) : turn
end

# --- Collision sets ---

"Convex hull (counterclockwise, no collinear points) by the monotone chain."
function _convex_hull!(hull, points)
	sort!(points; by = x -> (x[1], x[2]), alg = QuickSort)
	empty!(hull)
	for order in (points, Iterators.reverse(points))
		first = length(hull) + 1
		for x in order
			while length(hull) > first && cross2(hull[end] - hull[end - 1], x - hull[end]) <= 1e-12
				pop!(hull)
			end
			push!(hull, x)
		end
		pop!(hull) # the other chain starts here
	end
	return hull
end

"Corners of `{a - b}` for two polygons, counterclockwise, written into `hull`; `points` is a buffer."
function difference_hull!(hull, points, A, B)
	empty!(points)
	for a in A.vertices, b in B.vertices
		push!(points, a - b)
	end
	return _convex_hull!(hull, points)
end

"""
	minkowski_difference(robot, obstacle)

Collision set `{a - b}` of a robot that does not turn: they touch when the obstacle, seen from the robot, lies in it.
"""
function minkowski_difference(A::ConvexPolygon{M}, B::ConvexPolygon{N}) where {M, N}
	M == 1 && return ConvexPolygon(map(b -> A.vertices[1] - b, B.vertices))
	N == 1 && return translate(A, -B.vertices[1])
	points = sizehint!(Vector{eltype(A.vertices)}(), M * N)
	return ConvexPolygon(difference_hull!(empty(points), points, A, B))
end
minkowski_difference(A::RoundedPolygon, B::RoundedPolygon) = RoundedPolygon(minkowski_difference(A.core, B.core), A.radius + B.radius)
minkowski_difference(A::SimpleConvexSet, B::SimpleConvexSet) = minkowski_difference(rounded(A), rounded(B))
minkowski_difference(A::CompoundShape, B::CompoundShape) = CompoundShape(Tuple(minkowski_difference(a, b) for a in A.parts for b in B.parts))
minkowski_difference(A::CompoundShape, B::SimpleConvexSet) = minkowski_difference(A, CompoundShape((B,)))
minkowski_difference(A::SimpleConvexSet, B::CompoundShape) = minkowski_difference(CompoundShape((A,)), B)
# any dimension: a robot that is a ball, of radius zero for a point
minkowski_difference(A::Ball{N}, B::Ball{N}) where {N} = Ball(A.c - B.c, A.r + B.r)
minkowski_difference(A::Ball{3, T}, B::AxisAlignedBox{3, T}) where {T} =
	iszero(A.r) ? AxisAlignedBox(A.c - B.hi, A.c - B.lo) : error("A ball against a 3D box has a rounded collision set, which is not implemented.")
