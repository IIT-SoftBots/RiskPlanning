"""
	decompose_shape(shape, ball_radius, covariance, severity; dist_type=:gaussian)

Decomposes a deterministic shape into a collection of `UncertainObstacle`s by
volume-filling it with balls of the given radius. Each ball becomes an uncertain
obstacle sharing the same covariance and severity.

Dispatches on `AxisAlignedBox{N}` and `Ball{N}` for N ∈ {2, 3}.
"""
function decompose_shape(
	shape::AxisAlignedBox{N,T}, ball_radius::T,
	covariance::SMatrix{N,N,T}, severity::T;
	dist_type::Symbol = :gaussian
) where {N,T}
	spacing = 2 * ball_radius
	obstacles = UncertainObstacle{N,T}[]

	# Build grid ranges along each axis
	ranges = [range(shape.lo[d] + ball_radius, shape.hi[d] - ball_radius; step=spacing) for d in 1:N]
	# If the range is empty (box too small), place at least one ball at the center
	if any(isempty, ranges)
		center = (shape.lo + shape.hi) / 2
		push!(obstacles, UncertainObstacle(center, covariance, ball_radius, severity; dist_type=dist_type))
		return obstacles
	end

	for coords in Iterators.product(ranges...)
		center = SVector{N,T}(coords...)
		push!(obstacles, UncertainObstacle(center, covariance, ball_radius, severity; dist_type=dist_type))
	end
	return obstacles
end

function decompose_shape(
	shape::Ball{N,T}, ball_radius::T,
	covariance::SMatrix{N,N,T}, severity::T;
	dist_type::Symbol = :gaussian
) where {N,T}
	spacing = 2 * ball_radius
	obstacles = UncertainObstacle{N,T}[]

	# Grid over the bounding box, keep only points inside the ball
	lo = shape.c .- shape.r
	hi = shape.c .+ shape.r
	ranges = [range(lo[d] + ball_radius, hi[d] - ball_radius; step=spacing) for d in 1:N]

	if any(isempty, ranges)
		push!(obstacles, UncertainObstacle(shape.c, covariance, ball_radius, severity; dist_type=dist_type))
		return obstacles
	end

	for coords in Iterators.product(ranges...)
		center = SVector{N,T}(coords...)
		# Keep balls whose center falls inside the big ball (allowing them to
		# protrude slightly ensures full volume coverage)
		if norm(center - shape.c) <= shape.r + 1e-10
			push!(obstacles, UncertainObstacle(center, covariance, ball_radius, severity; dist_type=dist_type))
		end
	end

	# If nothing fit (ball too small for grid), place one at center
	if isempty(obstacles)
		push!(obstacles, UncertainObstacle(shape.c, covariance, ball_radius, severity; dist_type=dist_type))
	end
	return obstacles
end

"""
	decompose_composite(shapes, ball_radius, covariance, severity; dist_type=:gaussian, dedup_tol=1e-6)

Decomposes a composite shape (a vector of `SimpleConvexSet`s that form a single rigid body)
into uncertain obstacles by volume-filling each constituent shape and deduplicating
overlapping centers (e.g. at the corner where two arms of an L-shape meet).
"""
function decompose_composite(
	shapes::Vector{<:SimpleConvexSet}, ball_radius::T,
	covariance::SMatrix{N,N,T}, severity::T;
	dist_type::Symbol = :gaussian, dedup_tol::T = T(1e-6)
) where {N,T}
	all_obs = UncertainObstacle{N,T}[]
	for shape in shapes
		append!(all_obs, decompose_shape(shape, ball_radius, covariance, severity; dist_type=dist_type))
	end

	# Deduplicate centers that are within dedup_tol of each other
	if length(all_obs) <= 1
		return all_obs
	end

	unique_obs = UncertainObstacle{N,T}[all_obs[1]]
	for i in 2:length(all_obs)
		is_dup = false
		for j in eachindex(unique_obs)
			if norm(all_obs[i].mean - unique_obs[j].mean) < dedup_tol
				is_dup = true
				break
			end
		end
		if !is_dup
			push!(unique_obs, all_obs[i])
		end
	end
	return unique_obs
end


"""
	build_lshape_boxes(center, arm_length, arm_width, orientation) -> Vector{AxisAlignedBox{2,T}}

Builds two `AxisAlignedBox`es forming an L-shape centered around `center`.

- `:right` orientation produces a `]` shape (vertical bar on the right, horizontal arms going left)
- `:left` orientation produces a `[` shape (vertical bar on the left, horizontal arms going right)

The L-shape is oriented so that the vertical bar spans `arm_length` vertically,
and the horizontal arms extend `arm_length` from the bar, each with thickness `arm_width`.
"""
function build_lshape_boxes(
	center::SVector{2,T}, arm_length::T, arm_width::T,
	orientation::Symbol
) where {T}
	half_v = arm_length / 2  # half the vertical span
	half_w = arm_width / 2   # half the arm thickness

	if orientation == :right  # ] shape
		# Vertical bar on the right side
		vbar = AxisAlignedBox(
			SVector{2,T}(center[1] + arm_length - arm_width, center[2] - half_v),
			SVector{2,T}(center[1] + arm_length, center[2] + half_v)
		)
		# Top horizontal arm going left (stops where vbar starts)
		top_arm = AxisAlignedBox(
			SVector{2,T}(center[1], center[2] + half_v - arm_width),
			SVector{2,T}(center[1] + arm_length - arm_width, center[2] + half_v)
		)
		# Bottom horizontal arm going left (stops where vbar starts)
		bot_arm = AxisAlignedBox(
			SVector{2,T}(center[1], center[2] - half_v),
			SVector{2,T}(center[1] + arm_length - arm_width, center[2] - half_v + arm_width)
		)
		return AxisAlignedBox{2,T}[vbar, top_arm, bot_arm]

	elseif orientation == :left  # [ shape
		# Vertical bar on the left side
		vbar = AxisAlignedBox(
			SVector{2,T}(center[1] - arm_length, center[2] - half_v),
			SVector{2,T}(center[1] - arm_length + arm_width, center[2] + half_v)
		)
		# Top horizontal arm going right (starts where vbar ends)
		top_arm = AxisAlignedBox(
			SVector{2,T}(center[1] - arm_length + arm_width, center[2] + half_v - arm_width),
			SVector{2,T}(center[1], center[2] + half_v)
		)
		# Bottom horizontal arm going right (starts where vbar ends)
		bot_arm = AxisAlignedBox(
			SVector{2,T}(center[1] - arm_length + arm_width, center[2] - half_v),
			SVector{2,T}(center[1], center[2] - half_v + arm_width)
		)
		return AxisAlignedBox{2,T}[vbar, top_arm, bot_arm]
	else
		error("Unknown L-shape orientation: $orientation. Use :right or :left.")
	end
end

"""
	decorate_borders(problem; kwargs...) -> PlanningProblem

Takes a scenario with deterministic obstacles and places small uncertain obstacles
along their exposed borders, creating a probabilistic safety margin.

Only implemented for 2D scenarios. Exposed faces are those not occluded by another
deterministic obstacle or the workspace boundary.

# Keywords
- `spacing::Real = 0.3`: distance between decoration obstacle centers along each edge
- `ball_radius::Real = 0.1`: radius of each decorating uncertain obstacle
- `covariance_scale::Real = 0.05`: the isotropic covariance is `covariance_scale * I`
- `severity::Real = 1.0`: severity of decorating obstacles
- `dist_type::Symbol = :gaussian`: distribution type
"""
function decorate_borders(
	problem::PlanningProblem{N,T};
	spacing::Real = 0.2,
	ball_radius::Real = 0.01,
	covariance_scale::Real = 0.001,
	severity::Real = 1.0,
	dist_type::Symbol = :gaussian
) where {N,T}
	N > 2 && error("Border decoration is only implemented for 2D scenarios.")

	N2 = N^2
	C = (dist_type == :gaussian) ? GaussianContext{N,T,N2} : CauchyContext{N,T,N2}
	cov = SMatrix{N,N,T}(covariance_scale * I)
	r = T(ball_radius)
	sev = T(severity)
	sp = T(spacing)

	boxes = problem.checker.boxes
	balls = problem.checker.balls
	ws = problem.workspace

	decoration = UncertainObstacle{N,T}[]

	# Helper: check if a point is inside workspace and not inside any deterministic obstacle
	function is_exposed(pt::SVector{N,T})
		pt ∉ ws && return false
		for b in boxes
			pt ∈ b && return false
		end
		for b in balls
			pt ∈ b && return false
		end
		return true
	end

	# Decorate AxisAlignedBox edges
	for box in boxes
		# 4 edges in 2D, defined by (axis, side)
		for axis in 1:2
			for side in (:lo, :hi)
				# The coordinate of this face along the normal axis
				face_val = (side == :lo) ? box.lo[axis] : box.hi[axis]
				# Outward normal direction
				normal = zeros(SVector{N,T})
				offset = (side == :lo) ? -r : r
				normal = setindex(normal, offset, axis)

				# The tangent axis
				tang = (axis == 1) ? 2 : 1
				t_lo = box.lo[tang]
				t_hi = box.hi[tang]

				n_pts = max(1, round(Int, (t_hi - t_lo) / sp))
				for k in 0:n_pts
					t_val = t_lo + k * (t_hi - t_lo) / n_pts
					# Build the point on the face
					pt = if axis == 1
						SVector{N,T}(face_val, t_val)
					else
						SVector{N,T}(t_val, face_val)
					end
					# Test exposure: slightly outside the face
					test_pt = pt + normal
					if is_exposed(test_pt)
						push!(decoration, UncertainObstacle(pt, cov, r, sev; dist_type=dist_type))
					end
				end
			end
		end
	end

	# Decorate workspace walls (inward-facing)
	for axis in 1:2
		for side in (:lo, :hi)
			face_val = (side == :lo) ? ws.lo[axis] : ws.hi[axis]
			# Inward normal (opposite to outward)
			normal = zeros(SVector{N,T})
			offset = (side == :lo) ? r : -r
			normal = setindex(normal, offset, axis)

			tang = (axis == 1) ? 2 : 1
			t_lo = ws.lo[tang]
			t_hi = ws.hi[tang]

			n_pts = max(1, round(Int, (t_hi - t_lo) / sp))
			for k in 0:n_pts
				t_val = t_lo + k * (t_hi - t_lo) / n_pts
				pt = if axis == 1
					SVector{N,T}(face_val, t_val)
				else
					SVector{N,T}(t_val, face_val)
				end
				# Test point slightly inside the workspace
				test_pt = pt + normal
				if is_exposed(test_pt)
					push!(decoration, UncertainObstacle(pt, cov, r, sev; dist_type=dist_type))
				end
			end
		end
	end

	# Decorate Ball borders (circle in 2D)
	for ball in balls
		circumference = 2π * ball.r
		n_pts = max(4, round(Int, circumference / sp))
		for k in 0:(n_pts - 1)
			θ = 2π * k / n_pts
			dir = SVector{N,T}(cos(θ), sin(θ))
			pt = ball.c + ball.r * dir
			test_pt = ball.c + (ball.r + r) * dir
			if is_exposed(test_pt)
				push!(decoration, UncertainObstacle(pt, cov, r, sev; dist_type=dist_type))
			end
		end
	end

	# Keep the augmented scene's obstacle order.
	all_unc = UncertainObstacle{N,T}[uncertain_obstacles(problem.bvp.cost)...; decoration...]

	n_total = length(all_unc)

	# Rebuild the problem with augmented uncertain obstacles
	if n_total == 0
		return problem  # nothing to decorate
	end

	static_obst = SVector{n_total, UncertainObstacle{N,T,C}}(all_unc)

	max_step = T(problem.bvp.constraints.b)
	bvp = _decorated_steering(problem.bvp.cost, static_obst, max_step)

	return PlanningProblem(problem.start, problem.goal, ws, problem.checker, bvp)
end

_decorated_steering(cost, obstacles, max_step) = RDProbSteering(obstacles, max_step)
_decorated_steering(::RDRisk, obstacles, max_step) = RDRiskSteering(obstacles, max_step)
_decorated_steering(cost::RDProbHybrid, obstacles, max_step) = HybridSteering(obstacles, cost.λ, max_step)
