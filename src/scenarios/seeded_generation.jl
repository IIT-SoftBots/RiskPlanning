_shape_inside_workspace(shape::Ball, workspace::AxisAlignedBox) =
	all(workspace.lo .<= shape.c .- shape.r) && all(shape.c .+ shape.r .<= workspace.hi)
_shape_inside_workspace(shape::AxisAlignedBox, workspace::AxisAlignedBox) =
	all(workspace.lo .<= shape.lo) && all(shape.hi .<= workspace.hi)

function _sample_box(rng::AbstractRNG, workspace::AxisAlignedBox{2,T}, size_range) where {T}
	size = SVector{2,T}(
		rand(rng) * (size_range[2] - size_range[1]) + size_range[1],
		rand(rng) * (size_range[2] - size_range[1]) + size_range[1],
	)
	half_size = size / 2
	center = workspace.lo + half_size + SVector{2,T}(rand(rng), rand(rng)) .* (workspace.hi - workspace.lo - size)
	return AxisAlignedBox(center - half_size, center + half_size)
end

function _sample_disk(rng::AbstractRNG, workspace::AxisAlignedBox{2,T}, radius_range) where {T}
	radius = T(rand(rng) * (radius_range[2] - radius_range[1]) + radius_range[1])
	center = workspace.lo .+ radius .+ SVector{2,T}(rand(rng), rand(rng)) .* (workspace.hi - workspace.lo .- 2radius)
	return Ball(center, radius)
end

function _sample_disk_with_radius(rng::AbstractRNG, workspace::AxisAlignedBox{2,T}, radius::T) where {T}
	center = workspace.lo .+ radius .+ SVector{2,T}(rand(rng), rand(rng)) .* (workspace.hi - workspace.lo .- 2radius)
	return Ball(center, radius)
end

function _sample_covariance(rng::AbstractRNG, ::Type{T}, std_range) where {T}
	A = randn(rng, SMatrix{2,2,T,4})
	covariance_scale = T(rand(rng) * (std_range[2] - std_range[1]) + std_range[1])
	return SMatrix{2,2,T}(A' * A * covariance_scale + T.(I(2))*std_range[1]*0.5)
end

function _rejects_reference_pose(shape, point, clearance)
	return intersects(shape, Ball(point, clearance))
end

function _ball_workspace_clearance(ball::Ball, workspace::AxisAlignedBox)
	return min(minimum((ball.c .- ball.r) - workspace.lo), minimum(workspace.hi - (ball.c .+ ball.r)))
end

function _ball_box_clearance(ball::Ball, box::AxisAlignedBox)
	closest = clamp.(ball.c, box.lo, box.hi)
	return norm(ball.c - closest) - ball.r
end

function _uncertainty_std_radius(covariance::SMatrix{2,2,T}) where {T}
	λmax = max(zero(T), maximum(eigvals(Symmetric(covariance))))
	return sqrt(λmax)
end

function _uncertain_candidate_score(
	candidate::Ball,
	covariance::SMatrix{2,2,T},
	deterministic_obstacles,
	uncertain_obstacles,
	workspace::AxisAlignedBox,
	start,
	goal_center,
	robot_radius,
	goal_clearance,
	uncertainty_weight,
) where {T}
	padding = T(uncertainty_weight) * _uncertainty_std_radius(covariance)
	score = _ball_workspace_clearance(candidate, workspace) - padding
	score = min(score, norm(candidate.c - start) - candidate.r - robot_radius - padding)
	score = min(score, norm(candidate.c - goal_center) - candidate.r - goal_clearance - padding)
	for obstacle in deterministic_obstacles
		score = min(score, _ball_box_clearance(candidate, AxisAlignedBox(obstacle.lo, obstacle.hi)) - padding)
	end
	for obstacle in uncertain_obstacles
		existing_padding = T(uncertainty_weight) * _uncertainty_std_radius(obstacle.covariance)
		score = min(score, norm(candidate.c - obstacle.mean) - candidate.r - obstacle.radius - padding - existing_padding)
	end
	return score
end

"""
    generate_seeded_scenario_spec(seed; kwargs...) -> ScenarioSpec

Generate a reproducible nominal 2D room for finite-radius TidyBot validation.
The default scene contains two deterministic boxes and three uncertain disks.
Every nominal shape is fully inside the physical workspace; placements that
intersect deterministic geometry, another object, the start, or the goal are
rejected. H3 realization sampling applies the same whole-shape workspace and
intersection checks after uncertain centers are sampled.
"""
function generate_seeded_scenario_spec(
	seed::Integer;
	workspace::AxisAlignedBox{2,T} = AxisAlignedBox(SVector(0.0, 0.0), SVector(8.0, 6.0)),
	n_deterministic::Integer = 2,
	n_uncertain::Integer = 3,
	robot_radius::Real = 0.2838940391676091,
	tracking_margin::Real = 0.02,
	goal_radius::Real = 0.15,
	deterministic_size_range = (0.7, 1.2),
	uncertain_radius_range = (0.10, 0.45),
	uncertainty_std_range = (0.03, 0.70),
	severity_range = (0.5, 4.0),
	uncertain_candidate_count::Integer = 96,
	uncertain_dispersion_uncertainty_weight::Real = 0.5,
	dist_type::Symbol = :gaussian,
	max_attempts::Integer = 10_000,
) where {T}
	seed >= 0 || error("seed must be nonnegative.")
	n_deterministic >= 0 || error("n_deterministic must be nonnegative.")
	n_uncertain >= 0 || error("n_uncertain must be nonnegative.")
	uncertain_candidate_count > 0 || error("uncertain_candidate_count must be positive.")
	uncertain_dispersion_uncertainty_weight >= 0 || error("uncertain_dispersion_uncertainty_weight must be nonnegative.")
	max_attempts > 0 || error("max_attempts must be positive.")
	dist_type in (:gaussian, :cauchy) || error("Unsupported uncertainty distribution: $dist_type")
	all(workspace.lo .< workspace.hi) || error("Workspace bounds must be strictly increasing.")

	rng = MersenneTwister(seed)
	extent = workspace.hi - workspace.lo
	start = workspace.lo + SVector{2,T}(0.1, 0.15) .* extent
	goal_center = workspace.lo + SVector{2,T}(0.9, 0.85) .* extent
	robot_radius_t = T(robot_radius)
	tracking_margin_t = T(tracking_margin)
	goal_radius_t = T(goal_radius)
	clearance = robot_radius_t + tracking_margin_t
	_shape_inside_workspace(Ball(start, clearance), workspace) || error("Workspace is too small for the generated start.")
	_shape_inside_workspace(Ball(goal_center, clearance + goal_radius_t), workspace) || error("Workspace is too small for the generated goal.")

	deterministic_obstacles = NominalObstacleSpec{2,T}[]
	for _ in 1:n_deterministic
		placed = false
		for _ in 1:max_attempts
			candidate = _sample_box(rng, workspace, deterministic_size_range)
			_shape_inside_workspace(candidate, workspace) || continue
			_rejects_reference_pose(candidate, start, clearance) && continue
			_rejects_reference_pose(candidate, goal_center, clearance + goal_radius_t) && continue
			any(existing -> intersects(candidate, AxisAlignedBox(existing.lo, existing.hi)), deterministic_obstacles) && continue
			push!(deterministic_obstacles, NominalBoxSpec(candidate.lo, candidate.hi))
			placed = true
			break
		end
		placed || error("Could not place a deterministic obstacle after $max_attempts attempts.")
	end

	uncertain_obstacles = UncertainObstacleSpec{2,T}[]
	for _ in 1:n_uncertain
		radius = T(rand(rng) * (uncertain_radius_range[2] - uncertain_radius_range[1]) + uncertain_radius_range[1])
		covariance = _sample_covariance(rng, T, uncertainty_std_range)
		severity = T(rand(rng) * (severity_range[2] - severity_range[1]) + severity_range[1])
		best_candidate = nothing
		best_score = T(-Inf)
		valid_candidate_count = 0
		for _ in 1:max_attempts
			candidate = _sample_disk_with_radius(rng, workspace, radius)
			_shape_inside_workspace(candidate, workspace) || continue
			_rejects_reference_pose(candidate, start, robot_radius_t) && continue
			_rejects_reference_pose(candidate, goal_center, clearance + goal_radius_t) && continue
			any(obstacle -> intersects(candidate, AxisAlignedBox(obstacle.lo, obstacle.hi)), deterministic_obstacles) && continue
			any(obstacle -> intersects(candidate, Ball(obstacle.mean, obstacle.radius)), uncertain_obstacles) && continue
			score = _uncertain_candidate_score(
				candidate,
				covariance,
				deterministic_obstacles,
				uncertain_obstacles,
				workspace,
				start,
				goal_center,
				robot_radius_t,
				clearance + goal_radius_t,
				uncertain_dispersion_uncertainty_weight,
			)
			valid_candidate_count += 1
			if score > best_score
				best_candidate = candidate
				best_score = score
			end
			valid_candidate_count >= uncertain_candidate_count && break
		end
		isnothing(best_candidate) && error("Could not place an uncertain obstacle after $max_attempts attempts.")
		push!(uncertain_obstacles, UncertainDiskSpec(best_candidate.c, best_candidate.r, covariance, severity))
	end

	seed_name = lpad(string(seed), 8, '0')
	return ScenarioSpec(
		"generated_tidybot_seed_$seed_name",
		workspace,
		true,
		Int(seed),
		start,
		GoalState(goal_center, goal_radius_t),
		robot_radius_t,
		zeros(SVector{2,T}),
		tracking_margin_t,
		dist_type,
		deterministic_obstacles,
		uncertain_obstacles,
	)
end
