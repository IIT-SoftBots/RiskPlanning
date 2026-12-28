# Sampling static worlds (H3) that are physically possible.

"""
    H3Realization{N,T}

One accepted static world realization for H3. `uncertain_centers` contains the
physical center of every uncertain obstacle in scenario order.
"""
struct H3Realization{N,T}
	index::Int
	uncertain_centers::Vector{SVector{N,T}}
end

const H3_SAMPLING_MODES = (:joint_valid, :independent_valid, :independent_allow_outside)

function _validate_h3_sampling_mode(mode)
	sampling_mode = Symbol(mode)
	sampling_mode in H3_SAMPLING_MODES || error(
		"h3_sampling_mode must be one of $(H3_SAMPLING_MODES), got $sampling_mode."
	)
	return sampling_mode
end

function _h3_distribution(obstacle::Union{UncertainDiskSpec,UncertainBoxSpec}, dist_type::Symbol)
	if dist_type == :gaussian
		return MvNormal(obstacle.mean, Symmetric(Matrix(obstacle.covariance)))
	elseif dist_type == :cauchy
		return MvTDist(1.0, obstacle.mean, PDMat(Matrix(obstacle.covariance)))
	end
	error("Unsupported uncertainty distribution: $dist_type")
end

_physical_shape(obstacle::NominalDiskSpec) = Ball(obstacle.center, obstacle.radius)
_physical_shape(obstacle::NominalBoxSpec) = AxisAlignedBox(obstacle.lo, obstacle.hi)

_physical_shape(obstacle::UncertainDiskSpec{N,T}, center::SVector{N,T}) where {N,T} =
	Ball(center, obstacle.radius)
function _physical_shape(obstacle::UncertainBoxSpec{N,T}, center::SVector{N,T}) where {N,T}
	half_size = obstacle.size / 2
	return AxisAlignedBox(center - half_size, center + half_size)
end

"What the shape of an uncertain obstacle must avoid: certain obstacles, and possibly walls, start and goal."
struct PlacementRules{N,T}
	certain::Vector{SimpleConvexSet}
	kept_free::Vector{Ball{N,T}}                    # robot at the start and at the goal
	room::Union{Nothing,AxisAlignedBox{N,T}}        # `nothing` if obstacles may stand outside
end
function PlacementRules(spec::ScenarioSpec{N,T}, mode::Symbol) where {N,T}
	certain = SimpleConvexSet[_physical_shape(obstacle) for obstacle in spec.deterministic_obstacles]
	mode == :independent_allow_outside && return PlacementRules{N,T}(certain, Ball{N,T}[], nothing)
	center(state) = _physical_center(state, spec.robot_center_offset)
	start = Ball(center(spec.start), spec.robot_radius)
	goal = Ball(center(spec.goal.region.c), spec.robot_radius + spec.tracking_margin + spec.goal.region.r)
	return PlacementRules{N,T}(certain, [start, goal], spec.workspace)
end
_is_allowed(rules::PlacementRules, shape) =
	(rules.room === nothing || _shape_inside_workspace(shape, rules.room)) &&
	!any(ball -> intersects(shape, ball), rules.kept_free) && !any(other -> intersects(shape, other), rules.certain)

"Centers of all uncertain obstacles, drawn together until the whole world is possible, or `nothing`."
function _sample_joint_world(rng, spec::ScenarioSpec{N,T}, distributions, rules, max_attempts) where {N,T}
	for _ in 1:max_attempts
		centers = SVector{N,T}[SVector{N,T}(rand(rng, d)...) for d in distributions]
		shapes = SimpleConvexSet[_physical_shape(o, c) for (o, c) in zip(spec.uncertain_obstacles, centers)]
		all(shape -> _is_allowed(rules, shape), shapes) || continue
		any(intersects(shapes[i], shapes[j]) for i in eachindex(shapes) for j in 1:(i - 1)) || return centers
	end
	return nothing
end

"Center of one obstacle, drawn until it is allowed, or `nothing`."
function _sample_center(rng, obstacle, distribution, rules::PlacementRules{N,T}, max_attempts) where {N,T}
	for _ in 1:max_attempts
		center = SVector{N,T}(rand(rng, distribution)...)
		_is_allowed(rules, _physical_shape(obstacle, center)) && return center
	end
	return nothing
end

"""
    sample_h3_realizations(spec; seed, n_rollouts=100, max_attempts=10_000, h3_sampling_mode=:joint_valid)

Sample static H3 worlds from the scenario's physical uncertainty model.

`h3_sampling_mode` controls physical validity rejection:
- `:joint_valid`: current whole-world rejection; rejects workspace exits,
  deterministic overlaps, uncertain-uncertain overlaps, start overlaps, and goal
  overlaps.
- `:independent_valid`: resamples each obstacle independently until it is inside
  the workspace and avoids deterministic obstacles, start, and goal; uncertain
  obstacles may overlap each other.
- `:independent_allow_outside`: resamples each obstacle independently only when
  it overlaps deterministic obstacles; workspace, start, goal, and
  uncertain-uncertain overlaps are allowed.

The planned path is deliberately not part of this predicate.
"""
function sample_h3_realizations(
	spec::ScenarioSpec{N,T};
	seed::Integer,
	n_rollouts::Integer = 100,
	max_attempts::Integer = 10_000,
	h3_sampling_mode = :joint_valid,
) where {N,T}
	n_rollouts > 0 || error("n_rollouts must be positive.")
	max_attempts > 0 || error("max_attempts must be positive.")
	mode = _validate_h3_sampling_mode(h3_sampling_mode)
	rng = MersenneTwister(seed)
	rules = PlacementRules(spec, mode)
	distributions = [_h3_distribution(obstacle, spec.dist_type) for obstacle in spec.uncertain_obstacles]
	return H3Realization{N,T}[H3Realization(index, _sample_world(rng, spec, distributions, rules, mode, max_attempts, index)) for index in 1:n_rollouts]
end
function _sample_world(rng, spec::ScenarioSpec{N,T}, distributions, rules, mode, max_attempts, index) where {N,T}
	if mode == :joint_valid
		centers = _sample_joint_world(rng, spec, distributions, rules, max_attempts)
		centers === nothing && error("Could not sample a valid H3 world after $max_attempts attempts for rollout $index.")
		return centers
	end
	return map(eachindex(distributions)) do k
		center = _sample_center(rng, spec.uncertain_obstacles[k], distributions[k], rules, max_attempts)
		center === nothing && error("Could not sample a valid H3 center after $max_attempts attempts for obstacle $k.")
		center
	end
end
