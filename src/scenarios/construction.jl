_get_bounding_ball(b::Ball) = b
_get_bounding_ball(b::AxisAlignedBox) = Ball((b.lo + b.hi) / 2, norm(b.hi - b.lo) / 2)

abstract type PlanningMode end

struct RDMode{T} <: PlanningMode
	max_step::T
end

struct RiskMode{T} <: PlanningMode
	max_step::T
end

struct HybridMode{T} <: PlanningMode
	max_step::T
	lambda::T
end

struct EuclideanMode{T} <: PlanningMode
	max_step::T
	inflation_factor::T
end

RDMode(max_step::Real = 0.3) = RDMode{typeof(float(max_step))}(float(max_step))
RiskMode(max_step::Real = 0.3) = RiskMode{typeof(float(max_step))}(float(max_step))
function HybridMode(max_step::Real = 0.3, lambda::Real = 0.01)
	max_step_t, lambda_t = promote(float(max_step), float(lambda))
	return HybridMode{typeof(max_step_t)}(max_step_t, lambda_t)
end
function EuclideanMode(max_step::Real = 0.3, inflation_factor::Real = 1.0)
	max_step_t, inflation_t = promote(float(max_step), float(inflation_factor))
	return EuclideanMode{typeof(max_step_t)}(max_step_t, inflation_t)
end

_mode_max_step(mode::PlanningMode) = mode.max_step

_determinized_uncertain_obstacles(::Union{RDMode,RiskMode,HybridMode}, uncertain_obstacles) = SimpleConvexSet[]
function _determinized_uncertain_obstacles(mode::EuclideanMode, uncertain_obstacles)
	return SimpleConvexSet[Ball(o.mean, o.radius * mode.inflation_factor) for o in uncertain_obstacles]
end

function _static_uncertain_obstacles(::Union{RDMode,RiskMode,HybridMode}, uncertain_obstacles::AbstractVector{UncertainObstacle{N,T,C}}) where {N,T,C}
	return SVector{length(uncertain_obstacles),UncertainObstacle{N,T,C}}(uncertain_obstacles)
end

function _static_uncertain_obstacles(::EuclideanMode, ::AbstractVector{UncertainObstacle{N,T,C}}) where {N,T,C}
	return SVector{0,UncertainObstacle{N,T,C}}()
end

_build_bvp(mode::RDMode, uncertain_obstacles::SVector{N_OBS,UncertainObstacle{N,T,C}}) where {N_OBS,N,T,C} =
	RDProbSteering(uncertain_obstacles, T(mode.max_step))

_build_bvp(mode::RiskMode, uncertain_obstacles::SVector{N_OBS,UncertainObstacle{N,T,C}}) where {N_OBS,N,T,C} =
	RDRiskSteering(uncertain_obstacles, T(mode.max_step))

_build_bvp(mode::HybridMode, uncertain_obstacles::SVector{N_OBS,UncertainObstacle{N,T,C}}) where {N_OBS,N,T,C} =
	HybridSteering(uncertain_obstacles, T(mode.lambda), T(mode.max_step))

_build_bvp(mode::EuclideanMode, ::SVector{0,UncertainObstacle{N,T,C}}) where {N,T,C} =
	SteeringBVP(SingleIntegratorDynamics{N}(), EuclideanLength(), BoundedControlNorm(T(mode.max_step)))

function _build_problem(
	start_state::SVector{N,T},
	goal::GoalState{N,T},
	workspace::AxisAlignedBox{N,T},
	deterministic_obstacles,
	uncertain_obstacles::AbstractVector{UncertainObstacle{N,T,C}},
	mode::PlanningMode
) where {N,T,C}
	hard_uncertain = _determinized_uncertain_obstacles(mode, uncertain_obstacles)
	checker = CollisionChecker(SimpleConvexSet[deterministic_obstacles...; hard_uncertain...])
	static_uncertain = _static_uncertain_obstacles(mode, uncertain_obstacles)
	bvp = _build_bvp(mode, static_uncertain)
	return PlanningProblem(start_state, goal, workspace, checker, bvp)
end

function _build_checker(deterministic_obstacles, uncertain_obstacles, mode::PlanningMode)
	hard_uncertain = _determinized_uncertain_obstacles(mode, uncertain_obstacles)
	return CollisionChecker(SimpleConvexSet[deterministic_obstacles...; hard_uncertain...])
end

"""
    planning_workspace(spec) -> AxisAlignedBox

Return admissible robot-reference coordinates. Physical room bounds are eroded
by the conservative robot radius and tracking margin; nonphysical legacy
workspaces are returned unchanged.
"""
function planning_workspace(spec::ScenarioSpec{N,T}) where {N,T}
	spec.physical_walls || return spec.workspace
	clearance = spec.robot_radius + spec.tracking_margin
	lo = spec.workspace.lo .+ clearance .- spec.robot_center_offset
	hi = spec.workspace.hi .- clearance .- spec.robot_center_offset
	all(lo .< hi) || error("Physical workspace is empty after robot-radius inflation.")
	return AxisAlignedBox(lo, hi)
end

function inflate_obstacle(
	obstacle::NominalDiskSpec{N,T},
	robot_radius::Real,
	tracking_margin::Real = zero(T),
	center_offset::SVector{N,T} = zeros(SVector{N,T})
) where {N,T}
	inflation = T(robot_radius) + T(tracking_margin)
	return SimpleConvexSet[Ball(obstacle.center - center_offset, obstacle.radius + inflation)]
end

function inflate_obstacle(
	obstacle::NominalBoxSpec{2,T},
	robot_radius::Real,
	tracking_margin::Real = zero(T),
	center_offset::SVector{2,T} = zeros(SVector{2,T})
) where {T}
	inflation = T(robot_radius) + T(tracking_margin)
	lo = obstacle.lo - center_offset
	hi = obstacle.hi - center_offset
	if inflation <= zero(T)
		return SimpleConvexSet[AxisAlignedBox(lo, hi)]
	end

	return SimpleConvexSet[
		AxisAlignedBox(lo, hi),
		AxisAlignedBox(SVector{2,T}(lo[1] - inflation, lo[2]), SVector{2,T}(lo[1], hi[2])),
		AxisAlignedBox(SVector{2,T}(hi[1], lo[2]), SVector{2,T}(hi[1] + inflation, hi[2])),
		AxisAlignedBox(SVector{2,T}(lo[1], lo[2] - inflation), SVector{2,T}(hi[1], lo[2])),
		AxisAlignedBox(SVector{2,T}(lo[1], hi[2]), SVector{2,T}(hi[1], hi[2] + inflation)),
		Ball(SVector{2,T}(lo[1], lo[2]), inflation),
		Ball(SVector{2,T}(lo[1], hi[2]), inflation),
		Ball(SVector{2,T}(hi[1], lo[2]), inflation),
		Ball(SVector{2,T}(hi[1], hi[2]), inflation),
	]
end

function inflate_obstacle(
	obstacle::NominalBoxSpec{N,T},
	robot_radius::Real,
	tracking_margin::Real = zero(T),
	center_offset::SVector{N,T} = zeros(SVector{N,T})
) where {N,T}
	inflation = T(robot_radius) + T(tracking_margin)
	lo = obstacle.lo - center_offset
	hi = obstacle.hi - center_offset
	return SimpleConvexSet[AxisAlignedBox(lo .- inflation, hi .+ inflation)]
end

function _to_uncertain_obstacle(
	obstacle::UncertainDiskSpec{N,T},
	robot_radius::T,
	center_offset::SVector{N,T},
	dist_type::Symbol
) where {N,T}
	return UncertainObstacle(
		obstacle.mean - center_offset,
		obstacle.covariance,
		robot_radius + obstacle.radius,
		obstacle.severity;
		dist_type = dist_type
	)
end

function _to_uncertain_obstacle(
	obstacle::UncertainBoxSpec{N,T},
	robot_radius::T,
	center_offset::SVector{N,T},
	dist_type::Symbol
) where {N,T}
	object_bound_radius = isnothing(obstacle.bound_radius) ? norm(obstacle.size / 2) : obstacle.bound_radius
	return UncertainObstacle(
		obstacle.mean - center_offset,
		obstacle.covariance,
		robot_radius + object_bound_radius,
		obstacle.severity;
		dist_type = dist_type
	)
end

function build_planning_problem(spec::ScenarioSpec{N,T}, mode::PlanningMode = RDMode(T(0.3))) where {N,T}
	deterministic_obstacles = SimpleConvexSet[]
	for obstacle in spec.deterministic_obstacles
		append!(
			deterministic_obstacles,
			inflate_obstacle(obstacle, spec.robot_radius, spec.tracking_margin, spec.robot_center_offset)
		)
	end

	N2 = N^2
	C = (spec.dist_type == :gaussian) ? GaussianContext{N,T,N2} : CauchyContext{N,T,N2}
	uncertain_obstacles = UncertainObstacle{N,T,C}[
		_to_uncertain_obstacle(obstacle, spec.robot_radius, spec.robot_center_offset, spec.dist_type)
		for obstacle in spec.uncertain_obstacles
	]

	workspace = planning_workspace(spec)
	spec.start in workspace || error("Scenario start is outside the robot-center planning workspace.")
	spec.goal.region.c in workspace || error("Scenario goal center is outside the robot-center planning workspace.")
	return _build_problem(spec.start, spec.goal, workspace, deterministic_obstacles, uncertain_obstacles, mode)
end

"""
	Scene(spec::ScenarioSpec; error = FrozenError)

The uncertain obstacles of a scenario with their true shapes, for simulation and for entry counts. A Risk Density cost
sees the circumscribed disk of a box instead. `error` is `FrozenError` (H3) or `RedrawnError` (H2).
"""
function Scenes.Scene(spec::ScenarioSpec{N,T}; error = FrozenError) where {N,T}
	law(covariance) = spec.dist_type == :gaussian ? GaussianContext(covariance) : CauchyContext(covariance)
	obstacles = map(Tuple(spec.uncertain_obstacles)) do o
		Obstacle(_centered_shape(o), o.mean, error(law(o.covariance)); severity = o.severity)
	end
	return Scene(Robot(Ball(spec.robot_center_offset, spec.robot_radius)), obstacles)
end
_centered_shape(o::UncertainDiskSpec) = Ball(zero(o.mean), o.radius)
_centered_shape(o::UncertainBoxSpec) = AxisAlignedBox(-o.size / 2, o.size / 2)

"""
    make_cc_problem(problem::PlanningProblem, safety_threshold::Float64) -> PlanningProblem

Transforms a risk-aware planning problem (e.g., set up with `RDProb`) into a
Chance-Constrained problem.

1. Extracts uncertain obstacles from the original cost function.
2. Wraps the original collision checker in a `ChanceConstraintChecker`.
3. Replaces the cost function with `EuclideanLength`.
"""
function make_cc_problem(problem::PlanningProblem, safety_threshold::Float64)
    obstacles = _chance_obstacles(problem.bvp.cost)

    # 3. Create the ChanceConstraintChecker
    # This wraps the existing deterministic checker and adds the uncertainty check
    cc_checker = ChanceConstraintChecker(
        problem.checker,
        obstacles,
        safety_threshold
    )

    # 4. Create a Euclidean BVP
    # CC-RRT* minimizes path length, not risk density
    euclidean_bvp = SteeringBVP(
        problem.bvp.dynamics,
        EuclideanLength(),
        problem.bvp.constraints
    )

    # 5. Return the new problem definition
    return PlanningProblem(
        problem.start,
        problem.goal,
        problem.workspace,
        cc_checker,
        euclidean_bvp
    )
end

_chance_obstacles(cost::RiskCosts) = uncertain_obstacles(cost)
_chance_obstacles(cost) =
	error("Input problem must have a RiskCosts cost function (e.g., RDProb) containing uncertain obstacles.")
