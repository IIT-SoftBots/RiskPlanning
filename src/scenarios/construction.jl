_get_bounding_ball(b::Ball) = b
_get_bounding_ball(b::AxisAlignedBox) = Ball((b.lo + b.hi) / 2, norm(b.hi - b.lo) / 2)

function _build_problem(
	start_state::SVector{N,T},
	goal::GoalState{N,T},
	workspace::AxisAlignedBox{N,T},
	deterministic_obstacles,
	uncertain_obstacles::AbstractVector{UncertainObstacle{N,T,C}},
	mode::PlanningMode
) where {N,T,C}
	checker = _build_checker(deterministic_obstacles, uncertain_obstacles, mode)
	static_uncertain = _static_uncertain_obstacles(mode, uncertain_obstacles)
	bvp = _build_bvp(mode, static_uncertain)
	return PlanningProblem(start_state, goal, workspace, checker, bvp)
end

"Everything that the planner must not touch: the certain obstacles, and the uncertain ones if the mode treats them as certain."
function _build_checker(deterministic_obstacles, uncertain_obstacles::AbstractVector{<:UncertainObstacle{N,T}}, mode::PlanningMode) where {N,T}
	hard_uncertain = _determinized_uncertain_obstacles(mode, uncertain_obstacles)
	return CollisionChecker{N,T}(SimpleConvexSet[deterministic_obstacles...; hard_uncertain...])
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
