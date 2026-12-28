# What a planner minimises, and what it does with the uncertain obstacles.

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
