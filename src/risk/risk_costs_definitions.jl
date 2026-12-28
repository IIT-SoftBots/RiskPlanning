module RiskCostsDefinitions

using StaticArrays
using LinearAlgebra
using ..Dynamics

using ..Geometry

export UncertainObstacle, EuclideanLength, UncPoly
export RiskCosts, RDensity, RDProb, RDRisk, RDProbHybrid, CCProb
export RDSteering, RDProbSteering, RDRiskSteering, HybridSteering, CCProbSteering
export get_inv_shape_matrix, get_shape_matrix

export AbstractDistributionContext, GaussianContext, CauchyContext

abstract type AbstractDistributionContext end

# Note: this is very important, the SMatrixes should also have L to be concretely typed. This is stupid but whatever, this is a 2x performance.
struct GaussianContext{N,T,L} <: AbstractDistributionContext
    covariance::SMatrix{N,N,T,L}
    covariance_inv::SMatrix{N,N,T,L}
    sqrt_det_cov::T
end

function GaussianContext(cov::AbstractMatrix{T}) where {T}
    N = size(cov, 1)
    L = N*N

    cov_mat = SMatrix{N,N,T,L}(cov)

    cov_stable = cov_mat + eps(T) * I
    cov_inv    = inv(cov_stable)
    sqrt_det   = sqrt(max(det(cov_stable), eps(T)))

    return GaussianContext{N,T,L}(cov_stable, cov_inv, sqrt_det)
end


struct CauchyContext{N,T,L} <: AbstractDistributionContext
    sigma::SMatrix{N,N,T,L}
    sigma_inv::SMatrix{N,N,T,L}
    sqrt_det::T
end

function CauchyContext(sigma::AbstractMatrix{T}) where {T}
    N = size(sigma, 1)
    L = N*N

    sigma_mat = SMatrix{N,N,T,L}(sigma)

    sigma_stable = sigma_mat + eps(T) * I
    sigma_inv    = inv(sigma_stable)
    sqrt_det     = sqrt(max(det(sigma_stable), eps(T)))

    return CauchyContext{N,T,L}(sigma_stable, sigma_inv, sqrt_det)
end

"""
    UncertainObstacle{N,T}

Represents a single uncertain obstacle with a position distribution defined by `context`.

# Fields
- `mean::SVector{N,T}`: The location parameter (mean for Gaussian, median/mode for Cauchy).
- `radius::T`: The radius of the object's bounding shape.
- `severity::T`: A scalar representing the severity of a collision.
- `context::AbstractDistributionContext`: Holds statistical properties (Gaussian or Cauchy).
"""
struct UncertainObstacle{N,T, C <: AbstractDistributionContext}
    mean::SVector{N,T}
    radius::T
    severity::T
    context::C
end

function UncertainObstacle(mean::SVector{N,T}, shape_matrix, radius::T=zero(T), severity::T=zero(T); dist_type::Symbol=:gaussian) where {N,T}
    
    context = if dist_type == :gaussian
        GaussianContext(shape_matrix)
    elseif dist_type == :cauchy
        CauchyContext(shape_matrix)
    else
        error("Unsupported distribution type: $dist_type")
    end

    return UncertainObstacle(
        mean,
        T(radius),
        T(severity),
        context
    )
end

# --- Accessors ---
"""
    get_shape_matrix(obs)

Returns the shape matrix of the distribution (Covariance for Gaussian, Sigma for Cauchy).
"""
get_shape_matrix(obs::UncertainObstacle) = get_shape_matrix(obs.context)
get_shape_matrix(ctx::GaussianContext) = ctx.covariance
get_shape_matrix(ctx::CauchyContext) = ctx.sigma

"""
    get_inv_shape_matrix(obs)

Returns the inverse of the shape matrix.
"""
get_inv_shape_matrix(obs::UncertainObstacle) = get_inv_shape_matrix(obs.context)
get_inv_shape_matrix(ctx::GaussianContext) = ctx.covariance_inv
get_inv_shape_matrix(ctx::CauchyContext) = ctx.sigma_inv

Geometry.dimension(x::UncertainObstacle{N,T}) where {N,T} = N

"A simple cost functional representing Euclidean path length."
struct EuclideanLength <: CostFunctional end

"""
    UncPoly{N,T}

Represents a convex obstacle defined by a set of linear inequalities `a'x <= b`.
Used for Chance-Constrained formulations.
"""
struct UncPoly{N,T}
    a::Vector{SVector{N,T}} # Normal vectors for each hyperplane
    b::Vector{T}            # Offsets for each hyperplane
end

# --- Cost Functional Types ---
struct RDensity{N_OBS,N,T,C} <: CostFunctional
    obstacles::SVector{N_OBS,UncertainObstacle{N,T,C}}
end

struct RDProb{N_OBS, N, T, C} <: CostFunctional
    obstacles::SVector{N_OBS, UncertainObstacle{N, T, C}}
end

struct RDRisk{N_OBS, N, T, C} <: CostFunctional
    obstacles::SVector{N_OBS, UncertainObstacle{N, T, C}}
end

struct RDProbHybrid{N_OBS, N, T, C} <: CostFunctional
    obstacles::SVector{N_OBS, UncertainObstacle{N, T, C}}
    λ::T
	function RDProbHybrid(
		obstacles::SVector{N_OBS,UncertainObstacle{N,T,C}},
		λ::T,
	) where {N_OBS,N,T,C}
		isfinite(λ) && λ >= zero(T) ||
			throw(ArgumentError("RDProbHybrid requires a finite, nonnegative λ"))
		return new{N_OBS,N,T,C}(obstacles, λ)
	end
end

struct CCProb{N_OBS,N,T, C} <: CostFunctional
    obstacles::SVector{N_OBS,UncertainObstacle{N,T,C}}
    polytopes::SVector{N_OBS,UncPoly{N,T}}
end

"A union type for all risk-based cost functionals for easy dispatch."
const RiskCosts{N_OBS,N,T, C} = Union{RDensity{N_OBS,N,T, C}, RDProb{N_OBS,N,T, C}, RDRisk{N_OBS,N,T, C}, RDProbHybrid{N_OBS,N,T, C}, CCProb{N_OBS,N,T, C}}

uncertain_obstacles(::CostFunctional) = ()
uncertain_obstacles(cost::RiskCosts) = cost.obstacles

# --- BVP CONSTRUCTORS (Convenience Wrappers) ---

function RDSteering(dynamics, cost_type, obstacles::Vector{UncertainObstacle{N,T,C}}, b::T) where {N,T,C}
    return SteeringBVP(dynamics, cost_type(obstacles), BoundedControlNorm(b))
end

function RDProbSteering(obstacles::SVector{N_OBS,UncertainObstacle{N,T,C}}, b::T=one(T)) where {N_OBS,N,T,C}
    dynamics = SingleIntegratorDynamics{N}() 
    cost_func = RDProb(obstacles)
    constraints = BoundedControlNorm(b) # Ensure b has the right type
    return SteeringBVP(dynamics, cost_func, constraints)
end

function RDRiskSteering(obstacles::SVector{N_OBS,UncertainObstacle{N,T,C}}, b::T=one(T)) where {N_OBS,N,T,C}
    dynamics = SingleIntegratorDynamics{N}()
    cost_func = RDRisk(obstacles)
    constraints = BoundedControlNorm(b)
    return SteeringBVP(dynamics, cost_func, constraints)
end

function HybridSteering(obstacles::SVector{N_OBS,UncertainObstacle{N,T,C}}, λ::T, b::T=one(T)) where {N_OBS,N,T,C}
    dynamics = SingleIntegratorDynamics{N}()
    cost_func = RDProbHybrid(obstacles, λ)
    constraints = BoundedControlNorm(b)
    return SteeringBVP(dynamics, cost_func, constraints)
end

function CCProbSteering(obstacles::SVector{N_OBS,UncertainObstacle{N,T,C}}, polytopes::Vector{<:UncPoly}, b::T=one(T)) where {N_OBS,N,T,C}
    dynamics = SingleIntegratorDynamics{N}()
    cost_func = CCProb(obstacles, polytopes)
    constraints = BoundedControlNorm(b)
    return SteeringBVP(dynamics, cost_func, constraints)
end

end
