module RiskCostsDefinitions

using StaticArrays
using LinearAlgebra
using ..Dynamics

using ..Geometry

export UncertainObstacle, EuclideanLength, UncPoly
export RiskCosts, RDensity, RDProb, RDRisk, RDProbHybrid, CCProb
export RDSteering, RDProbSteering, RDRiskSteering, HybridSteering, CCProbSteering


# TODO if we want to generalize here we should have a substruct representing the distribution we do stuff on, e.g. normal or cauchy. Then in methods internally we dispatch on that (say we compute the rd for the cauchy distribution)

# Something like this

abstract type AbstractDistributionContext end

struct NormalContext{N,T} <: AbstractDistributionContext
    mean::SVector{N,T}
    covariance::SMatrix{N,N,T}
    covariance_inv::SMatrix{N,N,T}
    sqrt_det_cov::T
end

struct CauchyContext{N,T} <: AbstractDistributionContext
    mean::SVector{N,T}
    covariance::SMatrix{N,N,T}
    covariance_inv::SMatrix{N,N,T}
end

"""
    UncertainObstacle{N,T}

Represents a single uncertain obstacle with a Gaussian position distribution.

# Fields
- `mean::SVector{N,T}`: The mean position of the obstacle.
- `covariance::SMatrix{N,N,T}`: The covariance matrix of the position uncertainty.
- `covariance_inv::SMatrix{N,N,T}`: The pre-computed inverse of the covariance.
- `sqrt_det_cov::T`: The pre-computed square root of the determinant.
- `radius::T`: The radius of the object's bounding shape (the `r` in the paper).
- `severity::T`: A scalar representing the severity of a collision (the `ξ` in the paper).
"""
struct UncertainObstacle{N,T}
    mean::SVector{N,T}
    covariance::SMatrix{N,N,T}
    covariance_inv::SMatrix{N,N,T}
    sqrt_det_cov::T
    radius::T
    severity::T
end
function UncertainObstacle(mean::SVector{N,T}, cov, radius::T=zero(T), severity::T=zero(T)) where {N,T}
   
    cov_mat = convert(SMatrix{N,N,T}, cov)

    # Ensure covariance matrix is numerically stable before inversion
    cov_stable = cov_mat + eps(T) * I

    cov_inv = inv(cov_stable)
    sqrt_det = sqrt(max(det(cov_stable), eps(T)))
    return UncertainObstacle{N,T}( # Explicitly construct with the inferred types
        mean,           # 1. mean
        cov_stable,     # 2. covariance
        cov_inv,        # 3. covariance_inv
        sqrt_det,       # 4. sqrt_det_cov
        T(radius),      # 5. radius 
        T(severity)     # 6. severity 
    )
end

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

struct RDensity{N_OBS,N,T} <: CostFunctional
    obstacles::SVector{N_OBS,UncertainObstacle{N,T}}
end

struct RDProb{N_OBS, N, T} <: CostFunctional
    obstacles::SVector{N_OBS, UncertainObstacle{N, T}}
end

struct RDRisk{N_OBS, N, T} <: CostFunctional
    obstacles::SVector{N_OBS, UncertainObstacle{N, T}}
end

struct RDProbHybrid{N_OBS, N, T} <: CostFunctional
    obstacles::SVector{N_OBS, UncertainObstacle{N, T}}
    λ::T
end

struct CCProb{N_OBS,N,T} <: CostFunctional
    obstacles::SVector{N_OBS,UncertainObstacle{N,T}}
    polytopes::SVector{N_OBS,UncPoly{N,T}}
end

"A union type for all risk-based cost functionals for easy dispatch."
const RiskCosts{N_OBS,N,T} = Union{RDensity{N_OBS,N,T}, RDProb{N_OBS,N,T}, RDRisk{N_OBS,N,T}, RDProbHybrid{N_OBS,N,T}, CCProb{N_OBS,N,T}}

# --- BVP CONSTRUCTORS (Convenience Wrappers) ---

function RDSteering(dynamics, cost_type, obstacles::Vector{UncertainObstacle{N,T}}, b::T) where {N,T}
    return SteeringBVP(dynamics, cost_type(obstacles), BoundedControlNorm(b))
end

function RDProbSteering(obstacles::SVector{N_OBS,UncertainObstacle{N,T}}, b::T=one(T)) where {N_OBS,N,T}
    dynamics = SingleIntegratorDynamics{N}() 
    cost_func = RDProb(obstacles)
    constraints = BoundedControlNorm(b) # Ensure b has the right type
    return SteeringBVP(dynamics, cost_func, constraints)
end

function RDRiskSteering(obstacles::SVector{N_OBS,UncertainObstacle{N,T}}, b::T=one(T)) where {N_OBS,N,T}
    dynamics = SingleIntegratorDynamics{N}()
    cost_func = RDRisk(obstacles)
    constraints = BoundedControlNorm(b)
    return SteeringBVP(dynamics, cost_func, constraints)
end

function HybridSteering(obstacles::SVector{N_OBS,UncertainObstacle{N,T}}, λ::T, b::T=one(T)) where {N_OBS,N,T}
    dynamics = SingleIntegratorDynamics{N}()
    cost_func = RDProbHybrid(obstacles, λ)
    constraints = BoundedControlNorm(b)
    return SteeringBVP(dynamics, cost_func, constraints)
end

function CCProbSteering(obstacles::SVector{N_OBS,UncertainObstacle{N,T}}, polytopes::Vector{<:UncPoly}, b::T=one(T)) where {N_OBS,N,T}
    dynamics = SingleIntegratorDynamics{N}()
    cost_func = CCProb(obstacles, polytopes)
    constraints = BoundedControlNorm(b)
    return SteeringBVP(dynamics, cost_func, constraints)
end

end