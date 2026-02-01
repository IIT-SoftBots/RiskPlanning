"""
Implements the forward (cost calculation) and inverse (steering) problems for all 
defined risk and cost functionals.
"""
module RiskComputation

using ..RiskCostsDefinitions
using ..Dynamics
using StaticArrays
using LinearAlgebra
using SpecialFunctions
using SimpleNonlinearSolve
using LoopVectorization
using SLEEFPirates

export steer_towards

function (bvp::SteeringBVP{D, C, SC})(x0::S, xf::S) where {D, C, SC, S <: AbstractVector{<:Number}}
    # Inside this function, the compiler knows the exact type of `bvp.cost` is `C`.
    # Therefore, this call is type-stable.
    return bvp.cost(x0, xf)
end

# TODO we should generalize RD to take in either cauchy or normal (or whatever stable distribution is in our interest, but lets keep it simple for now) and any dimension

# So probably a dispatch based on the distribution type that should be contained in UncertainObstacle

# --- COST COMPUTATION (Forward Problem) ---

(::EuclideanLength)(x0::S, xf::S) where {S <: AbstractVector{<:Number}} = norm(x0 - xf)

"""
    fast_erf(x)

Approximation of the error function with maximum error 1.5e-7.
Much faster than SpecialFunctions.erf for scalar evaluations.
"""
@inline function fast_erf(x::T) where {T}
    # Save the sign
    sign_x = sign(x)
    abs_x = abs(x)

    # Constants for Abramowitz and Stegun approximation
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p  = 0.3275911

    # A&S formula 7.1.26
    t = 1.0 / (1.0 + p * abs_x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * exp(-abs_x^2)

    return sign_x * y
end

# Fallback for non-Float64 types (like Integers or Float32)
fast_erf(x::Real) = SpecialFunctions.erf(x)


# TODO we can compute this surely also for cauchy, see gemini answer
# Probably an internal dispatch on the subfield contained in UncertainObstacle DistributionContext
# TODO check that we can 
"""
    risk_density_single(x0, xf, s, obs) -> Float64

Implements the closed-form solution for the risk density functional for a single
obstacle along a straight line segment, as per Equation 25 in the paper.
"""
function risk_density_single(x0::S, xf::S, s::T, obs::UncertainObstacle{N,T}) where {N,T,S <: AbstractVector{T}}
    
    # We are putting type assertions here because the compiler gets confused if this gets called too many times
    
    d = ((xf - x0) * s)   ::S
    a = ((x0 - obs.mean)' * obs.covariance_inv * (x0 - obs.mean)) ::T
    b = ((x0 - obs.mean)' * obs.covariance_inv * d)   ::T
    c = (d' * obs.covariance_inv * d)   ::T 

    c < 1e-9 && return zero(T) # Avoid division by zero for zero-length segments (is zero correct here ?)

    sqrt_2_c = sqrt(2 * c)
    inv_sqrt_2_c = 1.0 / sqrt_2_c
    # TODO actually I do not really know if this is actually faster
    # 1. Fast Exponential (using SLEEFPirates)
    # The exponent is (b^2 - a*c) / (2*c)
    exponent_val = (b^2 - a * c) / (2 * c)
    exp_term = SLEEFPirates.exp(exponent_val)

    # 2. Fast Erf (using custom approx)
    # erf((b+c)/sqrt(2c)) - erf(b/sqrt(2c))
    val_erf1 = (b + c) * inv_sqrt_2_c
    val_erf2 = b * inv_sqrt_2_c
    
    # Use the approximation defined above
    erf_term = fast_erf(val_erf1) - fast_erf(val_erf2)
    
    val = norm(d) * exp_term * erf_term

    return val / (sqrt( π ) * sqrt_2_c * obs.sqrt_det_cov)
end

_cross_section(radius::T, ::Val{2}) where T = radius          # 2D: width
_cross_section(radius::T, ::Val{3}) where T = T(π) * radius^2 # 3D: area

function (cost::RDProb{N_OBS, N, T})(x0::S, xf::S) where {N_OBS, N, T, S <: AbstractVector{T}}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N))
    end
    return total_risk
end

# TODO Same here
function (cost::RDRisk{N_OBS, N, T})(x0::S, xf::S) where {N_OBS, N, T, S <: AbstractVector{T}}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N)) * obs.severity
    end
    return total_risk
end

# TODO Same
function (cost::RDProbHybrid{N_OBS, N, T})(x0::S, xf::S) where {N_OBS, N, T, S <: AbstractVector{T}}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N))
    end
    return total_risk + cost.λ * norm(x0 - xf)
end

# For derivative aka Dual Number TODO this is very ugly but it keeps the code type stable even with very deep stacks. Maybe there could be a better option dunno
function risk_density_single(x0::V1, xf::V2, s, obs::UncertainObstacle{N,T}) where {N,T,V1<:AbstractVector,V2<:AbstractVector}
    
    # Let Julia's type promotion system handle the Dual numbers.
    d = (xf - x0) * s
    a = (x0 - obs.mean)' * obs.covariance_inv * (x0 - obs.mean)
    b = (x0 - obs.mean)' * obs.covariance_inv * d
    c = d' * obs.covariance_inv * d

    # Use a small epsilon based on the computation type to avoid division by zero.
    # eltype(c) will be ForwardDiff.Dual during AD.
    c < eps(eltype(c)) && return zero(eltype(c)) 

    val = norm(d) * exp((b^2 - a * c) / (2 * c)) * (erf((b + c) / sqrt(2 * c)) - erf(b / sqrt(2 * c)))
    return val / (sqrt(2.0 * π * c) * obs.sqrt_det_cov)
end


## AD methods for Duals (ForwardDiff IIRC) (the only thing that is changed is V1 V2 type templating)
# Again for derivative
function (cost::RDProb{N_OBS, N, T})(x0::V1, xf::V2) where {N_OBS, N, T, V1<:AbstractVector, V2<:AbstractVector}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N))
    end
    return total_risk
end

# For derivative
function (cost::RDRisk{N_OBS, N, T})(x0::V1, xf::V2) where {N_OBS, N, T, V1<:AbstractVector, V2<:AbstractVector}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N)) * obs.severity
    end
    return total_risk
end

# For derivative
function (cost::RDProbHybrid{N_OBS, N, T})(x0::V1, xf::V2) where {N_OBS, N, T, V1<:AbstractVector, V2<:AbstractVector}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N))
    end
    return total_risk + cost.λ * norm(x0 - xf)
end

function _halfspace_collision_prob(xf::S, aj::S, bj::T, obs_cov) where {T, S <: AbstractVector{T}}
    mean_z = dot(aj, xf)
    std_z = sqrt(dot(aj, obs_cov * aj))
    if std_z > 1e-9
        # P(aj' * x_true > bj) = 1 - CDF(z <= bj)
        return (0.5 * (1 - erf((bj - mean_z) / (std_z * sqrt(2)))))::T
    end
    return zero(T)
end

function _obstacle_collision_prob(xf::S, obs::UncertainObstacle{N,T}, poly::UncPoly{M,T}) where {N, M, T, S<:AbstractVector{T}}
    return mapreduce(+, zip(poly.a, poly.b)) do (aj, bj)
        _halfspace_collision_prob(xf, aj, bj, obs.covariance)
    end
end

function (cost::CCProb{N_OBS, N, T})(x0::S, xf::S) where {N_OBS, N, T, S <: AbstractVector{T}}
    return mapreduce(+, zip(cost.obstacles, cost.polytopes)) do (obs, poly)
        _obstacle_collision_prob(xf, obs, poly)
    end
end

# --- INVERSE PROBLEM ---
#=
"""
A callable struct (functor) to represent the inverse steering problem 
in a type-stable way.
"""
struct InverseCostProblem{C <: RiskCosts, S <: SVector, T}
    cost_function::C
    x0::S
    xf_dir::S # Pre-calculate the direction vector (xf - x0)
    max_cost::T
end

# Make the struct callable, matching the signature needed by the SciML solver.
# The `_` is for the unused parameters `p`.
function (p::InverseCostProblem)(s, _)
    # We solve for s[1], which is the fraction along the direction vector
    x_new = p.x0 + p.xf_dir * s[1]
    return p.cost_function(p.x0, x_new) - p.max_cost
end


function inverse_problem(
    cost::C, 
    x0::S, 
    xf::S, 
    max_cost::T, 
    guess::T = T(0.9)
) where {C <: RiskCosts, T, S <: AbstractVector{T}}
    # The cost is monotonic so halley is fine
    # Defines the function whose root we want to find: cost(s) - max_cost = 0
    f = InverseCostProblem(cost, x0, xf - x0, max_cost)

    prob = NonlinearProblem(f, guess) # Start guess s=0.9
    # TODO maybe here set max iterations and figure out a way to get the last feasible point
    sol = solve(prob, SimpleHalley(), abstol=1e-6)

    retcode = SciMLBase.successful_retcode(sol.retcode)
    s_sol = retcode ? sol.u : T(NaN)
    return T(s_sol)
end
=#
# TODO this could be a functor implementing a maximum number of iterations, but I should check out the optimality and performance side-effects


struct InverseCostProblem{C <: RiskCosts, S <: SVector, T}
    cost_function::C
    x0::S
    xf_dir::S # Pre-calculate the direction vector (xf - x0)
    max_cost::T
    best_s::Base.RefValue{T}
    best_res::Base.RefValue{T}
end

# Make the struct callable, matching the signature needed by the SciML solver.
# The `_` is for the unused parameters `p`.
function (p::InverseCostProblem)(s, _)
    # We solve for s[1], which is the fraction along the direction vector
    x_new = p.x0 + p.xf_dir * s[1]

    residual = p.cost_function(p.x0, x_new) - p.max_cost
    
    val_s = SciMLBase.value(s)
    val_res = SciMLBase.value(residual)
    
    # Logic: If we are feasible (res <= 0) and better than previous best feasible
    if val_res <= 0 && val_res > p.best_res[]
        p.best_s[] = val_s
        p.best_res[] = val_res
    end
    
    return residual
end


function inverse_problem(
    cost::C, 
    x0::S, 
    xf::S, 
    max_cost::T, 
    guess::T = T(0.9)
) where {C <: RiskCosts, T, S <: AbstractVector{T}}
    # The cost is monotonic so halley is fine
    # Defines the function whose root we want to find: cost(s) - max_cost = 0
    f = InverseCostProblem(cost, x0, xf - x0, max_cost, Ref(T(NaN)), Ref(T(-Inf)))

    prob = NonlinearProblem(f, guess) # Start guess s=0.9
    # TODO maybe here set max iterations and figure out a way to get the last feasible point
    sol = solve(prob, SimpleHalley(), abstol=1e-6, maxiters = 100)

    retcode = SciMLBase.successful_retcode(sol.retcode)
    s_sol = retcode ? sol.u : f.best_s[]
    return T(s_sol)
end



# --- STEERING LOGIC ---


"""
    steer_towards(bvp, x0, xf, max_dist, cost_bound) -> (x_new, cost)

Computes a new state `x_new` by steering from `x0` towards `xf`, respecting
both a maximum Euclidean distance `max_dist` and a maximum cost `cost_bound`.
"""
function steer_towards(bvp::SteeringBVP{<:Any, <:EuclideanLength}, x0::S, xf::S, max_dist::T, ::T)  where {T,S <: AbstractVector{T}}
    dist = norm(x0 - xf)
    x_new = dist > max_dist ? x0 + (xf - x0) * (max_dist / dist) : xf
    cost = bvp.cost(x0, x_new)
    return x_new, cost
end

function steer_towards(bvp::SteeringBVP{D, C, SC}, x0::S, xf::S, max_dist::T, cost_bound::T) where {D, C<:RiskCosts, SC, T, S<:AbstractVector{T}}
    dist = norm(x0 - xf)
    xf_truncated = dist > max_dist ? x0 + (xf - x0) * (max_dist / dist) : xf

    cost_full = bvp.cost(x0, xf_truncated)

    x_new = if cost_full > cost_bound
        s = inverse_problem(bvp.cost, x0, xf_truncated, cost_bound, cost_bound / cost_full)
        s_safe = isnan(s) ? zero(T) : clamp(s, zero(T), one(T))
        x0 + (xf_truncated - x0) * s_safe
    else
        xf_truncated
    end

    final_cost = bvp.cost(x0, x_new)
    return x_new, final_cost
end

end