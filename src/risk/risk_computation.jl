"""
Implements the forward (cost calculation) and inverse (steering) problems for all 
defined risk and cost functionals.
"""
module RiskComputation

using ..RiskCostsDefinitions
using ..Dynamics
using ..TimingMacros
using StaticArrays
using LinearAlgebra
using SpecialFunctions
using SimpleNonlinearSolve
using LoopVectorization
using SLEEFPirates
using TimerOutputs
using TimerOutputs: TimerOutput
using Infiltrator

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

"Length of the shortest path that the bicycle can drive between two poses."
(bvp::SteeringBVP{<:BicycleDynamics, EuclideanLength})(x0::SVector{3, T}, xf::SVector{3, T}) where {T} = path_length(steer(bvp.dynamics, x0, xf))

"""
    fast_erf(x)

Approximation of the error function with maximum error 1.5e-7.
Much faster than SpecialFunctions.erf for scalar evaluations (cause its a polynomial).
"""
@inline function fast_erf(x::T) where {T}
    # Save the sign
    sign_x = sign(x)
    abs_x = abs(x)

    # Constants for Abramowitz and Stegun approximation
    # https://personal.math.ubc.ca/%7Ecbm/aands/page_299.htm
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p  = 0.3275911

    # A&S formula 7.1.26
    t = 1.0 / (1.0 + p * abs_x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * SLEEFPirates.exp(-abs_x^2)

    return sign_x * y
end

# Fallback for non-Float64 types (like Integers or Float32)
#


"""
    _get_rd_quadratic_coeffs(x0, xf, s, mean, inv_shape_mat) -> (d, a, b, c)

Internal helper to compute the common quadratic form coefficients for risk density.
Calculates terms derived from `(x(t) - μ)' Σ⁻¹ (x(t) - μ)`.
"""
# Dunno why but if I do not put ::T/::S in here, the thing is much slower (x4 slower)
function _get_rd_quadratic_coeffs(x0::S, xf::S, s::T, mean::S, inv_shape_mat::M) where {T, N, L, S <: SVector{N,T}, M <: SMatrix{N,N,T,L}}
    d = ((xf - x0) * s) ::S
    diff = (x0 - mean) ::S
    
    sdiff = (inv_shape_mat * diff) ::S
    sd = (inv_shape_mat * d) ::S

    # These return scalars
    a = dot(diff, sdiff) ::T
    b = dot(diff, sd) ::T
    c = dot(d, sd) ::T
    
    return d, a, b, c
end

# For Dual numbers
function _get_rd_quadratic_coeffs(x0::AbstractVector, xf::AbstractVector, s::T, mean::AbstractVector, inv_shape_mat::M) where {T, M <: AbstractMatrix{T}}
    d = (xf - x0) * s
    diff = x0 - mean
    
    # These return scalars/duals
    a = dot(diff, inv_shape_mat * diff)
    b = dot(diff, inv_shape_mat * d)
    c = dot(d, inv_shape_mat * d)
    
    return d, a, b, c
end

function _get_normalization_coeffs(ctx::GaussianContext{2,T,4}) where {T}

    pinorm = sqrt(T(pi))
    twonorm = T(1)

    return pinorm, twonorm
end

_get_normalization_coeffs(ctx::GaussianContext{3,T,9}) where {T} = (T(pi), sqrt(T(2)))

_get_normalization_coeffs(ctx::GaussianContext{N,T,M}) where {T, N, M} = (sqrt(T(pi)^(N-1)), sqrt(T(2)^(N-2)))

"""
    risk_density_single(x0, xf, s, obs) -> Float64

Barrier function that delegates to specific implementations based on the distribution context.
Arguments are loosely typed (AbstractVector) to allow passing both SVectors and Dual-number vectors (for AD).
"""
function risk_density_single(
    x0::V1, 
    xf::V1, 
    s::T, 
    obs::UncertainObstacle{N,T,C}
) where {N, T, C, V1 <: SVector{N,T}}
    return _compute_risk_density(obs.context, x0, xf, s, obs.mean)
end

function risk_density_single(
    x0::AbstractVector, 
    xf::AbstractVector, 
    s::D, 
    obs::UncertainObstacle{N,T,C}
) where {N, T, D, C}
    return _compute_risk_density(obs.context, x0, xf, s, obs.mean)
end

# --- Gaussian: Optimized Implementation (Float64 only) ---
# This path uses SLEEFPirates and fast_erf for maximum performance during planning.
function _compute_risk_density(
    ctx::GaussianContext{N,T,L}, 
    x0::S, 
    xf::S, 
    s::T, 
    mean::S
)  where {N, L, T, S <: SVector{N,T}}
     

    d, a, b, c = _get_rd_quadratic_coeffs(x0, xf, s, mean, ctx.covariance_inv)

    
    # Guard c ≈ 0 first: c = dᵀ Σ⁻¹ d, so c → 0 means zero-length segment
    # whose integral contribution is zero.
    c < 1e-12 && return zero(T)
    # Distance-based pruning: skip if the perpendicular Mahalanobis distance
    # from the obstacle mean to the segment line exceeds 5σ.
    # The exponent of the Gaussian peak is (b²/c - a)/2.  When a - b²/c > 25
    # (i.e. 5² = 25, corresponding to 5σ), exp(-12.5) ≈ 3.7e-6 -- negligible.
    # Useless in most cases, since we already did the hard part of multiplying
    #a - b^2 / c > 25.0 && return zero(T)

    sqrt_2_c = sqrt(2 * c)
    inv_sqrt_2_c = 1.0 / sqrt_2_c
    
    # This is ugly to look at but should generalize and minimize dispatch
    pinorm, twonorm = _get_normalization_coeffs(ctx)

    # Fast Exponential
    exponent_val = (b^2/c - a) * 0.5
    exp_term = SLEEFPirates.exp(exponent_val)

    # Fast Erf
    val_erf1 = (b + c) * inv_sqrt_2_c
    val_erf2 = b * inv_sqrt_2_c
    erf_term = fast_erf(val_erf1) - fast_erf(val_erf2)
    #erf_term = erf(val_erf2, val_erf1)

    val = norm(d) * exp_term * erf_term

    return val / (pinorm * twonorm * sqrt_2_c * ctx.sqrt_det_cov)
end

# --- Gaussian: Generic / AD Implementation ---
# This path uses standard exp/erf to support ForwardDiff.Dual types.
# TODO this probably is not useful anymore and we can pass directly through the subfunction
function _compute_risk_density(
    ctx::GaussianContext{N,T,L}, 
    x0::AbstractVector, 
    xf::AbstractVector, 
    s::T, 
    mean::AbstractVector
) where {N, T, L}
    d, a, b, c = _get_rd_quadratic_coeffs(x0, xf, s, mean, ctx.covariance_inv)

    # Distance-based pruning (same logic as optimized path, see comment above).
    c < 1e-12 && return zero(T)
    #a - b^2 / c > 25.0 && return zero(T)

    val = norm(d) * exp((b^2 - a * c) / (2 * c)) * (erf((b + c) / sqrt(2 * c)) - erf(b / sqrt(2 * c)))
    
    pinorm, twonorm = _get_normalization_coeffs(ctx)
    return val / (pinorm * twonorm * sqrt(2 * c) * ctx.sqrt_det_cov)
end

# TODO check this
# --- Cauchy Implementation N=2 ---
# PDF ∝ (1 + x'Σ⁻¹x)^(-3/2). Integral is algebraic.
function _compute_risk_density(
    ctx::CauchyContext{2,T}, 
    x0::S, 
    xf::S, 
    s::T, 
    mean::S
)  where {T, S <: SVector{2,T}}
    d, a, b, c = _get_rd_quadratic_coeffs(x0, xf, s, mean, ctx.sigma_inv)

    
    c < 1e-12 && return zero(T)

    # K is proportional to the discriminant. K > 0 is guaranteed if Σ is PD.
    K = c * (a + 1) - b^2
    
    if abs(K) < 1e-12
        return zero(T)
    end

    # Primitive P(s) = (cs + b) / (K * sqrt(cs^2 + 2bs + a + 1))
    
    # Evaluate at s=1
    numer_1 = c + b
    denom_sqrt_1 = sqrt(c + 2*b + a + 1)
    term1 = numer_1 / (K * denom_sqrt_1)

    # Evaluate at s=0
    numer_0 = b
    denom_sqrt_0 = sqrt(a + 1)
    term0 = numer_0 / (K * denom_sqrt_0)
    
    integral_val = term1 - term0
    
    # 2D Normalization: r_d = (L / (π * sqrt(|Σ|))) * Integral
    L = norm(d)
    return (L / (T(π) * ctx.sqrt_det)) * integral_val
end

# Copy paste AD
function _compute_risk_density(
    ctx::CauchyContext{2,T}, 
    x0::AbstractVector, 
    xf::AbstractVector, 
    s::T, 
    mean::AbstractVector
) where {T}
    d, a, b, c = _get_rd_quadratic_coeffs(x0, xf, s, mean, ctx.sigma_inv)

    # Distance-based pruning (same logic as optimized Cauchy 2D path, see comment above).
    c < 1e-12 && return zero(T)

    # K is proportional to the discriminant. K > 0 is guaranteed if Σ is PD.
    K = c * (a + 1) - b^2
    
    if abs(K) < 1e-12
        return zero(T)
    end

    # Primitive P(s) = (cs + b) / (K * sqrt(cs^2 + 2bs + a + 1))
    
    # Evaluate at s=1
    numer_1 = c + b
    denom_sqrt_1 = sqrt(c + 2*b + a + 1)
    term1 = numer_1 / (K * denom_sqrt_1)

    # Evaluate at s=0
    numer_0 = b
    denom_sqrt_0 = sqrt(a + 1)
    term0 = numer_0 / (K * denom_sqrt_0)
    
    integral_val = term1 - term0
    
    # 2D Normalization: r_d = (L / (π * sqrt(|Σ|))) * Integral
    L = norm(d)
    return (L / (T(π) * ctx.sqrt_det)) * integral_val
end

# --- Cauchy Implementation N=3 ---
# PDF ∝ (1 + x'Σ⁻¹x)^(-2). Integral involves arctan.
function _compute_risk_density(
    ctx::CauchyContext{3,T}, 
    x0::AbstractVector, 
    xf::AbstractVector, 
    s::T, 
    mean::AbstractVector
) where {T}
    d, a, b, c = _get_rd_quadratic_coeffs(x0, xf, s, mean, ctx.sigma_inv)

    # Distance-based pruning: Cauchy 3D PDF ∝ (1 + r²)^(-2).
    # At a - b²/c = 100 (10σ-equivalent): (1 + 100)^(-2) ≈ 0.0001 -- negligible.
    c < 1e-12 && return zero(T)

    K = c * (a + 1) - b^2
    if abs(K) < 1e-12
        return zero(T)
    end

    sqrt_K = sqrt(K)
    
    # Primitive P(s) = (cs + b)/(2K * Q(s)) + (c)/(2K * sqrt(K)) * arctan((cs+b)/sqrt(K))
    # where Q(s) = cs^2 + 2bs + a + 1
    
    # --- Term 1: Rational Part ---
    # s = 1
    Q1 = c + 2*b + a + 1
    rat1 = (c + b) / (2 * K * Q1)
    
    # s = 0
    Q0 = a + 1
    rat0 = b / (2 * K * Q0)
    
    # --- Term 2: Arctan Part ---
    # Precompute factor
    atan_factor = c / (2 * K * sqrt_K)
    
    # s = 1
    atan1 = atan((c + b) / sqrt_K)
    
    # s = 0
    atan0 = atan(b / sqrt_K)
    
    integral_val = (rat1 - rat0) + atan_factor * (atan1 - atan0)

    # 3D Normalization: r_d = (2L / (π^2 * sqrt(|Σ|))) * Integral
    # Note the factor 2/π^2 derived from Γ(2)/(Γ(1/2) * π^(3/2)) * 2 (Risk Density definition)
    L = norm(d)
    return (2 * L / (T(π)^2 * ctx.sqrt_det)) * integral_val
end



# The risk density is twice the integral of the density along the path, so that it needs half the cross-section:
# half of the width 2r in the plane, half of the area πr² in space.
_cross_section(radius::T, ::Val{2}) where T = radius
_cross_section(radius::T, ::Val{3}) where T = T(π) * radius^2 / 2

function (cost::RDProb{N_OBS, N, T, C})(x0::S, xf::S) where {N_OBS, N, T, S <: SVector{N,T}, C}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N))
    end
    return total_risk
end

function (cost::RDRisk{N_OBS, N, T, C})(x0::S, xf::S) where {N_OBS, N, T, S <: AbstractVector{T}, C}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N)) * obs.severity
    end
    return total_risk
end

function (cost::RDProbHybrid{N_OBS, N, T, C})(x0::S, xf::S) where {N_OBS, N, T, S <: AbstractVector{T}, C}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N))
    end
    return total_risk + cost.λ * norm(x0 - xf)
end

## AD methods for Duals (ForwardDiff IIRC) (the only thing that is changed is V1 V2 type templating)
# Again for derivative
function (cost::RDProb{N_OBS, N, T, C})(x0::V1, xf::V2) where {N_OBS, N, T, V1<:AbstractVector, V2<:AbstractVector, C}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N))
    end
    return total_risk
end

# For derivative
function (cost::RDRisk{N_OBS, N, T, C})(x0::V1, xf::V2) where {N_OBS, N, T, V1<:AbstractVector, V2<:AbstractVector, C}
    total_risk = zero(T)
    for obs in cost.obstacles
        r = risk_density_single(x0, xf, one(T), obs)
        total_risk += r * _cross_section(obs.radius, Val(N)) * obs.severity
    end
    return total_risk
end

# For derivative
function (cost::RDProbHybrid{N_OBS, N, T, C})(x0::V1, xf::V2) where {N_OBS, N, T, V1<:AbstractVector, V2<:AbstractVector, C}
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
        _halfspace_collision_prob(xf, aj, bj, get_shape_matrix(obs))
    end
end

function (cost::CCProb{N_OBS, N, T, C})(x0::S, xf::S) where {N_OBS, N, T, S <: AbstractVector{T}, C}
    return mapreduce(+, zip(cost.obstacles, cost.polytopes)) do (obs, poly)
        _obstacle_collision_prob(xf, obs, poly)
    end
end

mutable struct InverseCostProblem{C <: RiskCosts, S <: SVector, T}
    cost_function::C
    x0::S
    xf_dir::S # Pre-calculate the direction vector (xf - x0)
    max_cost::T
    best_s::T
    best_res::T
end

# Make the struct callable, matching the signature needed by the SciML solver.
# The `_` is for the unused parameters `p`.
function (p::InverseCostProblem)(s, _)
    # We solve for s[1], which is the fraction along the direction vector
    x_new = p.x0 + p.xf_dir * s

    residual = p.cost_function(p.x0, x_new) - p.max_cost
    
    val_s = SciMLBase.value(s)
    val_res = SciMLBase.value(residual)
    
    # Logic: If we are feasible (res <= 0) and better than previous best feasible
    if val_res <= 0 && val_res > p.best_res
        p.best_s = val_s
        p.best_res = val_res
    end
    
    return residual
end


function inverse_problem(cost::C, x0::S, xf::S, max_cost::T, guess::T=T(0.9)) where {C<:RiskCosts, T, S<:AbstractVector{T}}
    f = InverseCostProblem(cost, x0, xf - x0, max_cost, T(NaN), T(-Inf))

    nlf  = NonlinearFunction{false}(f)
    prob = NonlinearProblem{false}(nlf, guess)  # explicitly OOP

    sol = solve(prob, SimpleHalley(); abstol=T(1e-6), maxiters=100)

    s_sol = SciMLBase.successful_retcode(sol.retcode) ? sol.u : f.best_s
    return T(s_sol)
end



# --- STEERING LOGIC ---


"""
    steer_towards(bvp, x0, xf, max_dist, cost_bound) -> (x_new, cost)

Computes a new state `x_new` by steering from `x0` towards `xf`, respecting
both a maximum Euclidean distance `max_dist` and a maximum cost `cost_bound`.
"""
function steer_towards(bvp::SteeringBVP{<:Any, <:EuclideanLength}, x0::S, xf::S, max_dist::T, ::T, to::Union{TimerOutput, Nothing}=nothing)  where {T,S <: AbstractVector{T}}
    dist = norm(x0 - xf)
    x_new = dist > max_dist ? x0 + (xf - x0) * (max_dist / dist) : xf
    cost = bvp.cost(x0, x_new)
    return x_new, cost
end

# A bicycle follows its shortest path towards `xf` for at most `max_dist`.
function steer_towards(bvp::SteeringBVP{<:BicycleDynamics, <:EuclideanLength}, x0::SVector{3, T}, xf::SVector{3, T}, max_dist::T, ::T, to::Union{TimerOutput, Nothing}=nothing) where {T}
	path = truncate_path(steer(bvp.dynamics, x0, xf), max_dist)
	return end_pose(x0, path), path_length(path)
end

function steer_towards(bvp::SteeringBVP{D, C, SC}, x0::S, xf::S, max_dist::T, cost_bound::T, to::Union{TimerOutput, Nothing}=nothing) where {D, C<:RiskCosts, SC, T, S<:AbstractVector{T}}
    dist = norm(x0 - xf)
    xf_truncated = dist > max_dist ? x0 + (xf - x0) * (max_dist / dist) : xf

    cost_full = @maybe_timeit to "Steer: Cost Eval" bvp.cost(x0, xf_truncated) ::T

    if cost_full <= cost_bound
        return xf_truncated, cost_full
    end

    # Cost exceeds bound — solve the inverse problem to find the max feasible step
    s = @maybe_timeit to "Steer: Inverse Problem" inverse_problem(bvp.cost, x0, xf_truncated, cost_bound, cost_bound / cost_full) ::T
    s_safe = isnan(s) ? zero(T) : clamp(s, zero(T), one(T))
    x_new = x0 + (xf_truncated - x0) * s_safe

    # Recompute cost for the shortened segment. The inverse solver targets cost_bound
    # but solver tolerance means exact cost may differ slightly. The caller (RRT*)
    # typically recomputes the edge cost anyway during choose_best_parent, so this
    # is mainly for correctness of the returned value.
    final_cost = @maybe_timeit to "Steer: Cost Eval" bvp.cost(x0, x_new) ::T
    return x_new, final_cost
end

end