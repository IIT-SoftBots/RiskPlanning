"""
Risk of a straight edge, in closed form: Risk Density for Gaussian and Cauchy obstacles, and chance constraints.
"""
module RiskComputation

using ..RiskCostsDefinitions
using LinearAlgebra
using SLEEFPirates
using SpecialFunctions
using StaticArrays

export cost_rate, halfspace_bound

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

function _get_normalization_coeffs(ctx::GaussianContext{2,T,4}) where {T}

    pinorm = sqrt(T(pi))
    twonorm = T(1)

    return pinorm, twonorm
end

_get_normalization_coeffs(ctx::GaussianContext{3,T,9}) where {T} = (T(pi), sqrt(T(2)))

_get_normalization_coeffs(ctx::GaussianContext{N,T,M}) where {T, N, M} = (sqrt(T(pi)^(N-1)), sqrt(T(2)^(N-2)))

"""
    risk_density_single(x0, xf, s, obs)

Risk density of one obstacle along the straight edge from `x0` to `x0 + s (xf - x0)`: twice the integral of the density
of its position, in closed form for each distribution context.
"""
risk_density_single(x0::V, xf::V, s::T, obs::UncertainObstacle{N,T}) where {N, T, V <: SVector{N,T}} =
    _compute_risk_density(obs.context, x0, xf, s, obs.mean)

# --- Gaussian ---
# SLEEFPirates and fast_erf, for maximum performance during planning.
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

# --- Cauchy Implementation N=3 ---
# PDF ∝ (1 + x'Σ⁻¹x)^(-2). Integral involves arctan.
function _compute_risk_density(
    ctx::CauchyContext{3,T}, 
    x0::S, 
    xf::S, 
    s::T, 
    mean::S
) where {T, S <: SVector{3,T}}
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

# --- Cost of an edge ---

# The risk density is twice the integral of the density along the path, so that it needs half the cross-section:
# half of the width 2r in the plane, half of the area πr² in space.
_cross_section(radius::T, ::Val{2}) where T = radius
_cross_section(radius::T, ::Val{3}) where T = T(π) * radius^2 / 2


"Risk of the straight edge from `x0` to `xf`: the first-order collision probability with each obstacle, weighted and added up."
function _edge_risk(cost, x0::S, xf::S) where {N, T, S <: SVector{N,T}}
    total_risk = zero(T)
    for obs in cost.obstacles
        total_risk += risk_density_single(x0, xf, one(T), obs) * _cross_section(obs.radius, Val(N)) * _weight(cost, obs)
    end
    return total_risk
end
(cost::RDProb{N_OBS, N, T})(x0::S, xf::S) where {N_OBS, N, T, S <: SVector{N,T}} = _edge_risk(cost, x0, xf)
(cost::RDRisk{N_OBS, N, T})(x0::S, xf::S) where {N_OBS, N, T, S <: SVector{N,T}} = _edge_risk(cost, x0, xf)
(cost::RDProbHybrid{N_OBS, N, T})(x0::S, xf::S) where {N_OBS, N, T, S <: SVector{N,T}} = _edge_risk(cost, x0, xf) + cost.λ * norm(x0 - xf)

# --- Rate along a path ---

"Probability density of the obstacle position at `x`."
_position_density(ctx::GaussianContext{N,T}, x) where {N,T} = exp(-dot(x, ctx.covariance_inv * x) / 2) / (sqrt(T(2π))^N * ctx.sqrt_det_cov)
_position_density(ctx::CauchyContext{2,T}, x) where {T} = (1 + dot(x, ctx.sigma_inv * x))^(-T(1.5)) / (T(2π) * ctx.sqrt_det)
_position_density(ctx::CauchyContext{3,T}, x) where {T} = (1 + dot(x, ctx.sigma_inv * x))^(-2) / (T(π)^2 * ctx.sqrt_det)

_weight(::Union{RDProb,RDProbHybrid}, obs) = one(obs.severity)
_weight(::RDRisk, obs) = obs.severity
_length_weight(cost) = zero(first(cost.obstacles).radius)
_length_weight(cost::RDProbHybrid) = cost.λ

"""
    cost_rate(cost, x)

Growth of the cost per unit length for a path that passes through `x`: the derivative of the edge cost by the position
of its end. It is positive, so the cost grows along every straight edge.
"""
cost_rate(cost::Union{RDProb,RDRisk,RDProbHybrid}, x::SVector{N}) where {N} =
	_length_weight(cost) + sum(o -> 2 * _weight(cost, o) * _cross_section(o.radius, Val(N)) * _position_density(o.context, x - o.mean), cost.obstacles)

# --- Chance constraints ---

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

"""
    halfspace_bound(obstacles, x)

Bound on the probability that a point at `x` lies in any of the uncertain balls. Each ball is replaced by the half-space
that touches it at the point closest to `x`, and the probabilities of the half-spaces add up (Boole).
"""
function halfspace_bound(obstacles, x::SVector)
	total = 0.0
	for obs in obstacles
		gap = obs.mean - x
		distance = norm(gap)
		n = gap / distance
		variance = dot(n, get_shape_matrix(obs) * n) # of the distance to the plane
		total += 0.5 * (1.0 - erf((distance - obs.radius) / (sqrt(2 * variance) + 1e-9)))
	end
	return total
end

end # module RiskComputation
