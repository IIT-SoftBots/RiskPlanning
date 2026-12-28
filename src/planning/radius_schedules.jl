"How the connection radius of a planner changes with the number of samples."
module RadiusSchedules

using SpecialFunctions: gamma

export constant_radius_fn, shrinking_radius_fn, linear_decay_fn, exponential_decay_fn
export bit_ait_rgg_radius_fn, bit_constant_radius_fn, bit_rgg_radius_fn, ait_constant_radius_fn, ait_rgg_radius_fn
export OptimalRadius, NearOptimalRadius
export compute_radius

"""
    constant_radius_fn(gamma, n_total, n_current, dim)

A radius computer that returns a constant factor, ignoring the search progress.
This maintains the original behavior. `gamma` is used as the fixed factor.
"""
constant_radius_fn(gamma, n_total, n_current, dim) = gamma

"""
    shrinking_radius_fn(gamma, n_total, n_current, dim)

A radius computer that returns a shrinking factor based on the RRT* formula,
adapted as a heuristic for the Euclidean search space. Whether the exponent `1/dim` is enough for RRT* to converge to
the best path is open; `OptimalRadius` is proved.
"""
function shrinking_radius_fn(gamma, n_total, n_current, dim)
    # Use n_current + 1 to avoid log(1) = 0 on the first iteration
    return gamma * (log(n_current + 1) / (n_current + 1))^(1/dim)
end

"""
    linear_decay_fn(gamma, n_total, n_current, dim; min_factor=0.1)

A radius computer that decays the radius factor linearly from `gamma` at the
start of the search to `gamma * min_factor` at the end.
"""
function linear_decay_fn(gamma, n_total, n_current, dim; min_factor=0.1)
    progress = n_current / n_total
    scale = 1.0 - progress * (1.0 - min_factor)
    return gamma * scale
end

"""
    exponential_decay_fn(gamma, n_total, n_current, dim; min_factor=0.1, decay_rate=5.0)

A radius computer that decays exponentially from `gamma` towards a minimum value.
The `decay_rate` controls the speed of the decay. With a minimum of zero, neighbourhoods become empty and the tree keeps
its detours.
"""
function exponential_decay_fn(gamma, n_total, n_current, dim; min_factor=0.1, decay_rate=5.0)
    start_factor = gamma
    end_factor = gamma * min_factor
    progress = n_current / n_total

    scale = end_factor + (start_factor - end_factor) * exp(-decay_rate * progress)
    return scale
end

# --- Schedules with a proof for RRT* ---

"""
	OptimalRadius(start = 1000)

Fixed radius for the first `start` samples, then shrinking like `n^(-1/(d+2))`, with `d` the number of sampled
dimensions. RRT* converges to the best path for every `start` and every radius: a poor choice costs time only.

In the notation of the paper this is `min(ϱ_max, γ n^(-1/(d+2)))`, with `ϱ_max` the `search_radius_factor` of the
planner and `γ = ϱ_max start^(1/(d+2))`.
"""
struct OptimalRadius <: Function
	start::Int
	OptimalRadius(start::Integer = 1000) = (_check_start(start); new(start))
end
(r::OptimalRadius)(radius, n_total, n_current, dim) = radius * min(1, r.start / max(n_current, 1))^(1 / (dim + 2))

"""
	NearOptimalRadius(start = 1000)

Fixed radius for the first `start` samples, then shrinking like `(log(n) / n)^(1/(d+1))`. Fewer neighbours than
`OptimalRadius`, but the limit is only within some `ε` of the best path, and `ε` is small only if the constant is large.
"""
struct NearOptimalRadius <: Function
	start::Int
	NearOptimalRadius(start::Integer = 1000) = (_check_start(start); new(start))
end
function (r::NearOptimalRadius)(radius, n_total, n_current, dim)
	n_current <= r.start && return radius
	return radius * (log(n_current) / n_current * r.start / log(r.start))^(1 / (dim + 1))
end
# log(n) / n decreases from n = 3 on
_check_start(start) = start >= 3 || throw(ArgumentError("The radius can shrink from the third sample at the earliest."))
Base.show(io::IO, r::Union{OptimalRadius, NearOptimalRadius}) = print(io, nameof(typeof(r)), "(", r.start, ")")

# --- Random geometric graphs (BIT*, AIT*) ---

@inline unit_ball_measure(dim::Int) = pi^(dim / 2) / gamma(dim / 2 + 1)
@inline workspace_measure(workspace) = prod(workspace.hi - workspace.lo)

"""
	bit_ait_rgg_radius_fn(eta, n_total, n_current, dim, measure)

Radius-disc random-geometric-graph schedule used by BIT*/AIT* theory. See:
BIT*: https://arxiv.org/abs/1405.5848
AIT*: https://arxiv.org/abs/2002.06599
"""
function bit_ait_rgg_radius_fn(eta, n_total, n_current, dim, measure)
	T = typeof(float(eta))
	q = max(n_current, 2)
	zeta = unit_ball_measure(dim)
	return T(eta) * T(2) * (one(T) + one(T) / T(dim))^(one(T) / T(dim)) *
		(T(measure) / T(zeta))^(one(T) / T(dim)) * (log(T(q)) / T(q))^(one(T) / T(dim))
end

function compute_radius(radius_computer, eta, n_total::Int, n_current::Int, dim::Int, workspace)
	measure = workspace_measure(workspace)
	if applicable(radius_computer, eta, n_total, n_current, dim, measure)
		return radius_computer(eta, n_total, n_current, dim, measure)
	end
	return radius_computer(eta, n_total, n_current, dim)
end

const bit_constant_radius_fn = constant_radius_fn
const ait_constant_radius_fn = constant_radius_fn
const bit_rgg_radius_fn = bit_ait_rgg_radius_fn
const ait_rgg_radius_fn = bit_ait_rgg_radius_fn

end # module RadiusSchedules
