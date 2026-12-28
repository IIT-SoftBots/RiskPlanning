"How the connection radius of a planner changes with the number of samples."
module RadiusSchedules

using SpecialFunctions: gamma

export constant_radius_fn, shrinking_radius_fn, linear_decay_fn, exponential_decay_fn
export bit_ait_rgg_radius_fn, bit_constant_radius_fn, bit_rgg_radius_fn, ait_constant_radius_fn, ait_rgg_radius_fn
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
adapted as a heuristic for the Euclidean search space.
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
The `decay_rate` controls the speed of the decay.
"""
function exponential_decay_fn(gamma, n_total, n_current, dim; min_factor=0.1, decay_rate=5.0)
    start_factor = gamma
    end_factor = gamma * min_factor
    progress = n_current / n_total

    scale = end_factor + (start_factor - end_factor) * exp(-decay_rate * progress)
    return scale
end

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
