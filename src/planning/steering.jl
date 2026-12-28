"""
Edges of a planner: what an edge costs, and how far to go from one state towards another.
"""
module Steering

using ..Dynamics
using ..RiskComputation
using ..RiskCostsDefinitions
using ..TimingMacros
using LinearAlgebra
using StaticArrays
using TimerOutputs
using TimerOutputs: TimerOutput

export steer_towards, step_for_cost

# --- Cost of an edge ---

(bvp::SteeringBVP)(x0::S, xf::S) where {S <: AbstractVector{<:Number}} = bvp.cost(x0, xf)
(::EuclideanLength)(x0::S, xf::S) where {S <: AbstractVector{<:Number}} = norm(x0 - xf)
"Length of the shortest path that the bicycle can drive between two poses."
(bvp::SteeringBVP{<:BicycleDynamics, EuclideanLength})(x0::SVector{3, T}, xf::SVector{3, T}) where {T} = path_length(steer(bvp.dynamics, x0, xf))

# --- Step towards a state ---

"""
	steer_towards(bvp, x0, xf, max_dist, cost_bound, timer = nothing) -> (x_new, cost)

State on the way from `x0` to `xf`, at most `max_dist` away and with an edge that costs at most `cost_bound`. A bound on
a length has no effect beyond `max_dist`.
"""
function steer_towards(bvp::SteeringBVP{<:Any, <:EuclideanLength}, x0::S, xf::S, max_dist::T, ::T, to::Union{TimerOutput, Nothing} = nothing) where {T, S <: AbstractVector{T}}
	x_new = _shorten(x0, xf, max_dist)
	return x_new, bvp.cost(x0, x_new)
end

# A bicycle follows its shortest path towards `xf` for at most `max_dist`.
function steer_towards(bvp::SteeringBVP{<:BicycleDynamics, <:EuclideanLength}, x0::SVector{3, T}, xf::SVector{3, T}, max_dist::T, ::T, to::Union{TimerOutput, Nothing} = nothing) where {T}
	path = truncate_path(steer(bvp.dynamics, x0, xf), max_dist)
	return end_pose(x0, path), path_length(path)
end

function steer_towards(bvp::SteeringBVP{<:Any, <:RiskCosts}, x0::S, xf::S, max_dist::T, cost_bound::T, to::Union{TimerOutput, Nothing} = nothing) where {T, S <: AbstractVector{T}}
	x_full = _shorten(x0, xf, max_dist)
	cost_full = @maybe_timeit to "Steer: Cost Eval" bvp.cost(x0, x_full)::T
	cost_full <= cost_bound && return x_full, cost_full
	s = @maybe_timeit to "Steer: Inverse Problem" step_for_cost(bvp.cost, x0, x_full, cost_bound, cost_full)::T
	x_new = x0 + (x_full - x0) * s
	return x_new, (@maybe_timeit to "Steer: Cost Eval" bvp.cost(x0, x_new)::T)
end

function _shorten(x0, xf, max_dist)
	dist = norm(x0 - xf)
	return dist > max_dist ? x0 + (xf - x0) * (max_dist / dist) : xf
end

"""
	step_for_cost(cost, x0, xf, target, full = cost(x0, xf); rtol = 1e-6)

Largest known fraction `s` of the edge from `x0` to `xf` that costs at most `target`, within `rtol`. A Risk Density cost
grows along the edge at a known rate, so Newton steps converge fast. They are kept inside a bracket and replaced by a
bisection when they leave it, which cannot fail.
"""
function step_for_cost(cost, x0::SVector{N, T}, xf::SVector{N, T}, target::T, full::T = cost(x0, xf); rtol = T(1e-6)) where {N, T}
	full <= target && return one(T)
	d = xf - x0
	len = norm(d)
	lo, hi = zero(T), one(T)
	s = clamp(target / full, lo, hi)
	for _ in 1:60
		x = x0 + d * s
		excess = cost(x0, x) - target
		if excess > 0
			hi = s
		else
			lo = s
			excess >= -rtol * abs(target) && break
		end
		# aim a little below the target, so that the search ends on the allowed side
		newton = s - (excess + rtol * abs(target) / 2) / (_rate(cost, x) * len)
		s = lo < newton < hi ? newton : (lo + hi) / 2
	end
	return lo
end
_rate(cost::Union{RDProb, RDRisk, RDProbHybrid}, x) = cost_rate(cost, x)
_rate(cost, x) = convert(eltype(x), NaN) # unknown: bisection only

end # module Steering
