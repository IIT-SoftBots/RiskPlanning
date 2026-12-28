"What a whole path is worth, from the cost of its edges and its duration."
module PathObjectives

export AbstractPathObjective, EdgeCosts, WeightedTime, SoftRiskLimit, path_value

"How to judge a path from `accumulated`, the sum of its edge costs, and from its duration. Must not decrease with either."
abstract type AbstractPathObjective end

"The sum of the edge costs."
struct EdgeCosts <: AbstractPathObjective end

"""
	WeightedTime(weight = 0.01)

Expected entries plus `weight` per second of travel: with `0.01`, one second is worth 1 % of expected entries.
"""
struct WeightedTime <: AbstractPathObjective
	weight::Float64
end
WeightedTime() = WeightedTime(0.01)

"""
	SoftRiskLimit(limit; steepness = 10.0)

Soft chance constraint on the whole path: the fastest path whose expected entries `N` stay about below `limit`. With the
duration `T`, a path is worth

	T + steepness * max(0, N / limit - 1)

in seconds, so exceeding the limit by 100 % is as bad as `steepness` more seconds. Below the limit less risk is worth
nothing. The corner at the limit is rounded over 5 % of it, for the gradients of the refinement. With `limit = Inf` the
risk does not count at all.

The edges must cost the expected entries alone: use `EntryCountCost(scene)`, without its `λ`. The collision probability is
at most `N` plus the probability of starting in collision, which no path can change.
"""
struct SoftRiskLimit{T} <: AbstractPathObjective
	limit::T
	steepness::T
	function SoftRiskLimit(limit; steepness = 10.0)
		limit > 0 && steepness >= 0 || throw(ArgumentError("the limit must be positive and the steepness not negative"))
		values = promote(float(limit), float(steepness))
		return new{eltype(values)}(values...)
	end
end
const ROUNDING = 0.05

"Value of a path, to be minimised."
path_value(::EdgeCosts, accumulated, duration) = accumulated
path_value(o::WeightedTime, entries, duration) = entries + o.weight * duration
function path_value(o::SoftRiskLimit, entries, duration)
	x = (entries / o.limit - 1) / ROUNDING
	return duration + o.steepness * ROUNDING * (max(x, zero(x)) + log1p(exp(-abs(x))))
end

"Derivatives of `path_value` by the accumulated cost, given as a function, and by the duration."
slopes(::EdgeCosts, accumulated, duration) = (one(duration), zero(duration))
slopes(o::WeightedTime, accumulated, duration) = (one(duration), o.weight)
function slopes(o::SoftRiskLimit, accumulated, duration)
	x = (accumulated() / o.limit - 1) / ROUNDING
	return o.steepness / o.limit / (1 + exp(-x)), one(duration)
end

"""
Factor that brings a value to the scale of expected entries plus `0.01` per second, for which the penalties of the
refinement (speed limit, smoothness) are chosen.
"""
refinement_scale(::Union{EdgeCosts, WeightedTime}) = 1.0
refinement_scale(::SoftRiskLimit) = 0.01

end # module PathObjectives
