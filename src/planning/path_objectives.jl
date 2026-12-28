"What a whole path is worth, from the cost of its edges and its duration."
module PathObjectives

export AbstractPathObjective, EdgeCosts, SoftRiskLimit, path_value

"How to judge a path from `accumulated`, the sum of its edge costs, and from its duration. Must not decrease with either."
abstract type AbstractPathObjective end

"The sum of the edge costs."
struct EdgeCosts <: AbstractPathObjective end

"""
	SoftRiskLimit(limit; steepness = 10.0, time_weight = 0.01)

Soft chance constraint on the whole path. With the expected entries `N` and the duration `T`, a path costs

	N + time_weight * (T + steepness * max(0, N / limit - 1))

so exceeding the limit by 100 % is as bad as `steepness` more seconds. Below the limit this is the usual cost. The corner
at the limit is rounded over 5 % of it, for the gradients of the refinement.

The edges must cost the expected entries alone: use `EntryCountCost(scene)`, without its `λ`. The collision probability is
at most `N` plus the probability of starting in collision, which no path can change.
"""
struct SoftRiskLimit{T} <: AbstractPathObjective
	limit::T
	steepness::T
	time_weight::T
	function SoftRiskLimit(limit; steepness = 10.0, time_weight = 0.01)
		limit > 0 && steepness >= 0 && time_weight >= 0 || throw(ArgumentError("the limit must be positive, steepness and time_weight not negative"))
		values = promote(float(limit), float(steepness), float(time_weight))
		return new{eltype(values)}(values...)
	end
end
const ROUNDING = 0.05

"Value of a path, to be minimised."
path_value(::EdgeCosts, accumulated, duration) = accumulated
function path_value(o::SoftRiskLimit, entries, duration)
	x = (entries / o.limit - 1) / ROUNDING
	excess = ROUNDING * (max(x, zero(x)) + log1p(exp(-abs(x))))
	return entries + o.time_weight * (duration + o.steepness * excess)
end

"Derivatives of `path_value` by the accumulated cost, given as a function, and by the duration."
slopes(::EdgeCosts, accumulated, duration) = (one(duration), zero(duration))
function slopes(o::SoftRiskLimit, accumulated, duration)
	x = (accumulated() / o.limit - 1) / ROUNDING
	return 1 + o.time_weight * o.steepness / o.limit / (1 + exp(-x)), o.time_weight
end

end # module PathObjectives
