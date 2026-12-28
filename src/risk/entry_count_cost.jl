"Entry count as the cost of a planner edge. States are `(x, y, t)`: position and time."
module EntryCountCosts

using ..Geometry
using ..Dynamics
using ..ErrorModels
using ..Scenes
using ..EntryCount
using ..GaussianIntegrals: _nodes
using StaticArrays

export EntryCountCost, entry_count, SpaceTimeSteering

"What the cost needs to know about one obstacle: boundary of the collision set, nominal motion, error, severity."
struct Target{B <: Boundary, M <: LinearMotion, E <: AbstractErrorModel, T}
	boundary::B
	motion::M
	error::E
	severity::T
end

"""
	EntryCountCost(scene, λ = 0; rule = UpperBound(), nodes = Val(4), corner_sides = 2)

Expected number of entries on a straight edge between two states `(x, y, t)`, weighted by the severity of each
obstacle, plus `λ` times the duration. `nodes` is the number of Gauss points in time.
"""
struct EntryCountCost{K, E <: AbstractErrorModel, O <: Tuple, T, R <: AbstractSideRule} <: CostFunctional
	robot_error::E
	targets::O
	λ::T
	rule::R
	EntryCountCost{K}(e::E, o::O, λ::T, rule::R) where {K, E, O, T, R} = new{K, E, O, T, R}(e, o, λ, rule)
end
function EntryCountCost(scene::Scene, λ = 0.0; rule = UpperBound(), nodes::Val{K} = Val(4), corner_sides = 2) where {K}
	targets = map(scene.obstacles) do o
		Target(Boundary(minkowski_difference(scene.robot.shape, o.shape); corner_sides), o.motion, o.error, o.severity)
	end
	return EntryCountCost{K}(scene.robot.error, targets, λ, rule)
end

@inline function _edge_entries(cost::EntryCountCost{K}, o::Target, x0, v, t0, dt) where {K}
	x, w = _nodes(Val(K))
	r = zero(t0)
	dg = v - o.motion.velocity
	for i in 1:K
		t = t0 + x[i] * dt
		g = x0 + v * (x[i] * dt) - nominal_position(o.motion, t)
		r += w[i] * entry_rate(cost.rule, joint_covariance(cost.robot_error, o.error, t), o.boundary, g, dg)
	end
	return r * dt
end

function (cost::EntryCountCost)(x0::SVector{3}, xf::SVector{3})
	dt = xf[3] - x0[3]
	dt > 0 || return oftype(dt, Inf)
	p, q = SVector(x0[1], x0[2]), SVector(xf[1], xf[2])
	v = (q - p) / dt
	return cost.λ * dt + sum(map(o -> o.severity * _edge_entries(cost, o, p, v, x0[3], dt), cost.targets))
end

"Expected entries along a path of states `(x, y, t)`, without the time term."
entry_count(cost::EntryCountCost, path) = sum(cost(path[i], path[i + 1]) - cost.λ * (path[i + 1][3] - path[i][3]) for i in 1:(length(path) - 1))

SpaceTimeSteering(cost::CostFunctional, vmax, reach) = SteeringBVP(SingleIntegratorDynamics{2}(), cost, BoundedSpeed(vmax, reach))

end # module EntryCountCosts
