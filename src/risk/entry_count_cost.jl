"Entry count as the cost of a planner edge. States are `(x, y, t)`: position and time."
module EntryCountCosts

using ..Geometry
using ..Dynamics
using ..ErrorModels
using ..Scenes
using ..EntryCount
using ..GaussianIntegrals: _nodes
using LinearAlgebra
using StaticArrays

export EntryCountCost, entry_count, SpaceTimeSteering

"""
A target whose density is below `exp(-NEGLIGIBLE)` of its peak everywhere on the collision set is left out of an edge.
The flux of a side is at most that density times the side length and the closing speed, so the omitted entries are of
order `1e-17` per obstacle and second.
"""
const NEGLIGIBLE = 40.0

"The joint covariance of robot and obstacle when it does not change in time, and what every side needs from it."
struct FixedLaw{T, S}
	cov::JointCovariance{T}
	sides::S # SVector of SideConstants
	λmin::T # smallest eigenvalue of the position precision
end

"What the cost needs to know about one obstacle: boundary of the collision set, nominal motion, error, severity."
struct Target{B <: Boundary, M <: LinearMotion, E <: AbstractErrorModel, T, G, F <: Union{Nothing, FixedLaw}}
	boundary::B
	motion::M
	error::E
	severity::T
	sides::G # SVector of SideGeometry
	reach::T # largest distance from the reference point to the boundary
	fixed::F # `nothing` when the covariance changes in time
end

"""
	EntryCountCost(scene, λ = 0; rule = UpperBound(), nodes = Val(4), corner_sides = 2)

Expected number of entries on a straight edge between two states `(x, y, t)`, weighted by the severity of each
obstacle, plus `λ` times the duration. `nodes` is the number of Gauss points in time.

Everything that depends on the shapes alone, and on the covariance when robot and obstacle errors do not change in time,
is computed here once. An obstacle far from the edge in units of its standard deviation is skipped (`NEGLIGIBLE`).
"""
struct EntryCountCost{K, E <: AbstractErrorModel, O <: Tuple, T, R <: AbstractSideRule} <: CostFunctional
	robot_error::E
	targets::O
	λ::T
	rule::R
	EntryCountCost{K}(e::E, o::O, λ::T, rule::R) where {K, E, O, T, R} = new{K, E, O, T, R}(e, o, λ, rule)
end
function EntryCountCost(scene::Scene, λ = 0.0; rule = UpperBound(), nodes::Val{K} = Val(4), corner_sides = 2) where {K}
	targets = map(o -> _target(scene.robot, o, corner_sides), scene.obstacles)
	return EntryCountCost{K}(scene.robot.error, targets, λ, rule)
end

function _target(robot, o, corner_sides)
	boundary = Boundary(minkowski_difference(robot.shape, o.shape); corner_sides)
	sides = map(s -> SideGeometry(s[1], s[2]), boundary.sides)
	reach = maximum(s -> max(norm(s[1]), norm(s[2])), boundary.sides)
	fixed = has_constant_moments(robot.error) && has_constant_moments(o.error) ? _fixed_law(joint_covariance(robot.error, o.error, 0.0), sides) : nothing
	return Target(boundary, o.motion, o.error, o.severity, sides, reach, fixed)
end
_fixed_law(cov, sides) = FixedLaw(cov, map(s -> SideConstants(cov, s), sides), _smallest_eigenvalue(cov.ww_inv))

"Smallest eigenvalue of a symmetric 2×2 matrix."
function _smallest_eigenvalue(P::SMatrix{2, 2})
	h, d = (P[1, 1] + P[2, 2]) / 2, (P[1, 1] - P[2, 2]) / 2
	return h - sqrt(d^2 + P[1, 2]^2)
end

"Is the density below `exp(-NEGLIGIBLE)` everywhere within `reach` of the relative position `g`?"
@inline function _negligible(g, reach, λmin)
	gap = norm(g) - reach
	return gap > 0 && λmin * gap^2 > 2 * NEGLIGIBLE
end

@inline function _edge_entries(cost::EntryCountCost{K}, o::Target, x0, v, t0, dt) where {K}
	x, w = _nodes(Val(K))
	r = zero(t0)
	dg = v - o.motion.velocity
	for i in 1:K
		t = t0 + x[i] * dt
		g = x0 + v * (x[i] * dt) - nominal_position(o.motion, t)
		r += w[i] * _target_rate(cost, o, o.fixed, g, dg, t)
	end
	return r * dt
end

@inline function _target_rate(cost::EntryCountCost, o::Target, law::FixedLaw, g, dg, t)
	_negligible(g, o.reach, law.λmin) && return zero(eltype(g))
	return _sides_rate(cost.rule, law.cov, law.sides, o, g, dg)
end
@inline function _target_rate(cost::EntryCountCost, o::Target, ::Nothing, g, dg, t)
	cov = joint_covariance(cost.robot_error, o.error, t)
	_negligible(g, o.reach, _smallest_eigenvalue(cov.ww_inv)) && return zero(eltype(g))
	return _sides_rate(cost.rule, cov, map(s -> SideConstants(cov, s), o.sides), o, g, dg)
end

@inline function _sides_rate(rule::AbstractSideRule, cov, constants, o::Target, g, dg)
	r = zero(eltype(g))
	for i in eachindex(o.sides)
		r += side_flux(rule, constants[i], o.sides[i], g, dg)
	end
	return r
end
# Risk Density does not integrate along the sides.
@inline _sides_rate(rule::FirstOrder, cov, constants, o::Target, g, dg) = entry_rate(rule, cov, o.boundary, g, dg)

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
