"Entry count as the cost of a planner edge. States are `(x, y, t)`: position and time."
module EntryCountCosts

using ..Geometry
using ..Dynamics
using ..ErrorModels
using ..Scenes
using ..EntryCount
using ..GaussianIntegrals
using ForwardDiff: ForwardDiff, Dual
using LinearAlgebra
using StaticArrays

export EntryCountCost, entry_count, collision_bound, SpaceTimeSteering

"""
A target whose density is below `exp(-NEGLIGIBLE)` of its peak everywhere on the collision set is left out of an edge.
The flux of a side is at most that density times the side length and the closing speed, so the omitted entries are of
order `1e-17` per obstacle and second.
"""
const NEGLIGIBLE = 40.0

"The joint covariance of robot and obstacle when it does not change in time, and what follows from it for every relative path."
struct FixedLaw{C <: JointCovariance, S, T}
	cov::C
	constants::S
	precision::T
end
FixedLaw(rule::AbstractSideRule, cov::JointCovariance, boundary::Boundary) = FixedLaw(cov, side_constants(rule, cov, boundary), smallest_precision(cov))
"Smallest eigenvalue of the inverse covariance of the position."
@inline function smallest_precision(cov::JointCovariance)
	P = cov.ww_inv
	h, d = (P[1, 1] + P[2, 2]) / 2, (P[1, 1] - P[2, 2]) / 2
	return h - sqrt(d^2 + P[1, 2]^2)
end

"What the cost needs to know about one obstacle."
struct Target{B <: Boundary, M <: LinearMotion, E <: AbstractErrorModel, T, F <: Union{Nothing, FixedLaw}}
	boundary::B # of the collision set
	motion::M
	error::E
	severity::T
	reach::T # largest distance from the reference point to the boundary
	fixed::F # the law if it does not change in time, else `nothing`
end
function Target(rule::AbstractSideRule, robot::Robot, o::Obstacle, corner_sides)
	set = minkowski_difference(robot.shape, o.shape)
	boundary = Boundary(set; corner_sides)
	reach = maximum(s -> max(norm(s.x0), norm(s.x0 + s.l * s.τ)), boundary.sides)
	constant = has_constant_moments(robot.error) && has_constant_moments(o.error)
	fixed = constant ? FixedLaw(rule, joint_covariance(robot.error, o.error, 0.0), boundary) : nothing
	return Target(boundary, o.motion, o.error, o.severity, reach, fixed)
end

"""
	EntryCountCost(scene, λ = 0; rule = UpperBound(), nodes = Val(4), step = 1.0, corner_sides = 2)

Expected number of entries on a straight edge between two states `(x, y, t)`, weighted by the severity of each
obstacle, plus `λ` times the duration. The time of an edge is cut into pieces of at most `step` seconds with `nodes` Gauss points each.
A fixed number of points per edge, as before, was up to 38 % too low on edges of 3 s: the robot passed between two points.

Everything that depends on the shapes alone, and on the covariance when robot and obstacle errors do not change in time,
is computed here once. An obstacle far from the edge in units of its standard deviation is skipped (`NEGLIGIBLE`).
"""
struct EntryCountCost{K, E <: AbstractErrorModel, O <: Tuple, T, R <: AbstractSideRule} <: CostFunctional
	robot_error::E
	targets::O
	λ::T
	rule::R
	step::T
	EntryCountCost{K}(e::E, o::O, λ::T, rule::R, step::T) where {K, E, O, T, R} = new{K, E, O, T, R}(e, o, λ, rule, step)
end
function EntryCountCost(scene::Scene, λ = 0.0; rule = UpperBound(), nodes::Val{K} = Val(4), step = 1.0, corner_sides = 2) where {K}
	targets = map(o -> Target(rule, scene.robot, o, corner_sides), scene.obstacles)
	return EntryCountCost{K}(scene.robot.error, targets, float(λ), rule, oftype(float(λ), step))
end

"Expected entries into one obstacle on an edge that starts at `x0` at time `t0` and is driven with velocity `v`."
@inline function _edge_entries(cost::EntryCountCost{K}, o::Target, x0, v, t0, dt) where {K}
	x, w = gauss_nodes(Val(K))
	r = zero(t0)
	dg = v - o.motion.velocity
	pieces = max(1, ceil(Int, dt / cost.step - 1e-9))
	h = dt / pieces
	for p in 1:pieces, i in 1:K
		s = (p - 1 + x[i]) * h
		r += w[i] * _rate(cost, o, o.fixed, x0 + v * s - nominal_position(o.motion, t0 + s), dg, t0 + s)
	end
	return r * h
end
@inline function _rate(cost, o::Target, law::FixedLaw, g, dg, t)
	_negligible(o, g, law.precision) && return zero(eltype(g))
	return entry_rate(cost.rule, law.cov, law.constants, o.boundary, g, dg)
end
@inline function _rate(cost, o::Target, ::Nothing, g, dg, t)
	cov = joint_covariance(cost.robot_error, o.error, t)
	_negligible(o, g, smallest_precision(cov)) && return zero(eltype(g))
	return entry_rate(cost.rule, cov, o.boundary, g, dg)
end
"Is the density below `exp(-NEGLIGIBLE)` of its peak on the whole collision set, seen from the relative position `g`?"
@inline function _negligible(o::Target, g, precision)
	gap = norm(g) - o.reach
	return gap > 0 && precision * gap^2 > 2 * NEGLIGIBLE
end

function (cost::EntryCountCost)(x0::SVector{3}, xf::SVector{3})
	dt = xf[3] - x0[3]
	dt > 0 || return oftype(dt, Inf)
	p, q = SVector(x0[1], x0[2]), SVector(xf[1], xf[2])
	v = (q - p) / dt
	return cost.λ * dt + sum(map(o -> o.severity * _edge_entries(cost, o, p, v, x0[3], dt), cost.targets))
end

"The time term alone."
Dynamics.edge_lower_bound(cost::EntryCountCost, a, b) = cost.λ * (b[3] - a[3])

"Expected entries along a path of states `(x, y, t)`, without the time term."
entry_count(cost::EntryCountCost, path) = sum(cost(path[i], path[i + 1]) - cost.λ * (path[i + 1][3] - path[i][3]) for i in 1:(length(path) - 1))

SpaceTimeSteering(cost::CostFunctional, vmax, reach) = SteeringBVP(SingleIntegratorDynamics{2}(), cost, BoundedSpeed(vmax, reach))

include("time_bound.jl")

end # module EntryCountCosts
