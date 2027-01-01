"""
Edges of the space-time graph for a bicycle: biarcs between poses, driven at the constant speed that arrives on time, and
their expected entries.
"""
module BicycleEdges

using ..Geometry
using ..Dynamics
using ..ErrorModels
using ..ErrorModels: drift_matrix
using ..Scenes
using ..GaussianIntegrals: gauss_nodes
using ..PoseEntryCount
using ..PoseEntryCount: contact_geometry, walk_path, _targets, Encounter
using ..SceneProblems
using ..SceneProblems: body_fits, walls, touches_wall
using LinearAlgebra
using StaticArrays

export BicycleEdge, SettledLaw, settled_moments, drive

"""
	drive(edge, a, b) -> ArcPath or nothing

The drive from the state `a = (x, y, θ, t)` to the state `b`: a biarc at the constant speed that arrives on time. Nothing if
the steering or the speed does not allow it.
"""
function drive(dynamics::BicycleDynamics, a::SVector{4}, b::SVector{4}, slowest, fastest)
	dt = b[4] - a[4]
	distance = hypot(b[1] - a[1], b[2] - a[2])
	0 < distance <= fastest * dt || return nothing
	arcs = biarc(dynamics, pop(a), pop(b); any_split = true)
	(arcs === nothing || isempty(arcs)) && return nothing
	v = path_length(arcs) / dt
	return slowest <= v <= fastest ? ArcPath(pop(a), v, arcs) : nothing
end

# --- The uncertainty that the feedback settles at ---

"""
	settled_moments(error, v, κ) -> PoseMoments

Mean and covariance that do not change any more at constant speed and curvature: the fixed point of `propagate_moments`.
The covariance solves `A P + P A' + Q = 0`. Without feedback there is none.
"""
function settled_moments(e::BicycleError, v, κ)
	A = drift_matrix(e, v, κ)
	maximum(real, eigvals(Matrix(A))) < 0 || throw(ArgumentError("the error of this bicycle does not settle at $v m/s and curvature $κ: use uncertainty = :carried"))
	Q = Diagonal(SVector(0, 0, 0, 2e.speed_std^2 / e.memory, 2e.steer_std^2 / e.memory))
	P = SMatrix{5, 5}(lyap(Matrix(A), Matrix(Q)))
	return PoseMoments(SVector{5}(-(A \ mean_drift(e, v, κ, P))), (P + P') / 2)
end

"""
The uncertainty as a function of speed, curvature and time, without the path: settled moments on a grid of speeds and
curvatures, and for the first seconds a mixture with the first error. The share of the first error is that of a straight drive.

Why this is allowed. With feedback the error forgets the path behind it within 1 to 3.5 s. On 289 test routes the counts
with this law were within 3 % of those with the real one for nine routes in ten. The chosen path is counted with the real one.
"""
struct SettledLaw{T}
	first::PoseMoments{T}
	speeds::StepRangeLen{T, Base.TwicePrecision{T}, Base.TwicePrecision{T}, Int}
	curvatures::StepRangeLen{T, Base.TwicePrecision{T}, Base.TwicePrecision{T}, Int}
	settled::Matrix{PoseMoments{T}}
	shares::Vector{T} # share of the first error every `dt` seconds
	dt::T
end
function SettledLaw(e::BicycleError, first::PoseMoments, slowest, fastest; dt = 0.1)
	κ = 1 / min_turning_radius(e.dynamics)
	speeds, curvatures = range(slowest, fastest; length = 13), range(-κ, κ; length = 21)
	settled = [settled_moments(e, v, k) for v in speeds, k in curvatures]
	v = (slowest + fastest) / 2
	spread(m) = m.cov[1, 1] + m.cov[2, 2]
	last, here, shares = settled_moments(e, v, 0.0), first, Float64[]
	for _ in 1:ceil(Int, 8 / dt)
		push!(shares, clamp((spread(last) - spread(here)) / (spread(last) - spread(first)), 0.0, 1.0))
		here = propagate_moments(e, here, v, 0.0, dt)
	end
	return SettledLaw(first, speeds, curvatures, settled, shares, dt)
end
function (l::SettledLaw)(v, κ, t)
	i, j = (clamp(round(Int, (x - first(r)) / step(r)) + 1, 1, length(r)) for (x, r) in ((v, l.speeds), (κ, l.curvatures)))
	m, k = l.settled[i, j], floor(Int, t / l.dt) + 1
	k > length(l.shares) && return m
	w = l.shares[k]
	return PoseMoments(w * l.first.mean + (1 - w) * m.mean, w * l.first.cov + (1 - w) * m.cov)
end

# --- The cost ---

"""
	BicycleEdge(problem; uncertainty, points = 4, effort = 1e-6)

Expected entries on the drive between two states, and a tiny price on the effort `v² dt` that settles ties (see `TieBreaker`).
Infinite if there is no such drive, or if the planned body leaves the room or touches an obstacle whose place is certain. `points` are the points in time per half second.
"""
struct BicycleEdge{P <: SceneProblem, G, L, K, W} <: CostFunctional
	problem::P
	targets::G
	walls::W
	law::L # a `SettledLaw`, or `nothing` if every state carries its own
	carried::Vector{PoseMoments{Float64}}
	effort::Float64
	points::Val{K}
end
function BicycleEdge(problem::SceneProblem; uncertainty, points = 4, effort = 1e-6)
	uncertainty in (:settled, :carried) || throw(ArgumentError("uncertainty is :settled or :carried, not :$uncertainty"))
	(; error, speeds) = problem.scene.robot
	speeds[1] > 0 || throw(ArgumentError("a bicycle needs a lowest speed above zero: see bicycle_robot"))
	law = uncertainty == :settled ? SettledLaw(error, problem.first_error, speeds...) : nothing
	return BicycleEdge(problem, _targets(ContactLines(), problem.scene), walls(problem.scene), law, PoseMoments{Float64}[], effort, Val(points))
end
"The drive of an edge, if it is allowed."
function drive(c::BicycleEdge, a, b)
	path = drive(c.problem.scene.robot.error.dynamics, a, b, c.problem.scene.robot.speeds...)
	return path !== nothing && body_fits(c.problem, path) && !touches_wall(c.walls, path, a[4]) ? path : nothing
end
_effort(c::BicycleEdge, path::ArcPath) = c.effort * sum(((a, v),) -> v * a.length, zip(path.arcs, path.speeds))

function (c::BicycleEdge{<:Any, <:Any, <:SettledLaw})(a::SVector{4}, b::SVector{4})
	path = drive(c, a, b)
	path === nothing && return Inf
	x, w = gauss_nodes(c.points)
	t, pose, total = a[4], path.start, 0.0
	for (arc, v) in zip(path.arcs, path.speeds)
		T = arc.length / v
		n = max(1, ceil(Int, 2T)) # pieces of half a second
		for k in 1:n, i in eachindex(x)
			s = (k - 1 + x[i]) * T / n
			total += w[i] * T / n * _rate(c, propagate(pose, arc, v * s), v, arc.curvature, c.law(v, arc.curvature, t + s), t + s)
		end
		pose, t = propagate(pose, arc), t + T
	end
	return total + _effort(c, path)
end
_rate(c, pose, v, κ, moments, t) = sum(c.targets) do (o, geometry)
	o.severity * pose_entry_rate(ContactLines(), Encounter(c.problem.scene.robot.error, pose, v, κ, moments, o, t), geometry)
end
"The straight line is the shortest drive, so this effort is never above that of the edge."
Dynamics.edge_lower_bound(c::BicycleEdge, a, b) = c.effort * ((b[1] - a[1])^2 + (b[2] - a[2])^2) / (b[4] - a[4])

"Expected entries of an edge that starts with the error `moments`, and the error at its end."
function carried_price(c::BicycleEdge, moments, a, b)
	path = drive(c, a, b)
	path === nothing && return Inf, moments
	total, last = walk_path((pose, v, κ, here, t) -> _rate(c, pose, v, κ, here, a[4] + t), c.problem.scene.robot.error, path, moments, c.points, 0.5)
	return total + _effort(c, path), last
end

end # module BicycleEdges
