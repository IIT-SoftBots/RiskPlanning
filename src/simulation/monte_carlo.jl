"""
Monte Carlo of a scene: errors of the robot and of the obstacles move by their own dynamics while the robot follows its
path. The hypotheses H2 and H3 are the error models `RedrawnError` and `FrozenError`.
"""
module MonteCarlo

using ..Geometry
using ..Dynamics
using ..ErrorModels
using ..ErrorModels: LinearError, initial_variances, drift_matrix
using ..Geometry: edge, outer_normal
using ..Scenes
using LinearAlgebra
using OhMyThreads
using Random
using StaticArrays

export SimulationResult, simulate, RareResult, simulate_rare
export SimulatedRun, simulate_run, collided

"""
	SimulationResult

- `collision`: fraction of runs that are in collision at some time.
- `entries`: average number of entries per run.
- `start`: fraction of runs that start in collision.
- `runs`: number of runs.
"""
struct SimulationResult
	collision::Float64
	entries::Float64
	start::Float64
	runs::Int
end

"Average `(collided, entries, started)` of `run(rng)` over many runs, in parallel and independent of the number of threads."
function _average(run::F, runs, seed) where {F}
	chunk = max(1, runs ÷ 64)
	chunks = cld(runs, chunk)
	counts = tmapreduce(.+, 1:chunks) do k
		rng = Xoshiro(hash((seed, k)))
		c = SVector(0, 0, 0)
		for _ in 1:chunk
			c += run(rng)
		end
		c
	end
	m = chunk * chunks
	return SimulationResult(counts[1] / m, counts[2] / m, counts[3] / m, m)
end
_outcome(entries, started) = SVector(entries + started > 0 ? 1 : 0, entries, started)

"Transitions of an error over the steps of a time grid. Equal steps share one."
function _transitions(error, grid)
	known = Dict{Float64, Any}()
	return [get!(() -> transition(error, h), known, round(h; sigdigits = 12)) for h in diff(grid)]
end

# --- A robot that does not turn ---

"""
	simulate(scene, path::TimedPath; runs = 100_000, dt, seed = 1, stop = false) -> SimulationResult

The robot moves on straight lines without turning. Between two times of the grid the relative position moves on a
straight line, and the whole line is tested, so short contacts are not missed. The grid holds the corners of the path;
`dt` adds times in between, by default only if some error moves. The step is exact for the linear error dynamics. A
`RedrawnError` is drawn again at every time of the grid. With `stop = true` a run ends at the first collision, and
`entries` is not meaningful.
"""
function simulate(scene::Scene, path::TimedPath; runs::Int = 100_000, dt = _default_step(scene), seed::Int = 1, stop::Bool = false)
	length(path.points) < 2 && return SimulationResult(0.0, 0.0, 0.0, runs)
	grid, nominal = sample_path(path, dt)
	robot, obstacles = scene.robot, scene.obstacles
	sets = map(o -> minkowski_difference(robot.shape, o.shape), obstacles)
	radii = map(bounding_radius, sets)
	robot_steps = _transitions(robot.error, grid)
	steps = map(o -> _transitions(o.error, grid), obstacles)
	return _average(rng -> _run(rng, robot, obstacles, sets, radii, robot_steps, steps, grid, nominal, stop), runs, seed)
end
_default_step(scene) = is_static(scene.robot.error) && all(o -> is_static(o.error), scene.obstacles) ? Inf : 0.02

"Times and points of a path: its corners, and enough times in between that no step is longer than `dt`."
function sample_path(path::TimedPath{N}, dt) where {N}
	grid, nominal = [float(path.times[1])], [path.points[1]]
	for i in 2:length(path.times)
		T = path.times[i] - path.times[i - 1]
		n = max(1, ceil(Int, T / dt))
		for k in 1:n
			push!(grid, path.times[i - 1] + T * k / n)
			push!(nominal, path.points[i - 1] + (path.points[i] - path.points[i - 1]) * k / n)
		end
	end
	return grid, nominal
end

"Does the relative position touch the collision set on its way from `a` to `b`? Far obstacles are sorted out first."
@inline function _touches(set, radius, a, b)
	s = b - a
	reach = radius + norm(s)
	return dot(a, a) <= reach^2 && sweep_intersecting(set, a, b)
end

function _run(rng, robot, obstacles, sets, radii, robot_steps, steps, grid, nominal, stop)
	r = draw(rng, robot.error)
	w = map(o -> draw(rng, o.error), obstacles)
	at = displace(nominal[1], robot.error, r)
	z = map((o, e) -> displace(nominal_position(o.motion, grid[1]), o.error, e) - at, obstacles, w)
	inside = map(in, z, sets)
	entries, started = 0, any(inside) ? 1 : 0
	stop && started > 0 && return _outcome(entries, started)
	for i in 2:length(grid)
		r = advance(rng, robot.error, r, robot_steps[i - 1])
		w = map((o, e, s) -> advance(rng, o.error, e, s[i - 1]), obstacles, w, steps)
		at1 = displace(nominal[i], robot.error, r) # a new name, so that closures do not box it
		z1 = map((o, e) -> displace(nominal_position(o.motion, grid[i]), o.error, e) - at1, obstacles, w)
		touched = map(_touches, sets, radii, z, z1)
		hits = sum(map((t, was) -> t && !was, touched, inside))
		entries += hits
		stop && hits > 0 && return _outcome(entries, started)
		inside = map(in, z1, sets)
		if any(map(o -> is_redrawn(o.error), obstacles)) && i < length(grid)
			before, now, t0, t1, from = nominal[i - 1], nominal[i], grid[i - 1], grid[i], r
			w = map(obstacles, w, sets, radii) do o, e, set, radius
				is_redrawn(o.error) || return e
				_redraw(rng, o, e) do e
					_touches(set, radius, displace(nominal_position(o.motion, t0), o.error, e) - displace(before, robot.error, from),
						displace(nominal_position(o.motion, t1), o.error, e) - displace(now, robot.error, from))
				end
			end
			z1 = map((o, e) -> displace(nominal_position(o.motion, t1), o.error, e) - displace(now, robot.error, from), obstacles, w)
			inside = map(in, z1, sets)
		end
		z = z1
	end
	return _outcome(entries, started)
end
"New draw of an error, conditioned on no contact during the step that has just ended."
function _redraw(touches::F, rng, o, e) where {F}
	for _ in 1:10_000
		e = draw(rng, o.error)
		touches(e) || return e
	end
	error("No draw of a RedrawnError avoids the last step of the path.")
end

# --- A robot that turns ---

"""
	simulate(scene, path::ArcPath, start::PoseMoments; runs = 100_000, dt = 0.005, seed = 1) -> SimulationResult

A bicycle that follows a path of arcs, with the full nonlinear equations: delayed and disturbed speed and steering,
feedback on the true pose error, and a body that turns. `start` is the law of the first error. Contacts are tested at the
ends of the steps.
"""
function simulate(scene::Scene{<:Robot{<:Any, <:BicycleError}}, path::ArcPath, start::PoseMoments; runs::Int = 100_000, dt = 0.005, seed::Int = 1)
	robot, obstacles = scene.robot, scene.obstacles
	grid, nominal = sample_path(path, dt)
	pairs = map(o -> _contact_pairs(robot.shape, o.shape), obstacles)
	h = grid[2] - grid[1]
	robot_step = transition(robot.error, h)
	steps = map(o -> transition(o.error, h), obstacles)
	factor = SMatrix{5, 5}(cholesky(Symmetric(start.cov + 1e-18I)).L)
	controls = _controls(robot.error, nominal)
	return _average(rng -> _run_bicycle(rng, robot.error, obstacles, pairs, robot_step, steps, start.mean, factor, grid, path.start, controls), runs, seed)
end

"Nominal pose, speed and curvature at equal steps in time."
function sample_path(path::ArcPath, dt)
	T = duration(path)
	n = ceil(Int, T / dt)
	grid = collect(range(0.0, T; length = n + 1))
	nominal = Vector{Tuple{SVector{3, Float64}, Float64, Float64}}(undef, n + 1)
	pose, j, used = path.start, 1, 0.0 # `used`: time of the arcs that are behind
	for (i, t) in enumerate(grid)
		s = (t - used) * path.speeds[j]
		while j < length(path.arcs) && s > path.arcs[j].length
			pose = propagate(pose, path.arcs[j])
			used += path.arcs[j].length / path.speeds[j]
			j += 1
			s = (t - used) * path.speeds[j]
		end
		nominal[i] = (propagate(pose, path.arcs[j], s), path.speeds[j], path.arcs[j].curvature)
	end
	return grid, nominal
end

"Convex parts of robot and obstacle with their normals, the sum of their radii, and the distance beyond which they are apart."
struct ContactPair{A, B, NA, NB}
	robot::A
	obstacle::B
	robot_normals::NA
	obstacle_normals::NB
	radius::Float64
	reach::Float64
end
function ContactPair(a, b)
	A, B = rounded(a), rounded(b)
	return ContactPair(A.core, B.core, side_normals(A.core), side_normals(B.core), A.radius + B.radius, bounding_radius(A) + bounding_radius(B))
end
_contact_pairs(robot, shape) = Tuple(ContactPair(a, b) for a in parts(robot) for b in parts(shape))

"Do robot and obstacle overlap, with the obstacle at `z` from a robot whose heading is `θ`?"
@inline function _overlaps(p::ContactPair, z, θ)
	dot(z, z) <= p.reach^2 || return false
	R = rotation(θ)' # look at the obstacle from the robot
	turned = ConvexPolygon(map(v -> R * v, p.obstacle.vertices))
	return overlap(p.robot, turned, R * z, p.radius; normals_A = p.robot_normals, normals_B = map(n -> R * n, p.obstacle_normals))
end

function _run_bicycle(rng, e::BicycleError, obstacles, pairs, robot_step, steps, mean, factor, grid, start, controls)
	ξ = mean + factor * randn(rng, SVector{5, Float64})
	x = pose_compose(start, SVector(ξ[1], ξ[2], ξ[3]))
	δ = SVector(ξ[4], ξ[5])
	w = map(o -> draw(rng, o.error), obstacles)
	was = map(_ -> false, obstacles)
	entries, started = 0, 0
	for i in eachindex(grid)
		t, at = grid[i], x
		now = map(obstacles, w, pairs) do o, z, ps
			d = displace(nominal_position(o.motion, t), o.error, z) - SVector(at[1], at[2])
			any(p -> _overlaps(p, d, at[3]), ps)
		end
		if i == 1
			started = any(now) ? 1 : 0
		else
			entries += sum(map((a, b) -> a && !b, now, was))
		end
		was = now
		i == length(grid) && break
		x, δ = _drive(rng, e, x, δ, controls[i], robot_step)
		w = map((o, z, s) -> advance(rng, o.error, z, s), obstacles, w, steps)
	end
	return _outcome(entries, started)
end

"Speed, steering and nominal midpoint for each step, shared by every simulated trajectory."
function _controls(e::BicycleError, nominal)
	return map(1:(length(nominal) - 1)) do i
		pose, v, κ = nominal[i]
		midpoint = pose_compose(pose, pose_difference(pose, nominal[i + 1][1]) / 2)
		(v, steer_angle(e.dynamics, κ), midpoint)
	end
end

"One step of the closed loop: pose `x` and errors `δ` of speed and steering angle."
@inline function _drive(rng, e::BicycleError, x, δ, (speed, steer, midpoint), step)
	goal = zero(δ)
	if !iszero(e.along) || !iszero(e.lateral) || !iszero(e.heading)
		# Evaluate feedback halfway through the step to avoid adding a delay.
		y = propagate(e.dynamics, x, SVector(speed + δ[1], steer + δ[2]), step.h / 2)
		p = rotation(midpoint[3])' * SVector(y[1] - midpoint[1], y[2] - midpoint[2])
		goal = SVector(-e.along * p[1], -e.lateral * p[2] - e.heading * (y[3] - midpoint[3]))
	end
	δ1 = goal + step.decay * (δ - goal) + step.kick * SVector(e.speed_std * randn(rng), e.steer_std * randn(rng))
	mid = (δ + δ1) / 2
	return propagate(e.dynamics, x, SVector(speed + mid[1], steer + mid[2]), step.h), δ1
end

include("rare_contacts.jl")
include("one_run.jl")

end # module MonteCarlo
