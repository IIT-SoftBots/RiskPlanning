"""
Monte Carlo of the error dynamics themselves: closed loop of the robot and motion of the obstacles, integrated in time.
This replaces the H2 and H3 trials of `Simulation`, which draw obstacle positions without any dynamics.
"""
module ErrorSimulation

using ..Geometry
using ..Dynamics
using ..EntryCount
using ..PoseEntryCount
using LinearAlgebra
using OhMyThreads
using Random
using StaticArrays

export SimulationResult, simulate_dynamics, simulate_bicycle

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

"Transition matrix and Cholesky factor of the noise over `dt`, for `dz = A z dt + diag(0, s) dB` along one axis."
function _discretise(A::SMatrix{2, 2, Float64, 4}, s2::Float64, dt)
	M = zeros(4, 4)
	M[1:2, 1:2] = -A
	M[2, 4] = s2
	M[3:4, 3:4] = A'
	E = exp(M * dt)
	F = E[3:4, 3:4]'
	Q = F * E[1:2, 3:4]
	L = cholesky(Symmetric((Q + Q') / 2 + 1e-18I)).L
	return SMatrix{2, 2, Float64, 4}(F), SMatrix{2, 2, Float64, 4}(L)
end

@inline function _inside(S::ConvexPolygon{M}, x) where {M}
	for i in 1:M
		a = S.vertices[i]
		e = S.vertices[mod1(i + 1, M)] - a
		e[1] * (x[2] - a[2]) - e[2] * (x[1] - a[1]) < 0 && return false
	end
	return true
end

"""
	simulate_dynamics(robot, obstacles, path; runs = 100_000, dt = 0.02, seed = 1, stop = false) -> SimulationResult

Simulate the tracking error of the robot (shared by all obstacles) and the motion of each obstacle along a path of
states `(x, y, t)`. With `stop = true` a run ends at the first collision and `entries` is not meaningful.
The step is exact for the linear error dynamics; contacts shorter than `dt` can be missed.
"""
function simulate_dynamics(robot::TrackingLoop, obstacles::Tuple, path::AbstractVector{<:SVector{3}}; runs::Int = 100_000, dt = 0.02, seed::Int = 1, stop::Bool = false)
	T0, T1 = path[1][3], path[end][3]
	n = ceil(Int, (T1 - T0) / dt)
	h = (T1 - T0) / n
	nominal = Vector{SVector{2, Float64}}(undef, n + 1)
	j = 1
	for i in 0:n
		t = T0 + i * h
		while j < length(path) - 1 && t > path[j + 1][3]
			j += 1
		end
		s = clamp((t - path[j][3]) / (path[j + 1][3] - path[j][3]), 0, 1)
		p = path[j] + s * (path[j + 1] - path[j])
		nominal[i + 1] = SVector(p[1], p[2])
	end
	Fr, Lr = _discretise(SMatrix{2, 2}(0.0, -robot.Kp, 1.0, -robot.Kd), robot.noise, h)
	steps = map(o -> _discretise(SMatrix{2, 2}(0.0, 0.0, 1.0, 0.0), o.error.obstacle.noise, h), obstacles)
	radii = map(o -> maximum(norm, o.collision_set.vertices), obstacles)
	chunk = max(1, runs ÷ 64)
	chunks = cld(runs, chunk)
	counts = tmapreduce(.+, 1:chunks) do k
		rng = Xoshiro(hash((seed, k)))
		c = SVector(0, 0, 0)
		for _ in 1:chunk
			c += _run(rng, robot, obstacles, steps, radii, Fr, Lr, nominal, T0, h, stop)
		end
		c
	end
	m = chunk * chunks
	return SimulationResult(counts[1] / m, counts[2] / m, counts[3] / m, m)
end

# state of one error: columns are the two axes, rows position and velocity
@inline _draw(rng, p, v) = SMatrix{2, 2}(sqrt(p) * randn(rng), sqrt(v) * randn(rng), sqrt(p) * randn(rng), sqrt(v) * randn(rng))
@inline _noise(rng) = SMatrix{2, 2}(randn(rng), randn(rng), randn(rng), randn(rng))

@inline function _contact(o, z, R, at, t)
	x = o.position + o.velocity * t + SVector(z[1, 1], z[1, 2]) - at
	return dot(x, x) <= R^2 && _inside(o.collision_set, x)
end

function _run(rng, robot, obstacles, steps, radii, Fr, Lr, nominal, t0, h, stop)
	r = _draw(rng, position_variance(robot), velocity_variance(robot))
	w = map(o -> _draw(rng, o.error.obstacle.position, o.error.obstacle.velocity), obstacles)
	was = map(_ -> false, obstacles)
	entries, started = 0, 0
	for i in eachindex(nominal)
		t = t0 + (i - 1) * h
		g = nominal[i]
		at = g + SVector(r[1, 1], r[1, 2]) # true position of the robot; a new name, so that the closure does not box `r`
		now = map((o, z, R) -> _contact(o, z, R, at, t), obstacles, w, radii)
		if i == 1
			started = any(now) ? 1 : 0
		else
			entries += sum(map((a, b) -> a && !b, now, was))
		end
		stop && any(now) && return SVector(1, entries, started)
		was = now
		r = Fr * r + Lr * _noise(rng)
		w = map((z, s) -> s[1] * z + s[2] * _noise(rng), w, steps)
	end
	return SVector(entries + started > 0 ? 1 : 0, entries, started)
end

# --- Bicycle ---

_normals(S::ConvexPolygon{M}) where {M} = SVector{M}(ntuple(M) do i
	e = S.vertices[mod1(i + 1, M)] - S.vertices[i]
	SVector(e[2], -e[1]) / norm(e)
end)
@inline function _reach(S::ConvexPolygon, n)
	h = -Inf
	for v in S.vertices
		h = max(h, v[1] * n[1] + v[2] * n[2])
	end
	return h
end
"Do the robot, turned by `θ`, and the obstacle overlap when the obstacle is at `z` from the robot? (separating axes)"
@inline function _overlap(robot, shape, nr, no, z, θ)
	s, c = sincos(θ)
	for n in nr
		m = SVector(c * n[1] - s * n[2], s * n[1] + c * n[2])
		dot(z, m) > _reach(robot, n) + _reach(shape, -m) && return false
	end
	for m in no
		n = SVector(-c * m[1] - s * m[2], s * m[1] - c * m[2])
		-dot(z, m) > _reach(robot, n) + _reach(shape, m) && return false
	end
	return true
end

"""
	simulate_bicycle(error, robot, obstacles, start, speed, path; position_std, heading_std, runs = 100_000, dt = 0.005, seed = 1)

Simulate a bicycle that follows a path of `ArcSegment`s, with the full nonlinear equations: delayed and disturbed speed
and steering, feedback on the true pose error, and a body that turns. `robot` is drawn around the rear axle.
"""
function simulate_bicycle(error::BicycleError, robot, obstacles::Tuple, start::SVector{3}, speed, path; position_std, heading_std, runs::Int = 100_000, dt = 0.005, seed::Int = 1)
	n = ceil(Int, path_length(path) / speed / dt)
	h = path_length(path) / speed / n
	nominal = Vector{Tuple{SVector{3, Float64}, Float64}}(undef, n + 1)
	pose, j, used = start, 1, 0.0
	for i in 0:n
		s = i * h * speed - used
		while j < length(path) && s > path[j].length
			pose = propagate(pose, path[j])
			used += path[j].length
			s = i * h * speed - used
			j += 1
		end
		nominal[i + 1] = (propagate(pose, path[j], s), steer_angle(error.dynamics, path[j].curvature))
	end
	nr, no = _normals(robot), map(o -> _normals(o.shape), obstacles)
	reach = map(o -> maximum(norm, robot.vertices) + maximum(norm, o.shape.vertices), obstacles)
	chunk = max(1, runs ÷ 64)
	chunks = cld(runs, chunk)
	counts = tmapreduce(.+, 1:chunks) do k
		rng = Xoshiro(hash((seed, k)))
		c = SVector(0, 0, 0)
		for _ in 1:chunk
			c += _run_bicycle(rng, error, robot, obstacles, nr, no, reach, nominal, speed, h, position_std, heading_std)
		end
		c
	end
	m = chunk * chunks
	return SimulationResult(counts[1] / m, counts[2] / m, counts[3] / m, m)
end

function _run_bicycle(rng, e, robot, obstacles, nr, no, reach, nominal, speed, h, position_std, heading_std)
	x = pose_compose(nominal[1][1], SVector(position_std * randn(rng), position_std * randn(rng), heading_std * randn(rng)))
	δv, δφ = e.speed_std * randn(rng), e.steer_std * randn(rng)
	w = map(o -> _draw(rng, o.error.position, o.error.velocity), obstacles)
	was = map(_ -> false, obstacles)
	decay = exp(-h / e.memory)
	kick = sqrt(1 - decay^2)
	entries, started = 0, 0
	for i in eachindex(nominal)
		t = (i - 1) * h
		at = x
		now = map(obstacles, w, no, reach) do o, z, m, r
			d = o.position + o.velocity * t + SVector(z[1, 1], z[1, 2]) - SVector(at[1], at[2])
			dot(d, d) <= r^2 && _overlap(robot, o.shape, nr, m, d, at[3])
		end
		if i == 1
			started = any(now) ? 1 : 0
		else
			entries += sum(map((a, b) -> a && !b, now, was))
		end
		was = now
		i == length(nominal) && break
		φ̄ = nominal[i][2]
		# feedback on the pose in the middle of the step, so that the simulation adds no delay of its own
		x̄ = pose_compose(nominal[i][1], pose_difference(nominal[i][1], nominal[i + 1][1]) / 2)
		y = propagate(e.dynamics, x, SVector(speed + δv, φ̄ + δφ), h / 2)
		p = rotation(x̄[3])' * SVector(y[1] - x̄[1], y[2] - x̄[2])
		goal_v, goal_φ = -e.along * p[1], -e.lateral * p[2] - e.heading * (y[3] - x̄[3])
		δv1 = goal_v + decay * (δv - goal_v) + e.speed_std * kick * randn(rng)
		δφ1 = goal_φ + decay * (δφ - goal_φ) + e.steer_std * kick * randn(rng)
		x = propagate(e.dynamics, x, SVector(speed + (δv + δv1) / 2, φ̄ + (δφ + δφ1) / 2), h)
		δv, δφ = δv1, δφ1
		w = map(obstacles, w) do o, z
			a = sqrt(o.error.noise * h)
			v = SVector(z[2, 1] + a * randn(rng), z[2, 2] + a * randn(rng))
			SMatrix{2, 2}(z[1, 1] + h * (z[2, 1] + v[1]) / 2, v[1], z[1, 2] + h * (z[2, 2] + v[2]) / 2, v[2])
		end
	end
	return SVector(entries + started > 0 ? 1 : 0, entries, started)
end

end # module ErrorSimulation
