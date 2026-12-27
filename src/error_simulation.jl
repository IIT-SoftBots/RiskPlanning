"""
Monte Carlo of the error dynamics themselves: closed loop of the robot and motion of the obstacles, integrated in time.
This replaces the H2 and H3 trials of `Simulation`, which draw obstacle positions without any dynamics.
"""
module ErrorSimulation

using ..Geometry
using ..EntryCount
using LinearAlgebra
using OhMyThreads
using Random
using StaticArrays

export SimulationResult, simulate_dynamics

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

end # module ErrorSimulation
