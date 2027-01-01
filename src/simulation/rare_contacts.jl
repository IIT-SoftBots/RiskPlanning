# Importance sampling for rare collisions, with the simulator itself unchanged.
#
# Every run is a function of its normal random numbers. Plain Monte Carlo draws them independently, and most runs meet
# nothing. Here most runs are guided: a contact is drawn first (which obstacle, when, where), then the numbers given that
# contact, and the run is replayed by the same simulator. To condition on a contact, a guide must be linear in the numbers.
# For errors with linear dynamics the guide is the error itself; for a bicycle it is the linear law of its pose error, and
# the run still follows the equations of the bicycle.
#
# In formulas. Let `y_i(z)` be the relative position (for a bicycle, pose) at time `t_i` that the linear guide gives for the
# numbers `z`, `p_i` its Gaussian density, and `c` small cells near the obstacle. A cell and a time are drawn with the
# probability `π_ic`, proportional to the mass of `p_i` in the cell, then a point in it, then `z` given that `y_i` is that
# point, which is a linear correction of `z`. With the share `α` of plain runs the weight is
#     w(z) = 1 / (α + (1 - α) Σ_i Σ_c π_ic 1{y_i(z) in c} / (|c| p_i(y_i(z)))).
# The weight of a run is the density of its numbers under plain sampling, divided by the density under guided sampling.
# It is exact, so the averages are those of plain Monte Carlo, whatever the guide: a poor guide only costs precision. A
# share `plain` of the runs is not guided, which keeps every weight below `1 / plain`. Contacts are drawn from the
# Gaussian law of the position, never from an entry count, so the result can be used to check the counts.
#
# Contacts are drawn with a margin around the obstacle, because a guide that misses some collisions fails silently: they
# would show up in a few unguided runs only, or in none, and the standard error would look small. Without a margin, short
# contacts between two times of the guide were missed, and one probability came out 25% too low with an error of 1%. So the
# result must not change with a larger margin; eleven cases were also compared with plain simulation.
#
# What it gains. One guided run is worth about 100 plain ones at a probability of 1 %, and over 1000 at 0.03 %. For a bicycle
# it is 5 to 15, because the linear guide is less good.

"Plays back normal random numbers in the order in which they are drawn."
struct NoiseTape <: AbstractRNG
	values::Vector{Float64}
	at::Base.RefValue{Int}
end
NoiseTape(n::Int) = NoiseTape(zeros(n), Ref(0))
Random.randn(tape::NoiseTape) = @inbounds tape.values[tape.at[] += 1]
Random.randn(tape::NoiseTape, ::Type{Float64}) = randn(tape)

"""
Linear error `e` of one body along the time grid: `e[1] = start * n`, `e[i + 1] = F[i] * e[i] + L[i] * n` with fresh normal
numbers `n`. The guide sees `H[i] * e[i]` of it.
"""
struct GuideBlock{N, D, M, DD, DM, ND}
	start::SMatrix{D, D, Float64, DD}
	F::Vector{SMatrix{D, D, Float64, DD}}
	L::Vector{SMatrix{D, M, Float64, DM}}
	H::Vector{SMatrix{N, D, Float64, ND}}
end

"Likely contacts with obstacle `j` at time `i`: boxes of equal size, with the probability of the guide in each."
struct GuideContact{N, NN}
	i::Int
	j::Int
	low::SVector{N, Float64}
	size::SVector{N, Float64}
	mass::Array{Float64, N}
	cumulative::Vector{Float64}
	precision::SMatrix{N, N, Float64, NN}
	peak::Float64 # density of the guide at its mean
end

struct Guide{R <: GuideBlock, O <: GuideBlock, C <: GuideContact}
	robot::R
	obstacles::Vector{O}
	contacts::Vector{C}
	cumulative::Vector{Float64} # probability of the contacts, summed
	plain::Float64
end

"""
	RareResult

What `simulate_rare` returns: `collision`, `entries` and `start` as in `SimulationResult`, the standard errors of the first
two, and `weight`, the mean weight of the runs. It must be 1 within a few per cent; if not, there are too few runs.
"""
struct RareResult
	collision::Float64
	entries::Float64
	start::Float64
	collision_error::Float64
	entries_error::Float64
	weight::Float64
	runs::Int
end

"""
	simulate_rare(scene, path::TimedPath; runs = 10_000, dt, seed = 1, plain = 0.1, margin = 0.1) -> RareResult
	simulate_rare(scene, path::ArcPath, start::PoseMoments; ...) -> RareResult

Same as `simulate`, with far fewer runs when collisions are rare. Errors must have linear dynamics (`TrackingLoop`,
`ConstantVelocity`) or be a `BicycleError`. `plain` is the share of runs that are not guided. Contacts are guided to within
`margin` metres of the obstacle: if in doubt, repeat with a larger margin, which must give the same result.
"""
function simulate_rare(scene::Scene, path::TimedPath; runs::Int = 10_000, dt = _default_step(scene), seed::Int = 1, plain = 0.1, margin = 0.1)
	robot, obstacles = scene.robot, scene.obstacles
	all(o -> o.error isa LinearError, (robot, obstacles...)) || throw(ArgumentError("simulate_rare needs errors with linear dynamics"))
	grid, nominal = sample_path(path, dt)
	sets = map(o -> minkowski_difference(robot.shape, o.shape), obstacles)
	robot_steps, steps = _transitions(robot.error, grid), map(o -> _transitions(o.error, grid), obstacles)
	see = SMatrix{2, 4, Float64, 8}(1, 0, 0, 0, 0, 1, 0, 0) # both positions of `(p1, v1, p2, v2)`
	blocks = [_linear_block(o.error, s, fill(see, length(grid))) for (o, s) in zip(obstacles, steps)]
	mean(i, j) = nominal_position(obstacles[j].motion, grid[i]) - nominal[i]
	corners(S) = reduce((a, b) -> min.(a, b), S.vertices), reduce((a, b) -> max.(a, b), S.vertices)
	box(i, j, _) = (c = corners(sets[j]); (c[1] .- margin - mean(i, j), c[2] .+ margin - mean(i, j)))
	near(i, j, z, size) = _near(sets[j], mean(i, j) + z, margin + norm(size) / 2)
	guide = _guide(_linear_block(robot.error, robot_steps, fill(-see, length(grid))), blocks, grid, box, near, plain)
	radii = map(bounding_radius, sets)
	return _weighted_average(tape -> _run(tape, robot, obstacles, sets, radii, robot_steps, steps, grid, nominal, false), guide, runs, seed)
end
"Is `x` within about `distance` of the polygon?"
_near(S::ConvexPolygon, x, distance) = all(i -> ((a, b) = edge(S, i); dot(x - a, outer_normal(b - a)) <= distance), eachindex(S.vertices))

function _linear_block(e::LinearError, steps, H)
	both(A) = kron(SMatrix{2, 2, Float64, 4}(1, 0, 0, 1), A) # the two axes
	p, v = initial_variances(e)
	return GuideBlock(both(SMatrix{2, 2, Float64, 4}(sqrt(p), 0, 0, sqrt(v))), [both(F) for (F, _) in steps], [both(L) for (_, L) in steps], H)
end

function simulate_rare(scene::Scene{<:Robot{<:Any, <:BicycleError}}, path::ArcPath, start::PoseMoments; runs::Int = 10_000, dt = 0.005, seed::Int = 1, plain = 0.1, margin = 0.1)
	robot, obstacles = scene.robot, scene.obstacles
	grid, nominal = sample_path(path, dt)
	pairs = map(o -> _contact_pairs(robot.shape, o.shape), obstacles)
	h = grid[2] - grid[1]
	robot_step, steps = transition(robot.error, h), map(o -> transition(o.error, h), obstacles)
	factor = SMatrix{5, 5}(cholesky(Symmetric(start.cov + 1e-18I)).L)
	# the guide: pose error in exponential coordinates, minus the error of the obstacle seen from the planned pose
	linear = Dict((v, κ) => _linear_step(robot.error, v, κ, robot_step) for (v, κ) in unique(x -> x, [(v, κ) for (_, v, κ) in nominal]))
	n = length(grid)
	pose_of = SMatrix{3, 5, Float64, 15}(I)
	block = GuideBlock(factor, [linear[nominal[i][2:3]][1] for i in 1:(n - 1)], [linear[nominal[i][2:3]][2] for i in 1:(n - 1)], fill(pose_of, n))
	seen = map(nominal) do (x, _, _)
		s, c = sincos(x[3])
		SMatrix{3, 4, Float64, 12}(-c, s, 0, 0, 0, 0, -s, -c, 0, 0, 0, 0)
	end
	blocks = [_linear_block(o.error, fill(s, n - 1), seen) for (o, s) in zip(obstacles, steps)]
	place(i, j) = rotation(nominal[i][1][3])' * (nominal_position(obstacles[j].motion, grid[i]) - nominal[i][1][SVector(1, 2)])
	function box(i, j, spread)
		d, θ = place(i, j), min(5spread[3], 2.5)
		half = maximum(p -> p.reach, pairs[j]) + margin + norm(d) * θ / 2
		return SVector(d[1] - half, d[2] - half, -θ), SVector(d[1] + half, d[2] + half, θ)
	end
	function near(i, j, z, size)
		x = pose_compose(nominal[i][1], z)
		more = margin + hypot(size[1], size[2]) / 2 + size[3] / 2 * bounding_radius(robot.shape)
		d = nominal_position(obstacles[j].motion, grid[i]) - SVector(x[1], x[2])
		return any(p -> _overlaps(ContactPair(p.robot, p.obstacle, p.robot_normals, p.obstacle_normals, p.radius + more, p.reach + more), d, x[3]), pairs[j])
	end
	guide = _guide(block, blocks, grid, box, near, plain)
	controls = _controls(robot.error, nominal)
	return _weighted_average(tape -> _run_bicycle(tape, robot.error, obstacles, pairs, robot_step, steps, start.mean, factor, grid, path.start, controls), guide, runs, seed)
end

"The step of `_drive`, linear in the pose error, the errors of speed and steering, and the normal numbers."
function _linear_step(e::BicycleError, v, κ, step)
	A, h, d = drift_matrix(e, v, κ), step.h, step.decay
	i, j = SVector(1, 2, 3), SVector(4, 5)
	half, push = exp(h / 2 * A[i, i]), A[i, j]
	gain = (1 - d) * e.memory * A[j, i]
	δ_pose, δ_δ = gain * half, d * SMatrix{2, 2}(1.0I) + gain * push * h / 2
	δ_noise = step.kick * SMatrix{2, 2}(e.speed_std, 0.0, 0.0, e.steer_std)
	move = h / 2 * half * push # effect of the mean error of speed and steering over the step
	F = vcat(hcat(half * half + move * δ_pose, move * (SMatrix{2, 2}(1.0I) + δ_δ)), hcat(δ_pose, δ_δ))
	return SMatrix{5, 5, Float64, 25}(F), SMatrix{5, 2, Float64, 10}(vcat(move * δ_noise, δ_noise))
end

# --- The guide ---

"Contacts every `every` seconds, with `_CELLS[N]` boxes per axis around the collision set."
const _CELLS = (0, 24, 14)
function _guide(robot::GuideBlock{N}, obstacles, grid, box, near, plain; every = 0.05 * (N - 1)) where {N}
	covariance(B) = (P = B.start * B.start'; [i == 1 ? P : (P = B.F[i - 1] * P * B.F[i - 1]' + B.L[i - 1] * B.L[i - 1]') for i in eachindex(B.H)])
	P, Q = covariance(robot), map(covariance, obstacles)
	contacts, next = GuideContact{N, N * N}[], grid[1]
	for i in eachindex(grid)
		grid[i] >= next - 1e-9 || continue
		next = grid[i] + every
		for j in eachindex(obstacles)
			Σ = robot.H[i] * P[i] * robot.H[i]' + obstacles[j].H[i] * Q[j][i] * obstacles[j].H[i]'
			W, peak = inv(Σ), 1 / sqrt((2π)^N * det(Σ))
			low, high = box(i, j, sqrt.(diag(Σ)))
			size = (high - low) / _CELLS[N]
			mass = map(CartesianIndices(ntuple(_ -> _CELLS[N], N))) do c
				z = low + size .* (SVector(Tuple(c)) .- 0.5)
				p = peak * exp(-dot(z, W * z) / 2) * prod(size)
				p > 1e-30 && near(i, j, z, size) ? p : 0.0
			end
			sum(mass) > 0 && push!(contacts, GuideContact(i, j, low, size, mass, cumsum(vec(mass)), W, peak))
		end
	end
	largest = maximum(c -> c.cumulative[end], contacts; init = 0.0)
	filter!(c -> c.cumulative[end] > 1e-9 * largest, contacts)
	return Guide(robot, obstacles, contacts, cumsum([c.cumulative[end] for c in contacts]), isempty(contacts) ? 1.0 : plain)
end
_draw_index(rng, cumulative) = min(searchsortedfirst(cumulative, rand(rng) * cumulative[end]), length(cumulative))

"Numbers at the start of a run and per step, for the robot and for each obstacle. The order is that of the simulator."
_starts(B::GuideBlock{N, D}) where {N, D} = D
_per_step(B::GuideBlock{N, D, M}) where {N, D, M} = M
function _layout(g::Guide)
	first_step = _starts(g.robot) + sum(_starts, g.obstacles)
	stride = _per_step(g.robot) + sum(_per_step, g.obstacles)
	return first_step, stride, first_step + stride * length(g.robot.F)
end
@inline _read(v, at, ::Val{D}) where {D} = SVector(ntuple(k -> @inbounds(v[at + k]), Val(D)))
@inline _add!(v, at, x::SVector{D}) where {D} = for k in 1:D; @inbounds v[at + k] += x[k]; end

"Add to `out` what the guide sees of one body at each time. Its numbers start at `at0` for the start, at `at1` for the steps."
function _observe!(out, B::GuideBlock{N, D, M}, v, at0, at1, stride) where {N, D, M}
	e = B.start * _read(v, at0, Val(D))
	@inbounds out[1] += B.H[1] * e
	@inbounds for i in eachindex(B.F)
		e = B.F[i] * e + B.L[i] * _read(v, at1 + (i - 1) * stride, Val(M))
		out[i + 1] += B.H[i + 1] * e
	end
	return out
end
"Move the numbers of one body so that what the guide sees at time `i` changes by the covariance of this body times `λ`."
function _condition!(v, B::GuideBlock{N, D, M}, i, λ, at0, at1, stride) where {N, D, M}
	μ = B.H[i]' * λ
	@inbounds for s in (i - 1):-1:1
		_add!(v, at1 + (s - 1) * stride, B.L[s]' * μ)
		μ = B.F[s]' * μ
	end
	_add!(v, at0, B.start' * μ)
	return nothing
end

"Positions relative to each obstacle, as the guide sees them, for the numbers on the tape."
function _look!(z, g::Guide, v)
	first_step, stride, _ = _layout(g)
	at0, at1 = _starts(g.robot), first_step + _per_step(g.robot)
	for (j, B) in enumerate(g.obstacles)
		fill!(z[j], zero(eltype(z[j])))
		_observe!(z[j], g.robot, v, 0, first_step, stride)
		_observe!(z[j], B, v, at0, at1, stride)
		at0 += _starts(B)
		at1 += _per_step(B)
	end
	return z
end

"Fill the tape with the numbers of one run. Returns its weight."
function _record!(rng, tape::NoiseTape, z, g::Guide)
	v = tape.values
	randn!(rng, v)
	tape.at[] = 0
	isempty(g.contacts) && return 1.0
	_look!(z, g, v)
	if rand(rng) >= g.plain
		c = g.contacts[_draw_index(rng, g.cumulative)]
		cell = CartesianIndices(c.mass)[_draw_index(rng, c.cumulative)]
		target = c.low + c.size .* (SVector(Tuple(cell)) - rand(rng, typeof(c.low)))
		λ = c.precision * (target - z[c.j][c.i])
		first_step, stride, _ = _layout(g)
		at0, at1 = _starts(g.robot), first_step + _per_step(g.robot)
		for k in 1:(c.j - 1)
			at0 += _starts(g.obstacles[k])
			at1 += _per_step(g.obstacles[k])
		end
		_condition!(v, g.robot, c.i, λ, 0, first_step, stride)
		_condition!(v, g.obstacles[c.j], c.i, λ, at0, at1, stride)
		_look!(z, g, v)
	end
	return 1 / (g.plain + (1 - g.plain) * _density_ratio(z, g))
end
"Density of the numbers under guided sampling over that under plain sampling."
function _density_ratio(z, g::Guide)
	ratio = 0.0
	for c in g.contacts
		x = z[c.j][c.i]
		cell = floor.(Int, (x - c.low) ./ c.size) .+ 1
		all(k -> 1 <= cell[k] <= size(c.mass, k), eachindex(cell)) || continue
		m = c.mass[CartesianIndex(Tuple(cell))]
		m > 0 && (ratio += m / prod(c.size) / (c.peak * exp(-dot(x, c.precision * x) / 2)))
	end
	return ratio / g.cumulative[end]
end

"Average of `(collided, entries, started)` with the weights of the runs."
function _weighted_average(run::F, g::Guide, runs, seed) where {F}
	chunk = max(1, runs ÷ 64)
	chunks = cld(runs, chunk)
	N = size(first(g.robot.H), 1)
	sums = tmapreduce(.+, 1:chunks) do k
		rng = Xoshiro(hash((seed, k)))
		tape, z = NoiseTape(_layout(g)[3]), [zeros(SVector{N, Float64}, length(g.robot.H)) for _ in g.obstacles]
		s = zero(SVector{6, Float64})
		for _ in 1:chunk
			w = _record!(rng, tape, z, g)
			collided, entries, started = run(tape)
			s += SVector(w * collided, w * entries, w * started, (w * collided)^2, (w * entries)^2, w)
		end
		s
	end
	m = chunk * chunks
	mean = sums / m
	error(k) = sqrt(max(mean[k + 3] - mean[k]^2, 0.0) / m)
	return RareResult(mean[1], mean[2], mean[3], error(1), error(2), mean[6], m)
end
