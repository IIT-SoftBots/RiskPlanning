# One run of the simulation, kept step by step: for plots, where `simulate` only returns averages.

"""
	SimulatedRun

One run: at each of the `times` the true pose `(x, y, θ)` of the robot, the true position of each obstacle, and whether
the robot touched that obstacle during the last step.
"""
struct SimulatedRun{K}
	times::Vector{Float64}
	robot::Vector{SVector{3, Float64}}
	obstacles::Vector{NTuple{K, SVector{2, Float64}}}
	touching::Vector{NTuple{K, Bool}}
end
"Does the robot touch an obstacle at any time of the run?"
collided(run::SimulatedRun) = any(any, run.touching)

"""
	simulate_run(scene, path::TimedPath; dt = 0.02, seed = 1) -> SimulatedRun
	simulate_run(scene, path::ArcPath, start::PoseMoments; dt = 0.02, seed = 1) -> SimulatedRun

One run of `simulate`, with the same steps and contact tests. A `RedrawnError` has no single motion to show.
"""
function simulate_run(scene::Scene, path::TimedPath{2}; dt = 0.02, seed::Int = 1)
	robot, obstacles = scene.robot, scene.obstacles
	any(o -> is_redrawn(o.error), obstacles) && throw(ArgumentError("a RedrawnError jumps at every step and has no motion to show"))
	rng = Xoshiro(seed)
	grid, nominal = sample_path(path, dt)
	sets = map(o -> minkowski_difference(robot.shape, o.shape), obstacles)
	radii = map(bounding_radius, sets)
	robot_steps, steps = _transitions(robot.error, grid), map(o -> _transitions(o.error, grid), obstacles)
	r, w = draw(rng, robot.error), map(o -> draw(rng, o.error), obstacles)
	x = displace(nominal[1], robot.error, r)
	at = map((o, e) -> displace(nominal_position(o.motion, grid[1]), o.error, e), obstacles, w)
	run = SimulatedRun(grid, [SVector(x[1], x[2], 0.0)], [at], [map((S, p) -> p - x in S, sets, at)])
	for i in 2:length(grid)
		r = advance(rng, robot.error, r, robot_steps[i - 1])
		w = map((o, e, s) -> advance(rng, o.error, e, s[i - 1]), obstacles, w, steps)
		x1 = displace(nominal[i], robot.error, r)
		at1 = map((o, e) -> displace(nominal_position(o.motion, grid[i]), o.error, e), obstacles, w)
		push!(run.touching, map((S, radius, a, b) -> _touches(S, radius, a - x, b - x1), sets, radii, at, at1))
		push!(run.robot, SVector(x1[1], x1[2], 0.0))
		push!(run.obstacles, at1)
		x, at = x1, at1
	end
	return run
end

function simulate_run(scene::Scene{<:Robot{<:Any, <:BicycleError}}, path::ArcPath, start::PoseMoments; dt = 0.02, seed::Int = 1)
	robot, obstacles = scene.robot, scene.obstacles
	rng = Xoshiro(seed)
	grid, nominal = sample_path(path, dt)
	pairs = map(o -> _contact_pairs(robot.shape, o.shape), obstacles)
	h = grid[2] - grid[1]
	robot_step, steps = transition(robot.error, h), map(o -> transition(o.error, h), obstacles)
	controls = _controls(robot.error, nominal)
	ξ = start.mean + SMatrix{5, 5}(cholesky(Symmetric(start.cov + 1e-18I)).L) * randn(rng, SVector{5, Float64})
	x, δ = pose_compose(path.start, SVector(ξ[1], ξ[2], ξ[3])), SVector(ξ[4], ξ[5])
	w = map(o -> draw(rng, o.error), obstacles)
	run = SimulatedRun{length(obstacles)}(grid, [], [], [])
	for i in eachindex(grid)
		pose = x
		at = map((o, e) -> displace(nominal_position(o.motion, grid[i]), o.error, e), obstacles, w)
		push!(run.robot, pose)
		push!(run.obstacles, at)
		push!(run.touching, map((p, ps) -> any(q -> _overlaps(q, p - SVector(pose[1], pose[2]), pose[3]), ps), at, pairs))
		i == length(grid) && break
		x, δ = _drive(rng, robot.error, x, δ, controls[i], path.speed, robot_step)
		w = map((o, e, s) -> advance(rng, o.error, e, s), obstacles, w, steps)
	end
	return run
end
