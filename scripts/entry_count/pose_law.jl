# Where does an error of the count come from: the formula, or the linear law of the pose error? Two tight paths, with and
# without feedback, simulated twice: with the linear law that the count assumes, and with the equations of the bicycle.
# Usage: julia -t auto --project=. scripts/entry_count/pose_law.jl [runs]
include("steering.jl")
const EM, MC = RiskPlanning.ErrorModels, RiskPlanning.MonteCarlo

"Exact step of `dη = A η dt + noise` over a time `h`: transition matrix and factor of the noise (Van Loan)."
function linear_step(A, Q, h)
	n = size(A, 1)
	E = exp([-A Q; zeros(n, n) A'] * h)
	F = E[(n + 1):2n, (n + 1):2n]'
	S = F * E[1:n, (n + 1):2n]
	return SMatrix{5, 5}(F), SMatrix{5, 5}(cholesky(Symmetric((S + S') / 2 + 1e-16I)).L)
end

"Simulated entries if the pose error follows the linear law exactly. Shapes and contacts are those of `simulate`."
function simulate_linear_law(scene, path, first_error; runs, h = 0.005)
	e, o = scene.robot.error, only(scene.obstacles)
	grid, nominal = MC._sample(path, h)
	h = grid[2] - grid[1]
	shapes = only(MC._contact_pairs(scene.robot.shape, o.shape))
	Q = Matrix(Diagonal([0, 0, 0, 2e.speed_std^2 / e.memory, 2e.steer_std^2 / e.memory]))
	steps = Dict(κ => linear_step(Matrix(EM.drift_matrix(e, path.speed, κ)), Q, h) for κ in unique(last.(nominal)))
	obstacle_step, L0 = EM.transition(o.error, h), SMatrix{5, 5}(cholesky(Symmetric(first_error.cov)).L)
	return MC._average(runs, 7) do rng
		η, w = L0 * randn(rng, SVector{5}), EM.draw(rng, o.error)
		was, entries, started = false, 0, 0
		for (i, (pose, κ)) in enumerate(nominal)
			# the error of the obstacle is added to that of the pose, in the frame of the planned pose
			shift = rotation(pose[3])' * w[1, :]
			x = pose_compose(pose, SVector(η[1] - shift[1], η[2] - shift[2], η[3]))
			now = MC._overlaps(shapes, nominal_position(o.motion, grid[i]) - SVector(x[1], x[2]), x[3])
			i == 1 ? (started = Int(now)) : (entries += now && !was)
			was = now
			i == length(grid) && break
			F, L = steps[κ]
			η, w = F * η + L * randn(rng, SVector{5}), EM.advance(rng, o.error, w, obstacle_step)
		end
		MC._outcome(entries, started)
	end
end

"Both simulations with all noise scaled by `f`, and the obstacle moved so that the count stays about the same."
function compare_laws(name, arcs, obstacle, noise, f; runs)
	path, place = ArcPath(START, 1.0, arcs), nominal_position(obstacle.motion, 0.0)
	poses = [end_pose(START, truncate_path(arcs, path_length(arcs) * k / 200)) for k in 0:200]
	nearest = argmin(p -> hypot(p[1] - place[1], p[2] - place[2]), poses)[SVector(1, 2)]
	errors(f) = noise(f)
	first_error(f) = initial_moments(errors(f); position_std = P0 * f, heading_std = H0 * f)
	scene(s, f) = Scene(Robot(BODY, errors(f)), (still(nearest + s * (place - nearest), 0.1f),))
	entries(s, f) = pose_entry_count(ContactLines(), scene(s, f), path, first_error(f))[1]
	lo, hi, goal = 0.2, 1.5, 0.0115
	for _ in 1:25
		s = (lo + hi) / 2
		entries(s, f) > goal ? (lo = s) : (hi = s)
	end
	S = scene(lo, f)
	N, final = pose_entry_count(FULL, S, path, first_error(f))
	bound = pose_entry_count(HeadingBound(), S, path, first_error(f))[1]
	linear = simulate_linear_law(S, path, first_error(f); runs).entries
	bicycle = simulate_rare(S, path, first_error(f); runs = runs ÷ 4, dt = 0.002)
	@printf("%-11s noise x %.2f, obstacle at %.2f of its distance, heading error %.1f deg: count %.5f, over the linear law %.3f (+- %.1f%%), over bicycles %.3f (+- %.1f%%), bound / P(C) %.3f\n",
		name, f, lo, rad2deg(sqrt(final.cov[3, 3])), N, N / linear, 100 / sqrt(runs * linear), N / bicycle.entries, 100bicycle.entries_error / bicycle.entries, bound / bicycle.collision)
end

if abspath(PROGRAM_FILE) == @__FILE__
	runs = isempty(ARGS) ? 400_000 : parse(Int, ARGS[1])
	noises = ("dead reckoning" => f -> dead_reckoning(0.1f, 0.06f), "feedback, same noise" => f -> feedback(0.1f, 0.06f), "feedback, noise of the scenarios F and G" => f -> feedback(0.15f, 0.12f))
	for (kind, noise) in noises
		println(kind)
		for (name, arcs, obstacle) in PATHS, f in (kind == "dead reckoning" ? (1.0, 0.5, 0.25) : (1.0,))
			compare_laws(name, length(arcs) > 1 ? chain(biarc, arcs, 16) : arcs, obstacle, noise, f; runs)
		end
	end
end
