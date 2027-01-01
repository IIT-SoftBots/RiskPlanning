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

"Simulated entries if the pose error follows the law of the count exactly: linear, around the mean that the count uses."
function simulate_linear_law(scene, path, first_error; runs, h = 0.005)
	e, o = scene.robot.error, only(scene.obstacles)
	grid, nominal = MC.sample_path(path, h)
	h, speed = grid[2] - grid[1], path.speeds[1]
	shapes = only(MC._contact_pairs(scene.robot.shape, o.shape))
	Q = Matrix(Diagonal([0, 0, 0, 2e.speed_std^2 / e.memory, 2e.steer_std^2 / e.memory]))
	steps = Dict(κ => linear_step(Matrix(EM.drift_matrix(e, speed, κ)), Q, h) for κ in unique(last.(nominal)))
	obstacle_step, L0 = EM.transition(o.error, h), SMatrix{5, 5}(cholesky(Symmetric(first_error.cov)).L)
	moments = accumulate((m, i) -> i == 1 ? first_error : propagate_moments(e, m, speed, nominal[i - 1][3], h), eachindex(grid); init = first_error)
	means = [m.mean for m in moments]
	return MC._average(runs, 7) do rng
		η, w = L0 * randn(rng, SVector{5}), EM.draw(rng, o.error)
		was, entries, started = false, 0, 0
		for (i, (pose, _, κ)) in enumerate(nominal)
			# the error of the obstacle is added to that of the pose, in the frame of the planned pose
			shift = rotation(pose[3])' * w[1, :]
			x = pose_compose(pose, SVector(η[1] + means[i][1] - shift[1], η[2] + means[i][2] - shift[2], η[3] + means[i][3]))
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

"""
Both simulations for an obstacle on one side of the path (`side = 1` or `-1`, mirrored at the closest point), at the
distance where the count is about `goal`.
"""
function compare_laws(name, arcs, obstacle, noise, side; runs, goal = 0.012)
	path, place = ArcPath(START, 1.0, arcs), nominal_position(obstacle.motion, 0.0)
	poses = [end_pose(START, truncate_path(arcs, path_length(arcs) * k / 200)) for k in 0:200]
	nearest = argmin(p -> hypot(p[1] - place[1], p[2] - place[2]), poses)[SVector(1, 2)]
	first_error = initial_moments(noise; position_std = P0, heading_std = H0)
	scene(s) = Scene(Robot(BODY, noise), (still(nearest + side * s * (place - nearest)),))
	count(rule, s) = pose_entry_count(rule, scene(s), path, first_error)[1]
	lo, hi = 0.1, 2.0
	for _ in 1:25
		s = (lo + hi) / 2
		count(ContactLines(), s) > goal ? (lo = s) : (hi = s)
	end
	N, final = pose_entry_count(FULL, scene(lo), path, first_error)
	linear = simulate_linear_law(scene(lo), path, first_error; runs).entries
	bicycle = simulate_rare(scene(lo), path, first_error; runs)
	@printf("%-11s side %2d, heading error %4.1f deg: count %.5f, over its own law %.3f (+- %.1f%%), over bicycles %.3f (+- %.1f%%), bound / P(C) %.3f\n",
		name, side, rad2deg(sqrt(final.cov[3, 3])), N, N / linear, 100 / sqrt(runs * linear), N / bicycle.entries, 100bicycle.entries_error / bicycle.entries, count(HeadingBound(), lo) / bicycle.collision)
end

if abspath(PROGRAM_FILE) == @__FILE__
	runs = isempty(ARGS) ? 200_000 : parse(Int, ARGS[1])
	noises = ("feedback" => feedback(0.1, 0.06), "feedback, noise of the scenarios F and G" => feedback(0.15, 0.12), "dead reckoning" => dead_reckoning(0.1, 0.06))
	for (kind, noise) in noises
		println(kind)
		for (name, arcs, obstacle) in PATHS, side in (1, -1)
			compare_laws(name, length(arcs) > 1 ? chain(biarc, arcs, 16) : arcs, obstacle, noise, side; runs)
		end
	end
end
