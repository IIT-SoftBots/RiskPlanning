# Time and accuracy of each method on the four plans of the first figure of the paper: one pedestrian, 18 edges, one thread.
# The plans are in paper_plans.json, as the paper has them.
# Usage: julia -t 1 --project=. scripts/entry_count/plan_times.jl [runs of the simulation] [table, *.json]
using Printf, Statistics
include("random_scenes.jl")

const ONE_PEDESTRIAN = Scene(ROBOT, (pedestrian((5.5, -4.4), (0.0, 1.0)),))
paper_plans() = map(JSON.parsefile(joinpath(@__DIR__, "paper_plans.json"))) do D
	n = length(D["Q"]) - 1
	(plan = D["plan"], path = [SVector(q[1], q[2], D["T"] * (k - 1) / n) for (k, q) in enumerate(D["Q"])])
end

"""
The original Risk Density: disks around both bodies, and the covariance of time `t` for the whole plan. It is the cost of a
static obstacle on the path relative to the pedestrian.
"""
function original_rd(scene, t)
	o = only(scene.obstacles)
	covariance = error_moments(scene.robot.error, t).ww + error_moments(o.error, t).ww
	radius = hypot(1.2, 0.5) / 2 + 0.25
	cost = RDProb(SVector(UncertainObstacle(o.motion.position, covariance, radius, 1.0)))
	return function (path)
		relative(x) = SVector(x[1], x[2]) - o.motion.velocity * x[3]
		return sum(cost(relative(path[k]), relative(path[k + 1])) for k in 1:(length(path) - 1))
	end
end
count_with(rule) = (cost = EntryCountCost(ONE_PEDESTRIAN; rule); path -> entry_count(cost, path))
const METHODS = ("original RD, covariance at the start" => original_rd(ONE_PEDESTRIAN, 0.0), "original RD, covariance at 6 s" => original_rd(ONE_PEDESTRIAN, 6.0),
	"RD" => count_with(FirstOrder()), "one point per side" => count_with(OnePoint()), "full count, short formula" => count_with(UpperBound()), "three Gauss points per side" => count_with(GaussPoints{3}()))

"Median time of one call in milliseconds, from batches long enough for the clock."
function milliseconds(f, path; batch = 200)
	f(path)
	return 1e3median(@elapsed(foreach(_ -> Base.donotdelete(f(path)), 1:batch)) / batch for _ in 1:25)
end

if abspath(PROGRAM_FILE) == @__FILE__
	runs = isempty(ARGS) ? 200_000 : parse(Int, ARGS[1])
	reference = EntryCountCost(ONE_PEDESTRIAN; rule = GaussPoints{12}(), nodes = Val(12))
	table = map(paper_plans()) do (plan, path)
		exact = entry_count(reference, path)
		@printf("plan %s: full count %.4e\n", plan, exact)
		rows = Dict(map(METHODS) do (name, f)
			value, ms = f(path), milliseconds(f, path)
			@printf("   %-40s %.4e  %.4f x full count  %.5f ms\n", name, value, value / exact, ms)
			name => Dict("value" => value, "ratio" => value / exact, "ms" => ms)
		end)
		simulate(ONE_PEDESTRIAN, space_time_path(path); runs = 640)
		seconds = @elapsed sim = simulate(ONE_PEDESTRIAN, space_time_path(path); runs)
		@printf("   simulation, %d runs on %d thread(s): P(C) %.4e, %.2f s\n", sim.runs, Threads.nthreads(), sim.collision, seconds)
		Dict("plan" => plan, "count" => exact, "methods" => rows, "simulated" => sim.collision, "simulation_s" => seconds)
	end
	length(ARGS) < 2 || open(io -> JSON.print(io, table, 1), ARGS[2], "w")
end
