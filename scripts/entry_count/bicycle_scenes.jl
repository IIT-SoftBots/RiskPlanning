# The bicycle in the scenes of the paper: the space-time graph with a heading against a fixed set of routes, and the two
# ways to treat its uncertainty. Every plan is counted with its real uncertainty and simulated.
# Usage: julia -t auto --project=. scripts/entry_count/bicycle_scenes.jl <results.json> [number of scenes] [one planner, to add to the file]
using JSON, Printf, RiskPlanning, StaticArrays, Statistics
using RiskPlanning.SceneProblems: travel_time

graph(n; kw...) = SpaceTimeGraph(; n_samples = n, seed = 1, reach = 3.0, sampler = SpaceTimeSampler(goal_bias = 0.03), kw...)
const PLANNERS = ("routes" => (FixedRoutes(), false), "graph 5000" => (graph(5000), false), "graph 20000" => (graph(20_000), false), "graph 5000, again" => (graph(5000), true),
	"graph 10000, again" => (graph(10_000), true), "carried 5000, again" => (graph(5000; uncertainty = :carried), true),
	"graph 5000, 6 ways" => (graph(5000; ways = 6), true))

"The probability that a run collides: guided runs."
simulated(problem, path; runs = 4000) = simulate_rare(problem.scene, path, problem.first_error; runs)

function run_scene(k, row = Dict{String, Any}("scene" => k); planners = PLANNERS)
	problem = SceneProblem(paper_scene(k; robot = bicycle_robot()); objective = SoftRiskLimit(0.01))
	for (name, (planner, refine)) in planners
		s = Base.CoreLogging.with_logger(() -> plan!(planner, problem; refine), Base.CoreLogging.NullLogger())
		s.status == :success || (row[name] = nothing; continue)
		sim = simulated(problem, s.path)
		row[name] = Dict("value" => s.value, "N" => s.entries, "T" => travel_time(s.path), "P" => sim.collision, "P_error" => sim.collision_error, "E" => sim.entries, "seconds" => s.planning_time, "again_seconds" => s.refinement_time,
			"start" => collect(s.path.start), "arcs" => [[a.curvature, a.length, v] for (a, v) in zip(s.path.arcs, s.path.speeds)])
	end
	return row
end

function report(rows)
	value(r, name) = r[name] === nothing ? Inf : r[name]["value"]
	best = [minimum(value(r, name) for (name, _) in PLANNERS) for r in rows]
	@printf("%-20s %8s %9s %9s %9s %11s %11s %9s %12s %10s %9s\n", "", "found", "N median", "P median", "T median", "N <= 1 %", "value", "worst", "N / E sim.", "search [s]", "again [s]")
	for (name, _) in PLANNERS
		found = [r for r in rows if r[name] !== nothing]
		get_(key) = [r[name][key] for r in found]
		loss = [value(r, name) - b for (r, b) in zip(rows, best)]
		@printf("%-20s %7.0f%% %9.5f %9.5f %9.2f %10.0f%% %11.3f %9.2f %12.3f %10.2f %9.2f\n", name, 100length(found) / length(rows), median(get_("N")), median(get_("P")), median(get_("T")), 100mean(get_("N") .<= 0.0105),
			median(loss), maximum(loss), median(get_("N") ./ get_("E")), median(get_("seconds")), median(get_("again_seconds")))
	end
end

if abspath(PROGRAM_FILE) == @__FILE__
	n = parse(Int, get(ARGS, 2, "40"))
	run_scene(1; planners = length(ARGS) < 3 ? PLANNERS : filter(p -> first(p) == ARGS[3], PLANNERS)) # compilation, so that the times are those of the planners
	rows = length(ARGS) < 3 ? [run_scene(k) for k in 1:n] : [run_scene(k, r; planners = filter(p -> first(p) == ARGS[3], PLANNERS)) for (k, r) in enumerate(JSON.parsefile(ARGS[1])[1:n])]
	report(rows)
	open(io -> JSON.print(io, rows), ARGS[1], "w")
end
