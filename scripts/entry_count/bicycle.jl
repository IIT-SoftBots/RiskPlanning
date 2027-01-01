# Uncertain heading of a bicycle: rules for the integral over the heading, against simulated vehicles.
# Usage: julia -t auto --project=. scripts/entry_count/bicycle.jl [runs] [cases, e.g. 1,3] [file for the results, *.json]
using DrWatson
@quickactivate "RiskPlanning"
using JSON, LinearAlgebra, Printf, RiskPlanning, StaticArrays

const BIKE = BicycleDynamics(0.7, 0.6)
const BODY = translate(box_polygon(1.2, 0.5), SVector(0.3, 0.0)) # drawn around the rear axle
const PERSON = regular_polygon(Val(8), 0.25)
const START, P0, H0 = SVector(0.0, 0.0, 0.0), 0.05, 0.03

dead_reckoning(sv, ss) = BicycleError(BIKE; speed_std = sv, steer_std = ss)
feedback(sv, ss) = BicycleError(BIKE; speed_std = sv, steer_std = ss, along = 0.8, lateral = 0.6, heading = 1.2)
still(p, s = 0.1; shape = PERSON) = Obstacle(shape, p, ConstantVelocity(position_std = s))
walker(p, v; shape = PERSON) = Obstacle(shape, LinearMotion(p, v), ConstantVelocity(position_std = 0.1, velocity_std = 0.05, noise = 0.08))
s_curve() = steer(BIKE, START, SVector(5.0, 1.5, 0.0))
"""
Weave between two people: over the first and under the second. The heading swings as three half waves, `±θ sin(π s / l)`,
so the path starts and ends straight ahead; the curvature is the slope of the heading. Cut into arcs of 25 cm.
"""
function weave(; humps = ((0.65, 2.5), (-0.75, 4.2), (0.65, 2.5)), piece = 0.25)
	return reduce(vcat, map(humps) do (θ, l)
		n = round(Int, l / piece)
		[ArcSegment(θ * (sin(π * k / n) - sin(π * (k - 1) / n)) / (l / n), l / n) for k in 1:n]
	end)
end
const WEAVE_PEOPLE = (still(SVector(2.45, 0.2)), still(SVector(6.45, 0.15)))

cases(; shape = PERSON) = (
	("dead reckoning, straight", dead_reckoning(0.1, 0.06), [ArcSegment(0.0, 7.0)], still(SVector(4.3, 1.5); shape)),
	("dead reckoning, straight, closer", dead_reckoning(0.1, 0.045), [ArcSegment(0.0, 7.0)], still(SVector(4.3, 1.1); shape)),
	("dead reckoning, left turn", dead_reckoning(0.1, 0.06), [ArcSegment(0.25, 7.0)], still(SVector(2.2, 2.0); shape)),
	("dead reckoning, S, walker", dead_reckoning(0.1, 0.05), s_curve(), walker(SVector(4.6, -1.0), SVector(0.0, 0.35); shape)),
	("dead reckoning, large error", dead_reckoning(0.1, 0.12), [ArcSegment(0.0, 8.0)], still(SVector(5.0, 2.6); shape)),
	("feedback, straight", feedback(0.15, 0.12), [ArcSegment(0.0, 7.0)], still(SVector(4.0, 0.75), 0.05; shape)),
	("feedback, S, walker", feedback(0.15, 0.12), s_curve(), walker(SVector(4.6, -1.9), SVector(0.0, 0.45); shape)),
	("dead reckoning, slalom", dead_reckoning(0.1, 0.06), weave(), WEAVE_PEOPLE),
	("feedback, slalom", feedback(0.1, 0.06), weave(), WEAVE_PEOPLE),
)
"Reference: the integral over heading, side and time, with many points in each."
const FULL = HeadingGrid(161; side = GaussPoints{12}())
const RULES = (
	"161 headings, 12 points per side" => FULL,
	"81 headings" => HeadingGrid(81), "81 headings, upper bound on sides" => HeadingGrid(81; side = UpperBound()), "3 headings at the peak" => PeakHeading{3}(),
	"1 heading at the peak" => PeakHeading{1}(), "flat faces" => FlatFaces(), "contact lines, 3 points" => ContactLines{3}(), "contact lines, 5 points" => ContactLines{5}(), "contact lines, 9 points" => ContactLines{9}(),
	"bound over all headings" => HeadingBound(), "heading fixed" => FixedHeading(),
)

"Scene, path and first error of a case."
problem((name, error, arcs, obstacle)) =
	Scene(Robot(BODY, error), obstacle isa Tuple ? obstacle : (obstacle,)), ArcPath(START, 1.0, arcs), initial_moments(error; position_std = P0, heading_std = H0)

function run_case(case; runs = 200_000)
	scene, path, first_error = problem(case)
	t_sim = @elapsed sim = simulate(scene, path, first_error; runs)
	count(rule) = pose_entry_count(rule, scene, path, first_error)
	_, final = count(FixedHeading())
	result = Dict{String, Any}("case" => case[1], "heading_deg" => rad2deg(sqrt(final.cov[3, 3])), "position_std" => sqrt(max(final.cov[1, 1], final.cov[2, 2])),
		"entries" => sim.entries, "collision" => sim.collision, "start" => sim.start, "runs" => sim.runs, "simulation_s" => t_sim)
	@printf("%s | heading error at the end %.0f deg | simulated: entries %.5f +- %.5f, collisions %.5f, start %.1e\n",
		case[1], rad2deg(sqrt(final.cov[3, 3])), sim.entries, sqrt(sim.entries / sim.runs), sim.collision, sim.start)
	for (k, rule) in RULES
		x, _ = count(rule)
		t = minimum(@elapsed(count(rule)) for _ in 1:3)
		result[k] = Dict("count" => x, "ms" => 1e3t)
		@printf("   %-36s %.5f  %.3f x simulated  %8.2f ms\n", k, x, x / sim.entries, 1e3t)
	end
	flush(stdout)
	return result
end

if abspath(PROGRAM_FILE) == @__FILE__
	runs = isempty(ARGS) ? 200_000 : parse(Int, ARGS[1])
	chosen = length(ARGS) < 2 ? eachindex(cases()) : parse.(Int, split(ARGS[2], ","))
	results = map(i -> run_case(cases()[i]; runs), chosen)
	length(ARGS) < 3 || open(io -> JSON.print(io, results, 1), ARGS[3], "w")
end
