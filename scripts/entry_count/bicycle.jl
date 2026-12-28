# Uncertain heading of a bicycle: rules for the integral over the heading, against simulated vehicles.
# Usage: julia -t auto --project=. scripts/entry_count/bicycle.jl [runs] [cases, e.g. 1,3]
using DrWatson
@quickactivate "RiskPlanning"
using LinearAlgebra, Printf, RiskPlanning, StaticArrays

const BIKE = BicycleDynamics(0.7, 0.6)
const BODY = translate(box_polygon(1.2, 0.5), SVector(0.3, 0.0)) # drawn around the rear axle
const PERSON = regular_polygon(Val(8), 0.25)
const START, P0, H0 = SVector(0.0, 0.0, 0.0), 0.05, 0.03

dead_reckoning(sv, ss) = BicycleError(BIKE; speed_std = sv, steer_std = ss)
feedback(sv, ss) = BicycleError(BIKE; speed_std = sv, steer_std = ss, along = 0.8, lateral = 0.6, heading = 1.2)
still(p, s = 0.1) = PoseObstacle(p, SVector(0.0, 0.0), PERSON, ConstantVelocity(position_std = s))
walker(p, v) = PoseObstacle(p, v, PERSON, ConstantVelocity(position_std = 0.1, velocity_std = 0.05, noise = 0.08))
s_curve() = steer(BIKE, START, SVector(5.0, 1.5, 0.0))

const CASES = (
	("dead reckoning, straight", dead_reckoning(0.1, 0.06), [ArcSegment(0.0, 7.0)], still(SVector(4.3, 1.5))),
	("dead reckoning, straight, closer", dead_reckoning(0.1, 0.045), [ArcSegment(0.0, 7.0)], still(SVector(4.3, 1.1))),
	("dead reckoning, left turn", dead_reckoning(0.1, 0.06), [ArcSegment(0.25, 7.0)], still(SVector(2.2, 2.0))),
	("dead reckoning, S, walker", dead_reckoning(0.1, 0.05), s_curve(), walker(SVector(4.6, -1.0), SVector(0.0, 0.35))),
	("dead reckoning, large error", dead_reckoning(0.1, 0.12), [ArcSegment(0.0, 8.0)], still(SVector(5.0, 2.6))),
	("feedback, straight", feedback(0.15, 0.12), [ArcSegment(0.0, 7.0)], still(SVector(4.0, 0.75), 0.05)),
	("feedback, S, walker", feedback(0.15, 0.12), s_curve(), walker(SVector(4.6, -1.9), SVector(0.0, 0.45))),
)
const RULES = (
	"81 headings" => HeadingGrid(81), "81 headings, upper bound on sides" => HeadingGrid(81; side = UpperBound()), "3 headings at the peak" => PeakHeading{3}(),
	"1 heading at the peak" => PeakHeading{1}(), "flat faces" => FlatFaces(), "heading fixed" => FixedHeading(),
)

function run_case((name, error, path, obstacle); runs = 200_000)
	sim = simulate_bicycle(error, BODY, (obstacle,), START, 1.0, path; position_std = P0, heading_std = H0, runs)
	m = initial_moments(error; position_std = P0, heading_std = H0)
	count(rule; kw...) = pose_entry_count(rule, error, BODY, (obstacle,), START, 1.0, path, m; kw...)
	_, final = count(FixedHeading())
	@printf("%s | heading error at the end %.0f deg | simulated: entries %.5f +- %.5f, collisions %.5f, start %.1e\n",
		name, rad2deg(sqrt(final.cov[3, 3])), sim.entries, sqrt(sim.entries / sim.runs), sim.collision, sim.start)
	for (k, rule) in RULES
		x, _ = count(rule)
		t = minimum(@elapsed(count(rule)) for _ in 1:3)
		@printf("   %-36s %.5f  %.3f x simulated  %8.2f ms\n", k, x, x / sim.entries, 1e3t)
	end
	flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
	runs = isempty(ARGS) ? 200_000 : parse(Int, ARGS[1])
	chosen = length(ARGS) < 2 ? eachindex(CASES) : parse.(Int, split(ARGS[2], ","))
	foreach(i -> run_case(CASES[i]; runs), chosen)
end
