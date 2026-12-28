# The rules for the flux through a side on the plans of the 100 random scenes: result divided by the exact count.
# Usage: julia --project=. scripts/entry_count/side_rules.jl <folder with the scenes *.json>
using JSON, LinearAlgebra, Printf, RiskPlanning, StaticArrays, Statistics
const EC = RiskPlanning.EntryCount
struct Pieces{N, R} <: EC.AbstractSideRule
	rule::R
end
EC._side_integral(p::Pieces{N}, a, b, u0, u1) where {N} = sum(EC._side_integral(p.rule, a, b, u0 + (u1 - u0) * (k - 1) / N, u0 + (u1 - u0) * k / N) for k in 1:N)
const ROBOT = TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2)
const PED = minkowski_difference(box_polygon(1.2, 0.5), regular_polygon(Val(8), 0.25))
read_obstacle(o) = MovingObstacle(SVector{2, Float64}(o["p0"]), SVector{2, Float64}(o["v"]),
	o["half"] === nothing ? PED : box_polygon(1.2 + 2o["half"][1], 0.5 + 2o["half"][2]),
	PredictionError(ROBOT, o["half"] === nothing ? ConstantVelocity(position_std = o["s0"], velocity_std = 0.05, noise = 0.08) : ConstantVelocity(position_std = o["s0"])))
rules = ["one point" => OnePoint(), "sinh, whole side" => OnePointTilted(), "sinh, 2 pieces" => Pieces{2, OnePointTilted}(OnePointTilted()), "sinh, 3 pieces" => Pieces{3, OnePointTilted}(OnePointTilted()),
	"sinh, 5 pieces" => Pieces{5, OnePointTilted}(OnePointTilted()), "3 Gauss points" => GaussPoints{3}(), "4 Gauss points" => GaussPoints{4}(), "5 Gauss points" => GaussPoints{5}(), "upper bound" => UpperBound()]
R = [Float64[] for _ in rules]
for id in 0:99
	D = JSON.parsefile(joinpath(ARGS[1], "$id.json"))
	obs = Tuple(read_obstacle.(sort(D["obs"]; by = o -> o["half"] === nothing)))
	n = length(D["count"]["Q"]) - 1
	path = [SVector(Float64(q[1]), Float64(q[2]), D["count"]["T"] * (k - 1) / n) for (k, q) in enumerate(D["count"]["Q"])]
	N(r) = entry_count(EntryCountCost(obs; rule = r), path)
	ex = N(GaussPoints{12}())
	for (k, r) in enumerate(rules)
		push!(R[k], N(last(r)) / ex)
	end
end
println("plans of the full count in the 100 scenes: rule / exact")
for (k, r) in enumerate(rules)
	@printf("  %-18s median %.4g   5%% %.4g   95%% %.4g   max %.4g\n", first(r), median(R[k]), quantile(R[k], 0.05), quantile(R[k], 0.95), maximum(R[k]))
end
