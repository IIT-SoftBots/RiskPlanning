# The rules for the flux through a side on the plans of the 100 random scenes: result divided by the exact count, and time.
# Usage: julia --project=. scripts/entry_count/side_rules.jl <results of scenes.jl run, *.json> [table, *.json]
using JSON, LinearAlgebra, Printf, RiskPlanning, StaticArrays, Statistics
include("random_scenes.jl")
const EC = RiskPlanning.EntryCount
"A rule applied to `N` equal pieces of each side."
struct Pieces{N, R} <: EC.AbstractSideRule
	rule::R
end
EC._side_integral(p::Pieces{N}, a, b, u0, u1) where {N} = sum(EC._side_integral(p.rule, a, b, u0 + (u1 - u0) * (k - 1) / N, u0 + (u1 - u0) * k / N) for k in 1:N)
pieces(N, rule) = Pieces{N, typeof(rule)}(rule)

const SIDE_RULES = ("Risk Density" => FirstOrder(), "one point" => OnePoint(), "sinh, whole side" => OnePointTilted(), "sinh, 3 pieces" => pieces(3, OnePointTilted()), "sinh, 5 pieces" => pieces(5, OnePointTilted()),
	"3 Gauss points" => GaussPoints{3}(), "4 Gauss points" => GaussPoints{4}(), "upper bound" => UpperBound(), "lower bound" => LowerBound())

function compare(results)
	ratios, times = [Float64[] for _ in SIDE_RULES], [Float64[] for _ in SIDE_RULES]
	for ((scene, _), row) in zip(paper_scenes(), results)
		path = [SVector{3, Float64}(x) for x in row["count"]["path"]]
		exact = entry_count(EntryCountCost(scene; rule = GaussPoints{12}()), path)
		for (k, (_, rule)) in enumerate(SIDE_RULES)
			cost = EntryCountCost(scene; rule)
			push!(ratios[k], entry_count(cost, path) / exact)
			push!(times[k], minimum(@elapsed(entry_count(cost, path)) for _ in 1:20))
		end
	end
	return map(enumerate(SIDE_RULES)) do (k, (name, _))
		r = Dict("rule" => name, "median" => median(ratios[k]), "low" => quantile(ratios[k], 0.05), "high" => quantile(ratios[k], 0.95), "min" => minimum(ratios[k]), "max" => maximum(ratios[k]), "ms" => 1e3median(times[k]))
		@printf("  %-18s median %.4g   5%% %.4g   95%% %.4g   min %.4g   max %.4g   %.3f ms per plan\n", name, r["median"], r["low"], r["high"], r["min"], r["max"], r["ms"])
		r
	end
end
if abspath(PROGRAM_FILE) == @__FILE__
	D = JSON.parsefile(ARGS[1])
	D["source"] == "paper" || error("needs the plans for the scenes of the paper")
	table = compare(D["scenes"])
	length(ARGS) < 2 || open(io -> JSON.print(io, table, 1), ARGS[2], "w")
end
