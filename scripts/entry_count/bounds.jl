# How good are the bounds of the flux through a side? Random inertial laws, mild and strongly stretched.
# Usage: julia --project=. scripts/entry_count/bounds.jl
using DrWatson
@quickactivate "RiskPlanning"
using LinearAlgebra, Printf, Random, RiskPlanning, StaticArrays, Statistics
using RiskPlanning.EntryCount: JointCovariance
using RiskPlanning.GaussianIntegrals: log_positive_part
# curvature of log psi is monotone?
xs = -40:0.001:40; c = [log_positive_part(x)[3] for x in xs]
println("curvature of -log psi: range ", extrema(c), "  largest increase ", maximum(diff(c)))
rules = ("one point" => OnePoint(), "one point sinh" => OnePointTilted(), "upper" => UpperBound(), "lower" => LowerBound(), "log-quadratic" => LogQuadratic(), "3 Gauss" => GaussPoints{3}(), "6 Gauss" => GaussPoints{6}())
function sample(rng, stretch, size)
	Q = qr(randn(rng, 4, 4)).Q * Matrix(I, 4, 4); D = Diagonal(exp.(log(stretch) .* rand(rng, 4)))
	S = SMatrix{4,4}(Q * D * Q'); ww = S[SVector(1,2),SVector(1,2)]; vw = S[SVector(3,4),SVector(1,2)]; vv = S[SVector(3,4),SVector(3,4)]
	J = JointCovariance(SMatrix{2,2}((ww+ww')/2), SMatrix{2,2}(vw), SMatrix{2,2}((vv+vv')/2)); sd = sqrt(maximum(eigvals(Symmetric(Matrix(ww)))))
	th = 2π*rand(rng); r = (1.5 + 3.5rand(rng)); u = SVector(cos(th), sin(th)); g = r * u * sqrt(1/dot(u, J.ww_inv*u))
	S = box_polygon(size*sd*(.2+rand(rng)), size*sd*(.2+rand(rng)), 2π*rand(rng))
	return J, Boundary(S), g, randn(rng, SVector{2}) * 1.5 * sqrt(tr(vv)/2)
end
for (st, sz) in ((3., 1.), (30., 1.), (1000., 1.), (1000., 4.), (30., .3))
	rng = Xoshiro(1); R = [Float64[] for _ in rules]
	for _ in 1:20000
		J, S, g, dg = sample(rng, st, sz); ex = entry_rate(GaussPoints{60}(), J, S, g, dg); ex > 1e-60 || continue
		for (k, r) in enumerate(rules); push!(R[k], entry_rate(last(r), J, S, g, dg) / ex); end
	end
	println("\neigenvalue ratio up to $st, body size $sz")
	for (k, r) in enumerate(rules); x = sort(R[k]); q(p) = x[clamp(round(Int, p*length(x)), 1, length(x))]
		@printf("  %-15s min %.4g  1%% %.4g  median %.5g  99%% %.4g  max %.4g | below 1: %.4f above 1: %.4f\n", first(r), x[1], q(.01), q(.5), q(.99), x[end], mean(x .< 1 - 1e-7), mean(x .> 1 + 1e-7)); end
end
# cost of one rate of a rectangle
rng = Xoshiro(2); D = [sample(rng, 30., 1.) for _ in 1:2000]
bench(r, D) = (s = 0.; for (J, S, g, dg) in D; s += entry_rate(r, J, S, g, dg); end; s)
println()
for (n, r) in (rules..., "RD" => FirstOrder())
	bench(r, D); t = minimum(@elapsed(bench(r, D)) for _ in 1:40); @printf("  %-15s %.0f ns per rate (4 sides)\n", n, 1e9t / length(D))
end
