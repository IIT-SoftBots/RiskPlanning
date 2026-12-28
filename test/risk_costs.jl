using LinearAlgebra
using Random
using RiskPlanning
using RiskPlanning.RiskComputation: cost_rate
using RiskPlanning.Steering: step_for_cost, steer_towards
using StaticArrays

@testset "Risk of an edge" begin
	# for a small ball the cost is the probability of touching it, in the plane and in space
	for N in (2, 3), dist_type in (:gaussian, :cauchy)
		ball = UncertainObstacle(SVector{N}(0.1, ntuple(_ -> 0.3, N - 1)...), SMatrix{N, N}(0.2I), 0.05, 1.0; dist_type)
		from = SVector{N}(-6.0, ntuple(_ -> 0.0, N - 1)...)
		@test RDProb(SVector(ball))(from, -from) ≈ mc_simulation_h3([from, -from], RDProb(SVector(ball)), 400_000) rtol = 0.08
	end

	flat = UncertainObstacle(SVector(0.0, 0.0), SMatrix{2, 2}(0.04, 0.0, 0.0, 0.04), 0.2, 1.0)
	chance = RiskPlanning.CCProb(SVector(flat), SVector(UncPoly([SVector(1.0, 0.0)], [0.2])))
	edge = (SVector(-1.0, 0.0), SVector(0.0, 0.0))
	@test CCProbSteering(SVector(flat), SVector(UncPoly([SVector(1.0, 0.0)], [0.2])), 0.3)(edge...) == chance(edge...)
	@test chance(SVector(-1.0, 0.0), SVector(0.0, 0.0)) ≈ 0.15865525393 rtol = 1e-8
end

@testset "Steering stops at the requested risk" begin
	rng = Xoshiro(4)
	random_cost(N, dist_type, make) = make(SVector{3}(UncertainObstacle(SVector{N}(0.5 .+ 0.4randn(rng, N)), SMatrix{N, N}((0.05 + 0.25rand(rng)) * I), 0.2, 1 + rand(rng); dist_type) for _ in 1:3))
	for N in (2, 3), dist_type in (:gaussian, :cauchy), make in (RDProb, RDRisk, o -> RDProbHybrid(o, 0.05))
		edges = map(1:200) do _
			from = SVector{N}(rand(rng, N))
			(random_cost(N, dist_type, make), from, from + 0.5normalize(SVector{N}(randn(rng, N))), 0.05 + 0.9rand(rng))
		end
		reached = map(edges) do (cost, from, to, f)
			target = f * cost(from, to)
			cost(from, from + step_for_cost(cost, from, to, target) * (to - from)) / target
		end
		@test all(x -> 1 - 2e-6 < x <= 1 + 1e-12, reached)
		# the rate is the derivative of the cost by the end of the edge
		@test all(edges) do (cost, from, to, _)
			u, h = normalize(to - from), 1e-4
			isapprox((cost(from, to + h * u) - cost(from, to - h * u)) / 2h, cost_rate(cost, to); rtol = 1e-2, atol = 2e-3)
		end
	end
	bvp = get_paper_scenario(mode = HybridMode(0.3, 0.01)).bvp
	from, to = SVector(4.0, 3.6), SVector(4.0, 5.0)
	bound = bvp(from, from + 0.3normalize(to - from)) / 2
	x, c = steer_towards(bvp, from, to, 0.3, bound)
	@test c <= bound
	@test c ≈ bound rtol = 1e-5
	@test c == bvp(from, x)
end
