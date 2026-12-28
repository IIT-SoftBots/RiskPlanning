using LinearAlgebra
using RiskPlanning
using StaticArrays

@testset "Risk of an edge in 3D and chance constraints" begin
	obstacle = UncertainObstacle(SVector(0.5, 0.6, 0.4), SMatrix{3, 3}(0.3I), 0.2, 1.0)
	density(a, b) = RiskPlanning.RiskComputation.risk_density_single(a, b, 1.0, obstacle)
	a, b = SVector(0.0, 0.0, 0.0), SVector(1.0, 1.0, 1.0)
	@test density(Vector(a), Vector(b)) ≈ density(a, b) rtol = 1e-5

	# for a small ball the cost is the probability of touching it, in the plane and in space
	for N in (2, 3), dist_type in (:gaussian, :cauchy)
		ball = UncertainObstacle(SVector{N}(0.1, ntuple(_ -> 0.3, N - 1)...), SMatrix{N, N}(0.2I), 0.05, 1.0; dist_type)
		from = SVector{N}(-6.0, ntuple(_ -> 0.0, N - 1)...)
		@test RDProb(SVector(ball))(from, -from) ≈ mc_simulation_h3([from, -from], RDProb(SVector(ball)), 400_000) rtol = 0.08
	end

	flat = UncertainObstacle(SVector(0.0, 0.0), SMatrix{2, 2}(0.04, 0.0, 0.0, 0.04), 0.2, 1.0)
	chance = RiskPlanning.CCProb(SVector(flat), SVector(UncPoly([SVector(1.0, 0.0)], [0.2])))
	@test chance(SVector(-1.0, 0.0), SVector(0.0, 0.0)) ≈ 0.15865525393 rtol = 1e-8
end
