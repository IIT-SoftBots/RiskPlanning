using LinearAlgebra
using RiskPlanning
using StaticArrays

@testset "Risk of an edge in 3D and chance constraints" begin
	obstacle = UncertainObstacle(SVector(0.5, 0.6, 0.4), SMatrix{3, 3}(0.3I), 0.2, 1.0)
	density(a, b) = RiskPlanning.RiskComputation.risk_density_single(a, b, 1.0, obstacle)
	a, b = SVector(0.0, 0.0, 0.0), SVector(1.0, 1.0, 1.0)
	@test density(Vector(a), Vector(b)) ≈ density(a, b) rtol = 1e-5

	flat = UncertainObstacle(SVector(0.0, 0.0), SMatrix{2, 2}(0.04, 0.0, 0.0, 0.04), 0.2, 1.0)
	chance = RiskPlanning.CCProb(SVector(flat), SVector(UncPoly([SVector(1.0, 0.0)], [0.2])))
	@test chance(SVector(-1.0, 0.0), SVector(0.0, 0.0)) ≈ 0.15865525393 rtol = 1e-8
end
