using LinearAlgebra
using Random
using RiskPlanning
using RiskPlanning.Geometry: sweep_intersecting, overlap
using StaticArrays

@testset "Shapes" begin
	rng = Xoshiro(5)
	point(s = 1.0) = s * randn(rng, SVector{2})
	box, person = box_polygon(1.2, 0.5, 0.3), disk(0.25)

	@testset "collision sets agree with the overlap of the shapes" begin
		for (A, B) in ((box, person), (box, regular_polygon(Val(8), 0.25)), (box, capsule(SVector(-0.3, 0.0), SVector(0.4, 0.2), 0.1)), (person, person))
			K, a, b = minkowski_difference(A, B), RiskPlanning.Geometry.rounded(A), RiskPlanning.Geometry.rounded(B)
			@test all(z -> (z in K) == overlap(a.core, b.core, z, a.radius + b.radius), [point(0.7) for _ in 1:3000])
		end
	end

	@testset "a swept point touches what a fine walk touches" begin
		shapes = (box, person, capsule(SVector(-0.3, 0.0), SVector(0.4, 0.2), 0.1), Ball(SVector(0.1, 0.0), 0.3), AxisAlignedBox(SVector(-0.3, -0.2), SVector(0.4, 0.2)),
			CompoundShape((box_polygon(1.0, 0.2), translate(box_polygon(0.2, 1.0), SVector(0.5, 0.4)))))
		for S in shapes
			moves = [(point(), point()) for _ in 1:500]
			walks((a, b)) = any(t -> a + t * (b - a) in S, range(0, 1; length = 4001))
			# a walk may miss a graze, and never finds a contact that is not there
			@test all(m -> sweep_intersecting(S, m...) || !walks(m), moves)
			@test count(m -> sweep_intersecting(S, m...) != walks(m), moves) <= 2
		end
	end

	@testset "tangents around rounded corners" begin
		P = outer_polygon(RoundedPolygon(box, 0.3); corner_sides = 3)
		@test length(P.vertices) == 16
		@test all(x -> !(x in RoundedPolygon(box, 0.3)) || x in P, [point() for _ in 1:3000])
		@test maximum(v -> norm(v), outer_polygon(disk(1.0); corner_sides = 4).vertices) ≈ 1 / cospi(1 / 16)
	end
end
