using LinearAlgebra
using Random
using RiskPlanning
using RiskPlanning.ErrorModels: draw, transition, advance, displace
using StaticArrays
using Statistics

@testset "Scenes and simulation" begin
	rng = Xoshiro(5)

	@testset "sides between the parts of a compound shape are not counted" begin
		covariance = joint_covariance(SettledError(SMatrix{2, 2}(0.3, 0.1, 0.1, 0.2), SMatrix{2, 2}(0.2, 0.0, 0.0, 0.3)), 0.0)
		whole = box_polygon(2.0, 0.6)
		halves = CompoundShape((translate(box_polygon(1.0, 0.6), SVector(-0.5, 0.0)), translate(box_polygon(1.0, 0.6), SVector(0.5, 0.0))))
		overlapping = CompoundShape((translate(box_polygon(1.4, 0.6), SVector(-0.3, 0.0)), translate(box_polygon(1.2, 0.6), SVector(0.4, 0.0))))
		rate(S) = entry_rate(GaussPoints{20}(), covariance, S, SVector(1.4, 0.3), SVector(-1.0, 0.1))
		@test rate(Boundary(halves)) ≈ rate(whole) rtol = 1e-6
		@test rate(Boundary(overlapping)) ≈ rate(whole) rtol = 1e-6
	end

	@testset "each error model has the moments that the count uses" begin
		for e in (TrackingLoop(Kp = 4.0, Kd = 3.0, position_std = 0.2), ConstantVelocity(position_std = 0.1, velocity_std = 0.2, noise = 0.3), FrozenError(SMatrix{2, 2}(0.3, 0.1, 0.1, 0.2)))
			step = transition(e, 0.35)
			ends = map(1:40_000) do _
				z = draw(rng, e)
				for _ in 1:4
					z = advance(rng, e, z, step)
				end
				displace(zero(SVector{2, Float64}), e, z)
			end
			@test cov(ends) ≈ error_moments(e, 1.4).ww rtol = 0.04
		end
	end
end
