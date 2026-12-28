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

	@testset "H2 and H3 are two errors of one simulation" begin
		# the path returns to the same place: H3 meets the same obstacle again, H2 a new one
		cost = RDProb(SVector(UncertainObstacle(SVector(1.0, 0.8), SMatrix{2, 2}(0.25, 0.0, 0.0, 0.25), 0.2, 1.0)))
		once = [SVector(-3.0, 0.0), SVector(5.0, 0.0)]
		thrice = [once[1], once[2], once[1], once[2]]
		h2, h3 = mc_simulation_h2(thrice, cost, 200_000), mc_simulation_h3(thrice, cost, 200_000)
		single = mc_simulation_h3(once, cost, 200_000)
		@test h3 ≈ single atol = 0.006
		# H2 has the closed form 1 - (1 - P₀) exp(-Λ), with Λ the entry count and P₀ = 0 here
		Λ = entry_count(EntryCountCost(Scene(cost); rule = GaussPoints{6}(), nodes = Val(20), corner_sides = 8), [SVector(p..., t) for (p, t) in zip(once, (0.0, 8.0))])
		@test h3 ≈ Λ rtol = 0.03
		@test h2 ≈ 1 - exp(-3Λ) rtol = 0.03
	end

	@testset "a scenario is validated with its true shapes" begin
		scenario(obstacle) = ScenarioSpec("room", AxisAlignedBox(SVector(-1.0, -3.0), SVector(7.0, 3.0)), false, nothing, SVector(0.0, 0.0), GoalState(SVector(6.0, 0.0), 0.1),
			0.28, SVector(0.0, 0.0), 0.0, :gaussian, RiskPlanning.Scenarios.NominalObstacleSpec{2, Float64}[], RiskPlanning.Scenarios.UncertainObstacleSpec{2, Float64}[obstacle])
		covariance, path = SMatrix{2, 2}(0.04, 0.0, 0.0, 0.04), [SVector(0.0, 0.0), SVector(6.0, 0.0)]
		cost(spec) = build_planning_problem(spec).bvp.cost
		round = scenario(UncertainDiskSpec(SVector(3.0, 0.8), 0.3, covariance, 1.0))
		@test mc_simulation_h3(path, round, 100_000) ≈ mc_simulation_h3(path, cost(round), 100_000) rtol = 0.05
		# a desk is not its circumscribed disk
		desk = scenario(UncertainBoxSpec(SVector(3.0, 1.2), SVector(1.6, 0.8), covariance, 1.0, nothing))
		count = entry_count(EntryCountCost(Scene(desk); rule = GaussPoints{6}(), nodes = Val(20), corner_sides = 6), [SVector(p..., p[1]) for p in path])
		@test mc_simulation_h3(path, desk, 400_000) ≈ count rtol = 0.1
		@test mc_simulation_h3(path, cost(desk), 100_000) > 50count
	end

	@testset "heavy tails and 3D" begin
		cauchy = RDProb(SVector(UncertainObstacle(SVector(1.0, 0.8), SMatrix{2, 2}(0.05, 0.0, 0.0, 0.05), 0.2, 1.0; dist_type = :cauchy)))
		@test 0 < mc_simulation_h3([SVector(-3.0, 0.0), SVector(5.0, 0.0)], cauchy, 20_000) < 1
		ball = RDProb(SVector(UncertainObstacle(SVector(1.0, 0.0, 0.0), SMatrix{3, 3}(0.01I), 1.0, 1.0)))
		@test mc_simulation_h3([SVector(-3.0, 0.0, 0.0), SVector(5.0, 0.0, 0.0)], ball, 1_000) == 1
	end
end
