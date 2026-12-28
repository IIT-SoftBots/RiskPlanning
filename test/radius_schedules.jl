using Random
using RiskPlanning
using StaticArrays

@testset "Radius schedules" begin
	at(schedule, n, d) = schedule(0.7, 10^9, n, d)
	for d in (2, 3)
		free, near = OptimalRadius(500), NearOptimalRadius(500)
		@test all(at(s, n, d) == 0.7 for s in (free, near), n in (1, 10, 500))
		# the formulas of the paper, with the constant that makes the radius continuous at the start
		@test at(free, 80_000, d) ≈ 0.7 * 500^(1 / (d + 2)) * 80_000^(-1 / (d + 2))
		@test at(near, 80_000, d) ≈ 0.7 * (log(80_000) / 80_000)^(1 / (d + 1)) / (log(500) / 500)^(1 / (d + 1))
		@test all(issorted([at(s, n, d) for n in 1:97:50_000]; rev = true) for s in (free, near))
		# condition of the proof: n ϱ^(d+1) / log(n) grows without bound, and stays constant in the near-optimal case
		margin(s, n) = n * at(s, n, d)^(d + 1) / log(n)
		@test margin(free, 10^12) > 2margin(free, 10^8) > 4margin(free, 10^4)
		@test margin(near, 10^12) ≈ margin(near, 10^4)
	end
	@test_throws ArgumentError OptimalRadius(2)

	problem = get_paper_scenario(mode = HybridMode(0.3, 0.01))
	for schedule in (OptimalRadius(300), NearOptimalRadius(300)), planner in (RRTStar, BITStar)
		Random.seed!(4)
		@test is_successful(plan!(planner(; n_samples = 2500, search_radius_factor = 0.5, radius_computer = schedule), problem))
	end
end
