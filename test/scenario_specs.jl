@testset "TOML scenario specifications" begin
	spec_path = joinpath(@__DIR__, "..", "data", "mujoco", "scenarios", "paper_default.toml")
	spec = load_scenario_spec(spec_path)

	@test spec.name == "paper_default"
	@test length(spec.deterministic_obstacles) == 4
	@test length(spec.uncertain_obstacles) == 6

	rd_problem = build_planning_problem(spec, RDMode(0.3))
	@test rd_problem.bvp.cost isa RDProb
	@test length(rd_problem.bvp.cost.obstacles) == 6
	@test length(rd_problem.checker.boxes) == 36
	@test isempty(rd_problem.checker.balls)

	euclidean_problem = build_planning_problem(spec, EuclideanMode(0.3, 1.5))
	@test euclidean_problem.bvp.cost isa EuclideanLength
	@test !(euclidean_problem.bvp.cost isa RiskCosts)
	@test length(euclidean_problem.checker.boxes) == 36
	@test length(euclidean_problem.checker.balls) == 6
	@test euclidean_problem.checker.balls[1].radius == 0.3
end
