using LinearAlgebra
using Random
using RiskPlanning
using StaticArrays

using LinearAlgebra
using Random

@testset "TOML scenario specifications" begin
	spec_path = joinpath(@__DIR__, "..", "data", "mujoco", "scenarios", "paper_default.toml")
	spec = load_scenario_spec(spec_path)

	@test spec.name == "paper_default"
	@test !spec.physical_walls
	@test isnothing(spec.generation_seed)
	@test planning_workspace(spec) == spec.workspace
	@test length(spec.deterministic_obstacles) == 4
	@test length(spec.uncertain_obstacles) == 6

	rd_problem = build_planning_problem(spec, RDMode(0.3))
	@test rd_problem.bvp.cost isa RDProb
	@test length(rd_problem.bvp.cost.obstacles) == 6
	@test length(rd_problem.checker.boxes) == 20
	@test length(rd_problem.checker.balls) == 16

	euclidean_problem = build_planning_problem(spec, EuclideanMode(0.3, 1.5))
	@test euclidean_problem.bvp.cost isa EuclideanLength
	@test !(euclidean_problem.bvp.cost isa RiskCosts)
	@test length(euclidean_problem.checker.boxes) == 20
	@test length(euclidean_problem.checker.balls) == 22
	@test euclidean_problem.checker.balls[17].r ≈ 0.3
end

@testset "Seeded physical-room scenario specifications" begin
	spec = generate_seeded_scenario_spec(42)
	repeated = generate_seeded_scenario_spec(42)

	@test spec.name == "generated_tidybot_seed_00000042"
	@test spec.physical_walls
	@test spec.generation_seed == 42
	@test length(spec.deterministic_obstacles) == 2
	@test length(spec.uncertain_obstacles) == 3
	@test scenario_spec_dict(spec) == scenario_spec_dict(repeated)

	clearance = spec.robot_radius + spec.tracking_margin
	planner_workspace = planning_workspace(spec)
	@test planner_workspace.lo ≈ spec.workspace.lo .+ clearance
	@test planner_workspace.hi ≈ spec.workspace.hi .- clearance
	@test spec.start in planner_workspace
	@test spec.goal.region.c in planner_workspace

	for obstacle in spec.deterministic_obstacles
		@test all(spec.workspace.lo .<= obstacle.lo)
		@test all(obstacle.hi .<= spec.workspace.hi)
	end
	for obstacle in spec.uncertain_obstacles
		@test all(spec.workspace.lo .<= obstacle.mean .- obstacle.radius)
		@test all(obstacle.mean .+ obstacle.radius .<= spec.workspace.hi)
		for deterministic in spec.deterministic_obstacles
			closest = clamp.(obstacle.mean, deterministic.lo, deterministic.hi)
			@test norm(obstacle.mean - closest) >= obstacle.radius
		end
	end

	problem = build_planning_problem(spec, RDMode(0.3))
	@test problem.workspace.lo ≈ planner_workspace.lo
	@test problem.workspace.hi ≈ planner_workspace.hi

	realizations = sample_h3_realizations(spec; seed = 2_042, n_rollouts = 5)
	@test length(realizations) == 5
	for realization in realizations
		for (center, obstacle) in zip(realization.uncertain_centers, spec.uncertain_obstacles)
			@test all(spec.workspace.lo .<= center .- obstacle.radius)
			@test all(center .+ obstacle.radius .<= spec.workspace.hi)
			for deterministic in spec.deterministic_obstacles
				closest = clamp.(center, deterministic.lo, deterministic.hi)
				@test norm(center - closest) >= obstacle.radius
			end
		end
	end

	mktempdir() do directory
		path = joinpath(directory, "nested", "$(spec.name).toml")
		@test write_scenario_spec(path, spec) == path
		roundtrip = load_scenario_spec(path)
		@test scenario_spec_dict(roundtrip) == scenario_spec_dict(spec)
	end
end

@testset "TidyBot-scale paper scenario" begin
	base_path = joinpath(@__DIR__, "..", "data", "mujoco", "scenarios", "paper_default.toml")
	scaled_path = joinpath(@__DIR__, "..", "data", "mujoco", "scenarios", "paper_default_tidybot.toml")
	base = load_scenario_spec(base_path)
	scaled = load_scenario_spec(scaled_path)
	scale = 0.2838940391676091 / 0.1

	@test scaled.name == "paper_default_tidybot"
	@test scaled.robot_radius ≈ 0.2838940391676091
	@test scaled.workspace.lo ≈ base.workspace.lo * scale
	@test scaled.workspace.hi ≈ base.workspace.hi * scale
	@test scaled.start ≈ base.start * scale
	@test scaled.goal.region.c ≈ base.goal.region.c * scale
	@test scaled.goal.region.r ≈ base.goal.region.r * scale
	@test scaled.tracking_margin ≈ base.tracking_margin * scale

	for (base_obstacle, scaled_obstacle) in zip(base.deterministic_obstacles, scaled.deterministic_obstacles)
		@test scaled_obstacle.lo ≈ base_obstacle.lo * scale
		@test scaled_obstacle.hi ≈ base_obstacle.hi * scale
	end
	for (base_obstacle, scaled_obstacle) in zip(base.uncertain_obstacles, scaled.uncertain_obstacles)
		@test scaled_obstacle.mean ≈ base_obstacle.mean * scale
		@test scaled_obstacle.radius ≈ base_obstacle.radius * scale
		@test scaled_obstacle.covariance ≈ base_obstacle.covariance * scale^2
		@test scaled_obstacle.severity == base_obstacle.severity
	end

	problem = build_planning_problem(scaled, RDMode(0.3 * scale))
	@test problem.checker.balls[1].r ≈ scaled.robot_radius + scaled.tracking_margin
	Random.seed!(20_260_728)
	solution = plan!(
		RRTStar(
			n_samples = 5_000,
			sampler = FrontierSampler(goal_bias = 0.05),
			search_radius_factor = 1.5 * scale,
			max_time = 30.0,
		),
		problem,
		make_ntree_finder,
	)
	@test is_successful(solution)
	@test !isempty(solution.path)
	@test norm(solution.path[end] - scaled.goal.region.c) <= scaled.goal.region.r
end
