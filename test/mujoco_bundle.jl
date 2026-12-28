using LinearAlgebra
using Random
using RiskPlanning
using StaticArrays

@testset "MuJoCo experiment bundles" begin
	spec_path = joinpath(@__DIR__, "..", "data", "mujoco", "scenarios", "paper_default.toml")
	spec = load_scenario_spec(spec_path)

	path = [SVector(1.0, 4.0), SVector(2.0, 4.0), SVector(8.0, 2.0)]
	tree = PlanningTree(length(path))
	tree_add_node!(tree, 1)
	tree_add_node!(tree, 2)
	solution = PlannerSolution(
		:success,
		path,
		0.0,
		7.324555320336759,
		tree,
		path,
		[1, 2, 3],
		[0.0, 1.0, 2.0],
		0.0,
		nothing,
		"test",
		nothing,
		Tuple{Int,Float64,Float64}[],
	)

	bundle = build_mujoco_experiment_bundle(spec, solution; rollout_count = 3, seed = 11)
	@test bundle.schema_version == 3
	@test !bundle.physical_walls
	@test bundle.robot_radius == spec.robot_radius
	@test bundle.robot_centerline == path
	@test bundle.physics_timestep == 0.002
	@test bundle.control_timestep == 0.008
	@test bundle.max_speed == 0.35
	@test bundle.robot_model == "stanford_tidybot_base"
	@test bundle.heading_mode == "fixed"
	@test bundle.heading_lookahead == 0.2
	@test bundle.obstacle_asset_mode == "primitive"
	@test length(bundle.h3_realizations) == 3
	@test all(length(realization.uncertain_centers) == length(spec.uncertain_obstacles) for realization in bundle.h3_realizations)

	bundle_dict = mujoco_experiment_bundle_dict(bundle)
	@test bundle_dict["schema_version"] == 3
	@test bundle_dict["dimension"] == 2
	@test !bundle_dict["workspace"]["physical_walls"]
	@test bundle_dict["robot_centerline_frame"] == "physical_robot_center"
	@test bundle_dict["rollout"]["count"] == 3
	@test bundle_dict["rollout"]["physics_timestep"] == 0.002
	@test bundle_dict["rollout"]["robot_model"] == "stanford_tidybot_base"
	@test bundle_dict["rollout"]["heading_mode"] == "fixed"
	@test bundle_dict["rollout"]["heading_lookahead"] == 0.2
	@test bundle_dict["rollout"]["obstacle_asset_mode"] == "primitive"
	@test length(bundle_dict["h3"]["realizations"]) == 3
	tangent_heading_bundle = build_mujoco_experiment_bundle(
		spec,
		solution;
		heading_mode = "path_tangent",
		heading_lookahead = 0.3,
	)
	@test tangent_heading_bundle.heading_mode == "path_tangent"
	@test mujoco_experiment_bundle_dict(tangent_heading_bundle)["rollout"]["heading_mode"] == "path_tangent"
	@test mujoco_experiment_bundle_dict(tangent_heading_bundle)["rollout"]["heading_lookahead"] == 0.3
	@test_throws ErrorException build_mujoco_experiment_bundle(
		spec,
		solution;
		heading_mode = "face_goal",
	)
	@test_throws ErrorException build_mujoco_experiment_bundle(
		spec,
		solution;
		heading_lookahead = 0.0,
	)
	realistic_bundle = build_mujoco_experiment_bundle(
		spec,
		solution;
		obstacle_asset_mode = "realistic",
	)
	@test realistic_bundle.obstacle_asset_mode == "realistic"
	@test mujoco_experiment_bundle_dict(realistic_bundle)["rollout"]["obstacle_asset_mode"] == "realistic"
	@test_throws ErrorException build_mujoco_experiment_bundle(
		spec,
		solution;
		obstacle_asset_mode = "fuel",
	)
	overridden_centerline = [SVector(1.0, 4.0), SVector(4.0, 3.0), SVector(8.0, 2.0)]
	overridden_bundle = build_mujoco_experiment_bundle(
		spec,
		solution;
		robot_centerline = overridden_centerline,
	)
	@test overridden_bundle.robot_centerline == overridden_centerline
	@test mujoco_experiment_bundle_dict(overridden_bundle)["robot_centerline"] == [collect(point) for point in overridden_centerline]

	path_json = tempname() * ".json"
	try
		@test write_mujoco_experiment_bundle(path_json, bundle) == path_json
		@test isfile(path_json)
	finally
		rm(path_json; force = true)
	end

	tidybot_path = joinpath(@__DIR__, "..", "data", "mujoco", "scenarios", "paper_default_tidybot.toml")
	tidybot_spec = load_scenario_spec(tidybot_path)
	tidybot_bundle = build_mujoco_experiment_bundle(tidybot_spec, solution)
	tidybot_dict = mujoco_experiment_bundle_dict(tidybot_bundle)
	@test tidybot_dict["robot"]["radius"] ≈ 0.2838940391676091
	@test tidybot_dict["workspace"]["hi"] ≈ collect(tidybot_spec.workspace.hi)
	@test tidybot_dict["deterministic_obstacles"][1]["lo"] ≈ collect(tidybot_spec.deterministic_obstacles[1].lo)

	generated_spec = generate_seeded_scenario_spec(42)
	generated_path = [generated_spec.start, generated_spec.goal.region.c]
	generated_solution = PlannerSolution(
		:success,
		generated_path,
		0.0,
		norm(generated_path[2] - generated_path[1]),
		tree,
		generated_path,
		[1, 2],
		[0.0, 1.0],
		0.0,
		nothing,
		"test",
		nothing,
		Tuple{Int,Float64,Float64}[],
	)
	generated_bundle = build_mujoco_experiment_bundle(generated_spec, generated_solution)
	@test generated_bundle.physical_walls
	@test mujoco_experiment_bundle_dict(generated_bundle)["workspace"]["physical_walls"]
end
