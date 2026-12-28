using RiskPlanning
using LinearAlgebra
using Random
using RiskPlanning.PathRefinement: Chain, _accumulated, _too_fast, _roughness, _edge_gradients!, _add_roughness_gradient!
using RiskPlanning.SceneProblems: travel_time, reference_region, body_fits, sliding_region
using StaticArrays

@testset "Scenes and their problems" begin
	kinds(scene) = (count(o -> o.motion.velocity != zero(o.motion.velocity), scene.obstacles), count(o -> o.error isa NoError, scene.obstacles), length(scene.obstacles))
	@test kinds(pedestrian_scene(3)) == (2, 0, 6)
	@test kinds(pedestrian_scene(3; pedestrians = 1, uncertain = 2, certain = 3, extra_boxes = [((9.0, 3.0), (0.1, 0.2))])) == (1, 4, 7)
	@test pedestrian_scene(3; certain = 2).obstacles[1:6] == pedestrian_scene(3).obstacles
	@test_throws ArgumentError pedestrian_scene(3; pedestrians = 0, uncertain = 0)
	@test length(paper_scenes()) == 100

	@testset "the body stays in the room" begin
		room = AxisAlignedBox(SVector(-1.0, -2.0), SVector(3.0, 2.0))
		body = CompoundShape((translate(box_polygon(1.2, 0.5), SVector(0.3, 0.0)), translate(disk(0.2), SVector(0.0, 0.6))))
		rng = Xoshiro(1)
		for _ in 1:300 # against the corners and the rim of the body itself
			pose = SVector(5rand(rng) - 1.5, 5rand(rng) - 2.5, 2π * rand(rng))
			R, p = rotation(pose[3]), pose[SVector(1, 2)]
			rim = [[p + R * v for v in body.parts[1].vertices]; [p + R * (SVector(0.0, 0.6) + 0.2 * SVector(cos(a), sin(a))) for a in range(0, 2π; length = 721)]]
			slack = minimum(minimum(min.(x - room.lo, room.hi - x)) for x in rim)
			region = reference_region(room, body, pose[3])
			@test abs(slack) < 1e-4 || (p in region) == (slack > 0)
		end
		problem = SceneProblem(drawn_scene())
		@test sliding_region(problem).lo ≈ SVector(-0.5, -4.5) && sliding_region(problem).hi ≈ SVector(10.5, 4.5)
		@test_throws ArgumentError SceneProblem(drawn_scene(); workspace = AxisAlignedBox(SVector(-0.5, -4.5), SVector(10.5, 4.5)))
	end

	@testset "gradient of the refinement" begin
		cost = EntryCountCost(drawn_scene(); nodes = Val(4))
		chain = Chain(cost, SVector(0.0, 0.0, 1.0), SVector(10.0, 0.0, 9.0), 1.5, 8)
		z = vcat((SVector(10k / 8, 1.5sin(k)) for k in 1:7)..., 7.0) # partly too fast
		f(z) = 0.7 * _accumulated(chain, z) + 0.01 * z[end] + _too_fast(chain, z) + _roughness(chain, z)
		G = _add_roughness_gradient!(_edge_gradients!(zeros(15), chain, z, 0.7, 0.01), chain, z)
		@test G ≈ [(f(z + 1e-6 * I[1:15, i]) - f(z - 1e-6 * I[1:15, i])) / 2e-6 for i in 1:15] rtol = 1e-6
	end

	@testset "a robot that does not turn" begin
		problem = SceneProblem(drawn_scene(); objective = SoftRiskLimit(0.02))
		planner = SpaceTimeGraph(n_samples = 3000, seed = 1, reach = 2.0, goal_fraction = 0.03)
		rough, solution = plan!(planner, problem; refine = false), plan!(planner, problem)
		@test is_successful(solution)
		@test solution.value <= rough.value
		@test solution.path.points[end] ≈ problem.goal
		@test solution.value ≈ path_value(problem.objective, solution.entries, travel_time(solution.path))
		@test solution.entries < 0.022
		for seed in 8:13 # some of these used to leave the workspace or arrive after the horizon
			hard = SceneProblem(pedestrian_scene(seed; uncertain = 3, certain = 1, extra_boxes = [((8.6, -1.9), (0.5, 0.5))]))
			plan = plan!(SpaceTimeGraph(; n_samples = 3000, seed, reach = 2.0, goal_fraction = 0.03), hard)
			is_successful(plan) || continue
			@test all(x -> body_fits(hard, SVector(x[1], x[2], 0.0)), plan.path.points)
			@test plan.path.times[end] <= hard.horizon + 1e-9
		end
		@test_logs (:warn, r"possible parents") match_mode = :any plan!(SpaceTimeGraph(n_samples = 3000, seed = 1, reach = 0.8), problem; refine = false)
		@test redirect_stdout(() -> summarize_solution(solution, problem, planner; runs = 1000), devnull) === nothing
		@test_throws ArgumentError plan!(FixedRoutes(), problem)
	end

	@testset "a bicycle" begin
		problem = SceneProblem(drawn_scene(; robot = bicycle_robot()); objective = WeightedTime(0.01))
		solution = plan!(FixedRoutes(spacing = 0.8), problem)
		@test is_successful(solution)
		@test solution.value ≈ minimum(last, solution.graph)
		@test all(((path, _),) -> body_fits(problem, path), solution.graph)
		@test end_pose(solution.path.start, solution.path.arcs)[SVector(1, 2)] ≈ problem.goal
		@test redirect_stdout(() -> summarize_solution(solution, problem, FixedRoutes(); runs = 1000), devnull) === nothing
		@test_throws ArgumentError plan!(SpaceTimeGraph(), problem)
	end
end
