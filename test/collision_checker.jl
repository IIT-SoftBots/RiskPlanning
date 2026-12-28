using RiskPlanning
using StaticArrays

@testset "Collision checker" begin
	origin = SVector(0.0, 0.0)
	mixed = CollisionChecker([AxisAlignedBox(SVector(1.0, 1.0), SVector(2.0, 2.0)), Ball(SVector(-1.0, 0.0), 0.5)])
	@test is_free_state(mixed, origin) && !is_free_state(mixed, SVector(1.5, 1.5)) && !is_free_motion(mixed, origin, SVector(-2.0, 0.0))

	# shapes it does not know must not disappear silently
	@test_throws ArgumentError CollisionChecker([Ball(SVector(9.0, 9.0), 0.1), box_polygon(2.0, 2.0)])
	@test_throws ArgumentError CollisionChecker([box_polygon(2.0, 2.0), Ball(SVector(9.0, 9.0), 0.1)])

	# a scene without certain obstacles can be planned in
	obstacle = [UncertainObstacle(SVector(1.0, 0.0), SMatrix{2, 2}(0.05, 0.0, 0.0, 0.05), 0.2, 1.0)]
	workspace = AxisAlignedBox(SVector(-1.0, -1.0), SVector(3.0, 1.0))
	problem = RiskPlanning.Scenarios._build_problem(origin, GoalState(SVector(2.0, 0.0), 0.2), workspace, [], obstacle, RDMode(0.3))
	@test is_successful(plan!(RRTStar(n_samples = 800), problem))
end
