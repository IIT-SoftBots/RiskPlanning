using DrWatson, Test
@quickactivate "RiskPlanning"


# Run test suite
println("Starting tests")
ti = time()

@testset "RiskPlanning tests" begin
	@test 1 == 1
	include("bucket_ntree_finder.jl")
	include("buffered_kdtree_finder.jl")
	include("growing_kdtree_finder.jl")
	include("informed_search_regressions.jl")
	include("benchmark1_anytime_configuration.jl")
	include("convergence_history.jl")
	include("regularized_rd.jl")
	include("risk_costs.jl")
	include("shapes.jl")
	include("collision_checker.jl")
	include("timing_analysis.jl")
	include("rrt_rewiring.jl")
	include("radius_schedules.jl")
	include("scenario_specs.jl")
	include("mujoco_bundle.jl")
	include("entry_count.jl")
	include("pose_entry_count.jl")
	include("scene_simulation.jl")
	include("rare_contacts.jl")
end

ti = time() - ti
println("\nTest took total time of:")
println(round(ti/60, digits = 3), " minutes")
