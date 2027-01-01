using DrWatson, Test
@quickactivate "RiskPlanning"


# Run test suite
println("Starting tests")
ti = time()

@testset verbose = true "RiskPlanning tests" begin
	@testset "Neighbor finders" begin
		include("bucket_ntree_finder.jl")
		include("buffered_kdtree_finder.jl")
		include("growing_kdtree_finder.jl")
	end
	@testset "Planning and costs" begin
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
	end
	@testset "Scenarios and bundles" begin
		include("scenario_specs.jl")
		include("mujoco_bundle.jl")
	end
	@testset "Entry counts and simulation" begin
		include("entry_count.jl")
		include("edge_pricing.jl")
		include("pose_entry_count.jl")
		include("scene_simulation.jl")
		include("rare_contacts.jl")
		include("scene_timeline.jl")
		include("soft_risk_limit.jl")
		include("scene_problem.jl")
		include("collision_bound.jl")
		include("bicycle_graph.jl")
		include("ways.jl")
	end
end

ti = time() - ti
println("\nTest took total time of:")
println(round(ti/60, digits = 3), " minutes")
