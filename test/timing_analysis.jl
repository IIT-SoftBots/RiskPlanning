using RiskPlanning

@testset "Timing analysis of $(nameof(typeof(planner)))" for planner in (RRTStar(n_samples = 800), BITStar(n_samples = 800), AITStar(n_samples = 800))
	timer = plan!(planner, get_paper_scenario(); instrument = true).time_sections
	sections = flatten_timer(timer)
	@test sections["Main Loop"] > 0
	@test length(collect_nodes(timer)) == length(sections)
	@test Set(node.path for node in collect_nodes(timer)) == Set(keys(sections))
	summary = analyze_timing_data(timer)
	@test 0 < summary.total_time_sec == sections["Main Loop"]
	@test haskey(summary.low_level, "Collision Check") && haskey(summary.low_level, "Steer: Cost Eval")
	@test all(node -> node[1] <= node[3], values(exclusive_map(timer)))
end
