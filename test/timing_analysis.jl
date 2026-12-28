using RiskPlanning
using Random

@testset "Timing analysis of $(nameof(typeof(planner)))" for planner in (RRTStar(n_samples = 800), BITStar(n_samples = 800), AITStar(n_samples = 800))
	timer = plan!(planner, get_paper_scenario(); instrument = :kernels).time_sections
	sections = flatten_timer(timer)
	@test sections["Main Loop"] > 0
	@test length(collect_nodes(timer)) == length(sections)
	@test Set(node.path for node in collect_nodes(timer)) == Set(keys(sections))
	summary = analyze_timing_data(timer)
	@test 0 < summary.total_time_sec == sections["Main Loop"]
	@test haskey(summary.low_level, "Collision Check") && haskey(summary.low_level, "Steer: Cost Eval")
	@test all(node -> node[1] <= node[3], values(exclusive_map(timer)))
end

@testset "Timing levels of $(nameof(typeof(planner)))" for planner in (RRTStar(n_samples = 800), BITStar(n_samples = 800), AITStar(n_samples = 800))
	problem = get_paper_scenario()
	timed(instrument) = (Random.seed!(3); plan!(planner, problem; instrument))
	off, phases, kernels = timed(false), timed(true), timed(:kernels)
	@test off.time_sections === nothing
	@test off.states == phases.states == kernels.states
	names(solution) = Set(node.name for node in collect_nodes(solution.time_sections))
	@test !("Steer: Cost Eval" in names(phases)) && "Steer: Cost Eval" in names(kernels)
	@test names(phases) ⊆ names(kernels)
	for solution in (phases, kernels)
		rows = timing_breakdown(solution.time_sections, solution.planning_time)
		@test sum(row -> row.time_ns, rows) ≈ 1e9 * solution.planning_time
		@test all(row -> row.time_ns >= 0, rows)
		@test sum(row -> row.bytes, rows) == only(node.alloc for node in collect_nodes(solution.time_sections) if node.path == "Main Loop")
	end
	@test_throws ArgumentError plan!(planner, problem; instrument = :everything)
	@test_throws ArgumentError print_breakdown(off)
end

@testset "Timing rollups keep the time of the main loop" begin
	timer = plan!(RRTStar(n_samples = 800), get_paper_scenario(); instrument = :kernels).time_sections
	rollup = rollup_level(exclusive_map(timer), 2)
	@test sum(first, values(rollup)) == round(Int, 1e9 * flatten_timer(timer)["Main Loop"])
	cost = section_cost()
	@test cost.inside > 0 && cost.outside > 0
	@test all(first(kernel_rollup(timer; cost)[1][name]) <= first(t) for (name, t) in kernel_rollup(timer)[1])
end
