# Run separately in a fresh Julia process to check extension load order.
using Test, Random
using RiskPlanning
@testset "Planner startup and optional analysis" begin
	@test !any(id -> id.name in ("Makie", "CairoMakie", "DataFrames", "DataFramesMeta"), keys(Base.loaded_modules))
	@test calculate_figure_size(get_paper_scenario(mode = HybridMode(0.3, 1e-8))) == (1150, 721)
end
using DataFrames
@test Base.get_extension(RiskPlanning, :RiskPlanningDataFramesExt) !== nothing
@test Base.get_extension(RiskPlanning, :RiskPlanningMakieExt) === nothing
using CairoMakie
@testset "Headless plots and sampler reporting" begin
	@test Base.get_extension(RiskPlanning, :RiskPlanningMakieExt) !== nothing
	@test Base.get_extension(RiskPlanning, :RiskPlanningMakieDataFramesExt) !== nothing
	Random.seed!(42)
	problem = get_paper_scenario(mode = HybridMode(0.3, 1e-8))
	planner = RRTStar(
		n_samples = 5000,
		search_radius_factor = 0.3,
		cost_steer_threshold = 0.1,
		sampler = UniformSampler(goal_bias = 0.05),
	)
	solution = plan!(planner, problem)
	@test is_successful(solution)
	mktempdir() do directory
		file = joinpath(directory, "solution.png")
		save(file, plot_solution(problem, solution))
		@test filesize(file) > 0
		fig = Figure()
		plot_scenario!(Axis3(fig[1, 1]), get_simple_3d_scenario(mode = HybridMode(1.0, 1e-8)))
		file = joinpath(directory, "scenario.png")
		save(file, fig)
		@test filesize(file) > 0
	end
	benchmark = DataFrame(
		Status = fill(:success, 4),
		PlannerVariant = fill(:Hybrid, 4),
		ParameterValue = [1e-8, 1e-8, 1e-4, 1e-4],
		MC_Prob_H2 = [0.1, 0.2, 0.3, 0.4],
		FinalLength = [4.0, 5.0, 3.0, 4.0],
	)
	@test plot_benchmark_hybrid(benchmark) isa Figure
	data = DataFrame(
		Scenario = fill("Default", 2),
		Sampler = fill("Uniform", 2),
		Success = [true, false],
		FinalCost = [0.4, NaN],
		FinalLength = [4.0, NaN],
		PlanningTime = [0.1, 0.2],
		TimeToFirst = [0.08, NaN],
		CostToFirst = [0.5, NaN],
	)
	report = RiskPlanning.ReportingUtils.process_sampler_results_to_summary(data)
	@test only(report.SuccessRate) == 0.5
	@test occursin("Default", RiskPlanning.ReportingUtils.sampler_summary_to_latex(report, "Default"))
end
