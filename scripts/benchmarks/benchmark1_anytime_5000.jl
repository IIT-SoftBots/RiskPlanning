using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random

const B1_ANYTIME_VARIANTS = (
	:Inflated,
	:CCRRT,
	:RDProb,
	:RDRisk,
	:Hybrid,
	:BIT_Inflated,
	:BIT_RDProb,
	:AIT_Inflated,
	:AIT_RDProb,
)

const B1_ANYTIME_CONFIGURATIONS = (
	(variant = :Inflated, goal_bias = 0.01),
	(variant = :CCRRT, goal_bias = 0.01),
	(variant = :RDProb, goal_bias = 0.01),
	(variant = :RDRisk, goal_bias = 0.01),
	(variant = :Hybrid, goal_bias = 0.01),
	(variant = :BIT_Inflated, goal_bias = 0.0),
	(variant = :BIT_RDProb, goal_bias = 0.0),
	(variant = :AIT_Inflated, goal_bias = 0.0),
	(variant = :AIT_RDProb, goal_bias = 0.0),
)

const B1_ANYTIME_SUMMARY_COLUMNS = [
	:PlannerVariant,
	:ParameterValue,
	:GoalBias,
	:RunID,
	:Status,
	:FinalCost,
	:FinalLength,
	:PlanningTime,
	:MC_Prob_H2,
	:MC_Prob_H3,
	:RD_Approx_Prob,
	:FirstSolutionTime,
	:FirstSolutionCost,
	:FirstSolutionLength,
	:FirstSolutionSamples,
	:First_RD_Approx_Prob,
]

const B1_ANYTIME_HISTORY_COLUMNS = [
	:PlannerVariant,
	:ParameterValue,
	:GoalBias,
	:RunID,
	:SampleCount,
	:ElapsedTime,
	:IncumbentCost,
]

function make_anytime_planner(
	variant::Symbol;
	n_samples::Int,
	cost_steer_threshold::Float64,
	search_radius_factor::Float64,
	bit_batch_size::Int,
	ait_batch_size::Int,
	max_time::Float64,
	reverse_search_expansions::Int,
	convergence_log_frequency::Int,
	goal_bias::Float64,
)
	if variant in (:Inflated, :CCRRT, :RDProb, :RDRisk, :Hybrid)
		kwargs = (
			n_samples = n_samples,
			sampler = UniformSampler(goal_bias = goal_bias),
			search_radius_factor,
			max_time = max_time,
			convergence_log_frequency = convergence_log_frequency,
		)
		return RRTStar(; kwargs..., cost_steer_threshold)
	elseif variant in (:BIT_Inflated, :BIT_RDProb)
		return BITStar(
			n_samples = n_samples,
			batch_size = bit_batch_size,
			search_radius_factor = search_radius_factor,
			cost_steer_threshold = cost_steer_threshold,
			sampler = UniformSampler(goal_bias = goal_bias),
			max_time = max_time,
			include_goal_sample = true,
			convergence_log_frequency = convergence_log_frequency,
		)
	elseif variant in (:AIT_Inflated, :AIT_RDProb)
		return AITStar(
			n_samples = n_samples,
			batch_size = ait_batch_size,
			search_radius_factor = search_radius_factor,
			cost_steer_threshold = cost_steer_threshold,
			sampler = UniformSampler(goal_bias = goal_bias),
			max_time = max_time,
			include_goal_sample = true,
			reverse_search_expansions = reverse_search_expansions,
			convergence_log_frequency = convergence_log_frequency,
		)
	end
	error("Unsupported benchmark variant: $variant")
end

# If this benchmark is rerun: use make_growing_kdtree_finder, now the default of the planners, for all of them.
function benchmark1_finder_factory(variant::Symbol)
	if variant in (:BIT_Inflated, :BIT_RDProb, :AIT_Inflated, :AIT_RDProb)
		return make_bucket_ntree_finder
	end
	return make_ntree_finder
end

function empty_anytime_summary()
	return DataFrame(
		PlannerVariant = Symbol[],
		ParameterValue = Float64[],
		GoalBias = Float64[],
		RunID = Int[],
		Status = Symbol[],
		FinalCost = Float64[],
		FinalLength = Float64[],
		PlanningTime = Float64[],
		MC_Prob_H2 = Float64[],
		MC_Prob_H3 = Float64[],
		RD_Approx_Prob = Float64[],
		FirstSolutionTime = Float64[],
		FirstSolutionCost = Float64[],
		FirstSolutionLength = Float64[],
		FirstSolutionSamples = Int[],
		First_RD_Approx_Prob = Float64[],
	)
end

function empty_anytime_history()
	return DataFrame(
		PlannerVariant = Symbol[],
		ParameterValue = Float64[],
		GoalBias = Float64[],
		RunID = Int[],
		SampleCount = Int[],
		ElapsedTime = Float64[],
		IncumbentCost = Float64[],
	)
end

function save_anytime_checkpoint(
	path::AbstractString,
	summary::DataFrame,
	history::DataFrame,
	config::Dict,
)
	tmp_path = replace(path, r"\.jld2$" => ".tmp.jld2")
	wsave(tmp_path, Dict(
		"results" => summary,
		"history" => history,
		"anytime_config" => config,
	))
	mv(tmp_path, path; force = true)
	return nothing
end

function validate_anytime_run(sol)
	history = sol.convergence_history
	is_successful(sol) || return isempty(history)
	isempty(history) && error("Successful solution has no convergence history")

	samples = first.(history)
	times = getindex.(history, 2)
	costs = getindex.(history, 3)
	issorted(samples) || error("Convergence sample coordinates are not nondecreasing")
	issorted(times) || error("Convergence time coordinates are not nondecreasing")
	(length(costs) <= 1 ||
		all(diff(costs) .<= 1.0e-10 .* max.(1.0, abs.(costs[1:(end - 1)])))) ||
		error("Convergence incumbent costs are not nonincreasing")
	isapprox(costs[end], sol.cost; rtol = 1.0e-9, atol = 1.0e-12) ||
		error("Final convergence cost does not match final solution cost")

	fsi = sol.first_solution_info
	fsi === nothing && error("Successful solution has no first-solution metadata")
	isapprox(costs[1], fsi.cost; rtol = 1.0e-9, atol = 1.0e-12) ||
		error("First convergence cost does not match first solution cost")
	isapprox(times[1], fsi.time_found; rtol = 1.0e-9, atol = 1.0e-12) ||
		error("First convergence time does not match first solution time")
	return true
end

function anytime_result(
	variant::Symbol,
	parameter_value::Float64,
	goal_bias::Float64,
	run_id::Int,
	problem,
	validation_cost_func;
	n_mc_samples::Int,
	planner_kwargs...,
)
	configuration_index = findfirst(
		config -> config.variant == variant && config.goal_bias == goal_bias,
		B1_ANYTIME_CONFIGURATIONS,
	)
	Random.seed!(10_000_000 * configuration_index + run_id)
	planner = make_anytime_planner(
		variant;
		planner_kwargs...,
		convergence_log_frequency = 1,
		goal_bias,
	)
	GC.gc()
	started_at = time()

	try
		sol = plan!(planner, problem, benchmark1_finder_factory(variant))
		validate_anytime_run(sol)
		Random.seed!(20_000_000 * configuration_index + run_id)
		mc_probs = run_monte_carlo_validation(
			sol,
			validation_cost_func;
			n_samples = n_mc_samples,
		)
		rd_approx = is_successful(sol) ?
			evaluate_path_cost(sol.path, validation_cost_func) : Inf
		fsi = sol.first_solution_info
		first_samples = fsi === nothing ? 0 : sol.convergence_history[1][1]
		first_rd_approx = fsi === nothing ? Inf :
			evaluate_path_cost(fsi.path, validation_cost_func)

		summary_row = (
			PlannerVariant = variant,
			ParameterValue = parameter_value,
			GoalBias = goal_bias,
			RunID = run_id,
			Status = sol.status,
			FinalCost = Float64(sol.cost),
			FinalLength = Float64(sol.euclidean_length),
			PlanningTime = Float64(sol.planning_time),
			MC_Prob_H2 = Float64(mc_probs.h2),
			MC_Prob_H3 = Float64(mc_probs.h3),
			RD_Approx_Prob = Float64(rd_approx),
			FirstSolutionTime = fsi === nothing ? Inf : Float64(fsi.time_found),
			FirstSolutionCost = fsi === nothing ? Inf : Float64(fsi.cost),
			FirstSolutionLength = fsi === nothing ? Inf : Float64(fsi.euclidean_length),
			FirstSolutionSamples = first_samples,
			First_RD_Approx_Prob = Float64(first_rd_approx),
		)
		history_rows = [(
			PlannerVariant = variant,
			ParameterValue = parameter_value,
			GoalBias = goal_bias,
			RunID = run_id,
			SampleCount = point[1],
			ElapsedTime = Float64(point[2]),
			IncumbentCost = Float64(point[3]),
		) for point in sol.convergence_history]
		return summary_row, history_rows
	catch err
		elapsed = time() - started_at
		@error "Anytime benchmark run failed" variant goal_bias run_id exception = (err, catch_backtrace())
		return (
			PlannerVariant = variant,
			ParameterValue = parameter_value,
			GoalBias = goal_bias,
			RunID = run_id,
			Status = :error,
			FinalCost = Inf,
			FinalLength = Inf,
			PlanningTime = elapsed,
			MC_Prob_H2 = 1.0,
			MC_Prob_H3 = 1.0,
			RD_Approx_Prob = Inf,
			FirstSolutionTime = Inf,
			FirstSolutionCost = Inf,
			FirstSolutionLength = Inf,
			FirstSolutionSamples = 0,
			First_RD_Approx_Prob = Inf,
		), NamedTuple[]
	end
end

function benchmark1_anytime_problems(; max_step, chi, delta, risk_case, lambda, rd_hybrid_lambda)
	base_rd_problem = get_paper_scenario(mode = RDMode(max_step))
	return base_rd_problem, Dict(
		:Inflated => get_paper_scenario(mode = EuclideanMode(max_step, chi)),
		:BIT_Inflated => get_paper_scenario(mode = EuclideanMode(max_step, chi)),
		:AIT_Inflated => get_paper_scenario(mode = EuclideanMode(max_step, chi)),
		:CCRRT => make_cc_problem(base_rd_problem, delta),
		:RDProb => base_rd_problem,
		:BIT_RDProb => get_paper_scenario(mode = HybridMode(max_step, rd_hybrid_lambda)),
		:AIT_RDProb => get_paper_scenario(mode = HybridMode(max_step, rd_hybrid_lambda)),
		:RDRisk => get_paper_scenario(mode = RiskMode(max_step), sev_case = risk_case),
		:Hybrid => get_paper_scenario(mode = HybridMode(max_step, lambda)),
	)
end

"""
	run_benchmark1_anytime_5000(; ...)

Run the selected benchmark-1 planner and goal-bias configurations sequentially
with convergence logging, final-path Monte Carlo validation, and atomic per-run
checkpoints.
Run this script with `julia --threads=1` so all planner timings are comparable.
"""
function run_benchmark1_anytime_5000(;
	n_runs::Int = 100,
	n_samples::Int = 5000,
	n_mc_samples::Int = 10000,
	max_step::Float64 = 0.3,
	cost_steer_threshold::Float64 = 0.2,
	chi::Float64 = 1.05,
	delta::Float64 = 0.2,
	risk_case::Int = 1,
	lambda::Float64 = 1.0e-4,
	rd_hybrid_lambda::Float64 = 1.0e-8,
	search_radius_factor::Float64 = 0.5,
	bit_batch_size::Int = 1000,
	ait_batch_size::Int = 500,
	max_time::Float64 = 300.0,
	reverse_search_expansions::Int = 32,
	configurations = collect(B1_ANYTIME_CONFIGURATIONS),
	output_filename::String = "benchmark1_anytime_5000_bucket_v3.jld2",
)
	Threads.nthreads() == 1 || error(
		"Anytime benchmark requires one Julia thread; run with `julia --threads=1`",
	)
	all(config -> config in B1_ANYTIME_CONFIGURATIONS, configurations) ||
		error("configurations must be selected from B1_ANYTIME_CONFIGURATIONS")

	parameters = Dict(
		:Inflated => chi,
		:BIT_Inflated => chi,
		:AIT_Inflated => chi,
		:AIT_RDProb => rd_hybrid_lambda,
		:CCRRT => delta,
		:RDProb => 0.0,
		:BIT_RDProb => rd_hybrid_lambda,
		:RDRisk => Float64(risk_case),
		:Hybrid => lambda,
	)
	base_rd_problem, problems = benchmark1_anytime_problems(;
		max_step,
		chi,
		delta,
		risk_case,
		lambda,
		rd_hybrid_lambda,
	)
	validation_cost_func = base_rd_problem.bvp.cost
	planner_kwargs = (
		n_samples = n_samples,
		cost_steer_threshold,
		search_radius_factor = search_radius_factor,
		bit_batch_size = bit_batch_size,
		ait_batch_size = ait_batch_size,
		max_time = max_time,
		reverse_search_expansions = reverse_search_expansions,
	)
	config = Dict(
		"n_runs" => n_runs,
		"n_samples" => n_samples,
		"n_mc_samples" => n_mc_samples,
		"max_step" => max_step,
		"cost_steer_threshold" => cost_steer_threshold,
		"chi" => chi,
		"delta" => delta,
		"risk_case" => risk_case,
		"lambda" => lambda,
		"rd_hybrid_lambda" => rd_hybrid_lambda,
		"rd_rrt_planning_objective" => "RDProb",
		"bit_rd_planning_objective" => "RDProbHybrid",
		"ait_rd_planning_objective" => "RDProbHybrid",
		"validation_objective" => "RDProb",
		"search_radius_factor" => search_radius_factor,
		"bit_batch_size" => bit_batch_size,
		"ait_batch_size" => ait_batch_size,
		"rrt_goal_bias" => 0.01,
		"informed_goal_bias" => 0.0,
		"informed_include_goal_sample" => true,
		"informed_goal_samples_per_batch" => 1,
		"max_time" => max_time,
		"ait_reverse_search_expansions" => reverse_search_expansions,
		"convergence_log_frequency" => 1,
		"finder" => "BIT/AIT: make_bucket_ntree_finder; RRT: make_ntree_finder",
		"julia_threads" => Threads.nthreads(),
		"warmup_runs_per_variant" => 1,
		"gc_before_each_recorded_run" => true,
		"planning_seed" => "10_000_000 * configuration_index + run_id",
		"monte_carlo_seed" => "20_000_000 * configuration_index + run_id",
		"configurations" => collect(B1_ANYTIME_CONFIGURATIONS),
	)

	output_path = datadir("benchmarks", output_filename)
	if isfile(output_path)
		data = wload(output_path)
		summary = data["results"]
		history = data["history"]
		Symbol.(names(summary)) == B1_ANYTIME_SUMMARY_COLUMNS ||
			error("Unexpected summary schema in $output_path")
		Symbol.(names(history)) == B1_ANYTIME_HISTORY_COLUMNS ||
			error("Unexpected history schema in $output_path")
		get(data, "anytime_config", nothing) == config ||
			error("Existing artifact was produced with a different configuration")
	else
		summary = empty_anytime_summary()
		history = empty_anytime_history()
	end

	@info "Starting unified sequential benchmark" output_path n_runs n_samples n_mc_samples configurations
	for planner_configuration in configurations
		variant = planner_configuration.variant
		goal_bias = planner_configuration.goal_bias
		parameter_value = parameters[variant]
		completed = Set(summary.RunID[
			(summary.PlannerVariant .== variant) .&
			(summary.ParameterValue .== parameter_value) .&
			(summary.GoalBias .== goal_bias)
		])
		missing_ids = [run_id for run_id in 1:n_runs if run_id ∉ completed]
		isempty(missing_ids) && (@info "Configuration already complete" variant goal_bias; continue)

		problem = problems[variant]
		configuration_index = findfirst(==(planner_configuration), B1_ANYTIME_CONFIGURATIONS)
		@info "Warming planner before recorded runs" variant goal_bias remaining = length(missing_ids)
		Random.seed!(30_000_000 + configuration_index)
		warmup = make_anytime_planner(
			variant;
			planner_kwargs...,
			convergence_log_frequency = 1,
			goal_bias,
		)
		plan!(warmup, problem, benchmark1_finder_factory(variant))

		for (missing_index, run_id) in enumerate(missing_ids)
			summary_row, history_rows = anytime_result(
				variant,
				parameter_value,
				goal_bias,
				run_id,
				problem,
				validation_cost_func;
				n_mc_samples,
				planner_kwargs...,
			)
			push!(summary, summary_row; cols = :setequal)
			isempty(history_rows) || append!(history, DataFrame(history_rows); cols = :setequal)
			sort!(summary, [:PlannerVariant, :ParameterValue, :GoalBias, :RunID])
			sort!(history, [:PlannerVariant, :ParameterValue, :GoalBias, :RunID, :SampleCount, :ElapsedTime])
			save_anytime_checkpoint(output_path, summary, history, config)
			@info "Anytime checkpoint saved" variant goal_bias run_id completed = missing_index total = length(missing_ids)
		end
	end

	return summary, history
end

function measure_logging_overhead(;
	n_samples::Int = 5000,
	variants = [:Inflated, :BIT_Inflated, :AIT_Inflated, :AIT_RDProb],
)
	Threads.nthreads() == 1 || error("Logging overhead check requires one Julia thread")
	_, problems = benchmark1_anytime_problems(
		max_step = 0.3,
		chi = 1.05,
		delta = 0.2,
		risk_case = 1,
		lambda = 1.0e-4,
		rd_hybrid_lambda = 1.0e-8,
	)
	planner_kwargs = (
		n_samples = n_samples,
		cost_steer_threshold = 0.2,
		search_radius_factor = 0.5,
		bit_batch_size = 1000,
		ait_batch_size = 500,
		max_time = 300.0,
		reverse_search_expansions = 32,
	)
	rows = NamedTuple[]
	for variant in variants
		for logging in (false, true)
			Random.seed!(40_000_000 + findfirst(==(variant), B1_ANYTIME_VARIANTS))
			planner = make_anytime_planner(
				variant;
				planner_kwargs...,
				convergence_log_frequency = logging ? 1 : -1,
				goal_bias = variant in (:BIT_Inflated, :BIT_RDProb, :AIT_Inflated, :AIT_RDProb) ? 0.0 : 0.01,
			)
			GC.gc()
			sol = plan!(planner, problems[variant], benchmark1_finder_factory(variant))
			push!(rows, (
				PlannerVariant = variant,
				Logging = logging,
				PlanningTime = sol.planning_time,
				HistoryPoints = length(sol.convergence_history),
				FinalCost = sol.cost,
			))
		end
	end
	result = DataFrame(rows)
	@info "Convergence logging overhead check" result
	return result
end

function parse_anytime_variants(value::AbstractString)
	return Symbol.(filter(!isempty, strip.(split(value, ','))))
end

function parse_anytime_configurations(value::AbstractString)
	return map(filter(!isempty, strip.(split(value, ',')))) do entry
		parts = split(entry, ':')
		length(parts) == 2 || error("Configuration must use Variant:GoalBias syntax: $entry")
		return (variant = Symbol(parts[1]), goal_bias = parse(Float64, parts[2]))
	end
end

function format_anytime_configurations(configurations)
	return join(("$(config.variant):$(config.goal_bias)" for config in configurations), ',')
end

if abspath(PROGRAM_FILE) == @__FILE__
	if get(ENV, "B1_ANYTIME_CHECK_LOGGING", "false") == "true"
		variants = parse_anytime_variants(get(
			ENV,
			"B1_ANYTIME_VARIANTS",
			join(B1_ANYTIME_VARIANTS, ','),
		))
		measure_logging_overhead(
			n_samples = parse(Int, get(ENV, "B1_ANYTIME_N_SAMPLES", "5000")),
			variants = variants,
		)
	else
		configurations = parse_anytime_configurations(get(
			ENV,
			"B1_ANYTIME_CONFIGURATIONS",
			format_anytime_configurations(B1_ANYTIME_CONFIGURATIONS),
		))
		run_benchmark1_anytime_5000(
			n_runs = parse(Int, get(ENV, "B1_ANYTIME_N_RUNS", "100")),
			n_samples = parse(Int, get(ENV, "B1_ANYTIME_N_SAMPLES", "5000")),
			n_mc_samples = parse(Int, get(ENV, "B1_ANYTIME_N_MC_SAMPLES", "10000")),
			configurations = configurations,
			output_filename = get(
				ENV,
				"B1_ANYTIME_OUTPUT_FILENAME",
				"benchmark1_anytime_5000_bucket_v3.jld2",
			),
		)
	end
end
