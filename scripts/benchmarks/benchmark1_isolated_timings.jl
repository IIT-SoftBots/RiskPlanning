using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Statistics

const B1_TIMING_COLUMNS = [
	:PlannerVariant,
	:ParameterValue,
	:RunID,
	:Status,
	:FinalCost,
	:FinalLength,
	:PlanningTime,
]

const B1_TIMING_VARIANTS = (
	:Inflated,
	:BIT_Inflated,
	:AIT_Inflated,
	:CCRRT,
	:RDProb,
	:BIT_RDProb,
	:RDRisk,
	:Hybrid,
)

function best_parameter(df::DataFrame, variant::Symbol)
	successful = filter(row ->
		row.PlannerVariant == variant &&
		row.Status in (:success, :success_recovered) &&
		isfinite(row.MC_Prob_H3),
		df,
	)
	nrow(successful) > 0 || error("No successful $variant rows are available")

	means = combine(groupby(successful, :ParameterValue), :MC_Prob_H3 => mean => :mean_prob)
	return Float64(means[argmin(means.mean_prob), :ParameterValue])
end

function save_timing_checkpoint(
	path::AbstractString,
	df::DataFrame,
	config::Dict,
	n_runs::Int,
)
	tmp_path = replace(path, r"\.jld2$" => ".tmp.jld2")
	wsave(tmp_path, Dict(
		"results" => df,
		"isolated_timing_config" => config,
		"requested_n_runs" => n_runs,
	))
	mv(tmp_path, path; force = true)
	return nothing
end

function make_timing_planner(
	variant::Symbol;
	n_samples::Int,
	max_step::Float64,
	rrt_radius_factor::Float64,
	informed_radius_factor::Float64,
	informed_batch_size::Int,
	informed_max_time::Float64,
	reverse_search_expansions::Int,
)
	if variant in (:Inflated, :CCRRT, :RDProb, :RDRisk, :Hybrid)
		kwargs = (
			n_samples = n_samples,
			sampler = UniformSampler(goal_bias = 0.05),
			search_radius_factor = rrt_radius_factor,
		)
		return variant == :CCRRT ?
			RRTStar(; kwargs...) :
			RRTStar(; kwargs..., cost_steer_threshold = max_step)
	elseif variant in (:BIT_Inflated, :BIT_RDProb)
		return BITStar(
			n_samples = n_samples,
			batch_size = informed_batch_size,
			search_radius_factor = informed_radius_factor,
			cost_steer_threshold = max_step,
			sampler = UniformSampler(goal_bias = 0.0),
			max_time = informed_max_time,
			include_goal_sample = true,
		)
	elseif variant == :AIT_Inflated
		return AITStar(
			n_samples = n_samples,
			batch_size = informed_batch_size,
			search_radius_factor = informed_radius_factor,
			cost_steer_threshold = max_step,
			sampler = UniformSampler(goal_bias = 0.0),
			max_time = informed_max_time,
			include_goal_sample = true,
			reverse_search_expansions = reverse_search_expansions,
		)
	end
	error("Unsupported timing variant: $variant")
end

function timing_result_row(
	variant::Symbol,
	parameter_value::Float64,
	run_id::Int,
	problem;
	planner_kwargs...,
)
	variant_index = findfirst(==(variant), B1_TIMING_VARIANTS)
	Random.seed!(2_000_000 * variant_index + run_id)
	planner = make_timing_planner(variant; planner_kwargs...)
	GC.gc()
	started_at = time()

	try
		# If this benchmark is rerun: use make_growing_kdtree_finder, now the default of the planners, for all of them.
		sol = plan!(planner, problem, make_ntree_finder)
		return (
			PlannerVariant = variant,
			ParameterValue = parameter_value,
			RunID = run_id,
			Status = sol.status,
			FinalCost = sol.cost,
			FinalLength = sol.euclidean_length,
			PlanningTime = sol.planning_time,
		)
	catch err
		elapsed = time() - started_at
		@error "Isolated timing run failed" variant run_id exception = (err, catch_backtrace())
		return (
			PlannerVariant = variant,
			ParameterValue = parameter_value,
			RunID = run_id,
			Status = :error,
			FinalCost = Inf,
			FinalLength = Inf,
			PlanningTime = elapsed,
		)
	end
end

"""
	run_benchmark1_isolated_timings(; ...)

Measure every benchmark-1 planner shown in the runtime plot under identical,
warmed, sequential conditions. Run this script with `julia --threads=1`.
The planning-only artifact is resumable and does not modify collision results.
"""
function run_benchmark1_isolated_timings(;
	n_runs::Int = 100,
	n_samples::Int = 5000,
	max_step::Float64 = 0.3,
	rrt_radius_factor::Float64 = 0.4,
	informed_radius_factor::Float64 = 1.1,
	informed_batch_size::Int = 100,
	informed_max_time::Float64 = 30.0,
	reverse_search_expansions::Int = 32,
	checkpoint_interval::Int = 1,
	variants = collect(B1_TIMING_VARIANTS),
	collision_filename::String = "benchmark1_baseline_redoCCRRT_informed.jld2",
	output_filename::String = "benchmark1_isolated_timings.jld2",
)
	Threads.nthreads() == 1 || error(
		"Isolated timings require one Julia thread; run with `julia --threads=1`",
	)
	checkpoint_interval > 0 || error("checkpoint_interval must be positive")
	all(variant -> variant in B1_TIMING_VARIANTS, variants) ||
		error("variants must be selected from $(collect(B1_TIMING_VARIANTS))")

	collision_path = datadir("benchmarks", collision_filename)
	output_path = datadir("benchmarks", output_filename)
	isfile(collision_path) || error("Collision benchmark artifact not found: $collision_path")
	collision_df = wload(collision_path)["results"]

	best_chi = best_parameter(collision_df, :Inflated)
	best_delta = best_parameter(collision_df, :CCRRT)
	hybrid_params = sort(unique(collision_df.ParameterValue[collision_df.PlannerVariant .== :Hybrid]))
	isempty(hybrid_params) && error("No :Hybrid settings are available")
	rep_lambda = Float64(hybrid_params[cld(length(hybrid_params), 2)])

	base_rd_problem = get_paper_scenario(mode = RDMode(max_step))
	problems = Dict(
		:Inflated => get_paper_scenario(mode = EuclideanMode(max_step, best_chi)),
		:BIT_Inflated => get_paper_scenario(mode = EuclideanMode(max_step, best_chi)),
		:AIT_Inflated => get_paper_scenario(mode = EuclideanMode(max_step, best_chi)),
		:CCRRT => make_cc_problem(base_rd_problem, best_delta),
		:RDProb => base_rd_problem,
		:BIT_RDProb => base_rd_problem,
		:RDRisk => get_paper_scenario(mode = RiskMode(max_step), sev_case = 1),
		:Hybrid => get_paper_scenario(mode = HybridMode(max_step, rep_lambda)),
	)
	parameters = Dict(
		:Inflated => best_chi,
		:BIT_Inflated => best_chi,
		:AIT_Inflated => best_chi,
		:CCRRT => best_delta,
		:RDProb => 0.0,
		:BIT_RDProb => 0.0,
		:RDRisk => 1.0,
		:Hybrid => rep_lambda,
	)
	planner_kwargs = (
		n_samples = n_samples,
		max_step = max_step,
		rrt_radius_factor = rrt_radius_factor,
		informed_radius_factor = informed_radius_factor,
		informed_batch_size = informed_batch_size,
		informed_max_time = informed_max_time,
		reverse_search_expansions = reverse_search_expansions,
	)
	config = Dict(
		"collision_filename" => collision_filename,
		"n_samples" => n_samples,
		"max_step" => max_step,
		"rrt_radius_factor" => rrt_radius_factor,
		"rrt_goal_bias" => 0.05,
		"informed_radius_factor" => informed_radius_factor,
		"informed_batch_size" => informed_batch_size,
		"informed_goal_bias" => 0.0,
		"informed_include_goal_sample" => true,
		"informed_max_time" => informed_max_time,
		"ait_reverse_search_expansions" => reverse_search_expansions,
		"best_chi" => best_chi,
		"best_delta" => best_delta,
		"representative_lambda" => rep_lambda,
		"finder" => "make_ntree_finder",
		"julia_threads" => Threads.nthreads(),
		"warmup_runs_per_variant" => 1,
		"gc_before_each_recorded_run" => true,
	)

	if isfile(output_path)
		data = wload(output_path)
		timing_df = data["results"]
		Symbol.(names(timing_df)) == B1_TIMING_COLUMNS ||
			error("Unexpected timing schema in $output_path: $(names(timing_df))")
		get(data, "isolated_timing_config", nothing) == config ||
			error("Existing timing artifact was produced with a different configuration")
	else
		timing_df = DataFrame(
			PlannerVariant = Symbol[],
			ParameterValue = Float64[],
			RunID = Int[],
			Status = Symbol[],
			FinalCost = Float64[],
			FinalLength = Float64[],
			PlanningTime = Float64[],
		)
	end

	@info "Starting warmed sequential timing benchmark" output_path n_runs n_samples best_chi best_delta rep_lambda
	for variant in variants
		parameter_value = parameters[variant]
		completed = Set(timing_df.RunID[
			(timing_df.PlannerVariant .== variant) .&
			(timing_df.ParameterValue .== parameter_value)
		])
		missing_ids = [run_id for run_id in 1:n_runs if run_id ∉ completed]
		isempty(missing_ids) && (@info "Timing variant already complete" variant; continue)

		problem = problems[variant]
		@info "Warming planner before recorded runs" variant remaining = length(missing_ids)
		Random.seed!(9_000_000 + findfirst(==(variant), B1_TIMING_VARIANTS))
		warmup_planner = make_timing_planner(variant; planner_kwargs...)
		plan!(warmup_planner, problem, make_ntree_finder)

		for (missing_index, run_id) in enumerate(missing_ids)
			row = timing_result_row(
				variant,
				parameter_value,
				run_id,
				problem;
				planner_kwargs...,
			)
			push!(timing_df, row; cols = :setequal)
			if missing_index % checkpoint_interval == 0 || missing_index == length(missing_ids)
				sort!(timing_df, [:PlannerVariant, :ParameterValue, :RunID])
				save_timing_checkpoint(output_path, timing_df, config, n_runs)
				@info "Timing checkpoint saved" variant completed = missing_index total = length(missing_ids)
			end
		end
	end

	return timing_df
end

function parse_timing_variants(value::AbstractString)
	return Symbol.(filter(!isempty, strip.(split(value, ','))))
end

if abspath(PROGRAM_FILE) == @__FILE__
	run_benchmark1_isolated_timings(
		n_runs = parse(Int, get(ENV, "B1_TIMING_N_RUNS", "100")),
		checkpoint_interval = parse(Int, get(ENV, "B1_TIMING_CHECKPOINT_INTERVAL", "1")),
		variants = parse_timing_variants(get(
			ENV,
			"B1_TIMING_VARIANTS",
			join(B1_TIMING_VARIANTS, ','),
		)),
		collision_filename = get(
			ENV,
			"B1_DATA_FILENAME",
			"benchmark1_baseline_redoCCRRT_informed.jld2",
		),
		output_filename = get(
			ENV,
			"B1_TIMING_FILENAME",
			"benchmark1_isolated_timings.jld2",
		),
	)
end
