using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using Random
using Statistics
using OhMyThreads: tmap

const B1_RESULT_COLUMNS = [
	:PlannerVariant,
	:ParameterValue,
	:RunID,
	:Status,
	:FinalCost,
	:FinalLength,
	:PlanningTime,
	:MC_Prob_H2,
	:MC_Prob_H3,
	:RD_Approx_Prob,
]

const B1_INFORMED_VARIANTS = (:BIT_RDProb, :BIT_Inflated, :AIT_Inflated)

function best_inflation_factor(df::DataFrame)
	successful = filter(row ->
		row.PlannerVariant == :Inflated &&
		row.Status in (:success, :success_recovered) &&
		isfinite(row.MC_Prob_H3),
		df,
	)
	nrow(successful) > 0 || error("No successful :Inflated rows are available to select χ")

	means = combine(groupby(successful, :ParameterValue), :MC_Prob_H3 => mean => :mean_prob)
	return means[argmin(means.mean_prob), :ParameterValue]
end

function save_informed_checkpoint(path::AbstractString, df::DataFrame, params::Dict)
	tmp_path = replace(path, r"\.jld2$" => ".tmp.jld2")
	wsave(tmp_path, Dict("results" => df, "informed_extension_params" => params))
	mv(tmp_path, path; force = true)
	return nothing
end

function informed_result_row(
	variant::Symbol,
	run_id::Int,
	parameter_value::Float64,
	problem,
	validation_cost_func;
	n_samples::Int,
	n_mc_samples::Int,
	max_step::Float64,
	batch_size::Int,
	search_radius_factor::Float64,
	max_time::Float64,
)
	variant_index = findfirst(==(variant), B1_INFORMED_VARIANTS)
	Random.seed!(1_000_000 * variant_index + run_id)

	planner = if variant in (:BIT_RDProb, :BIT_Inflated)
		BITStar(
			n_samples = n_samples,
			batch_size = batch_size,
			search_radius_factor = search_radius_factor,
			cost_steer_threshold = max_step,
			sampler = UniformSampler(goal_bias = 0.0),
			max_time = max_time,
			include_goal_sample = true,
		)
	elseif variant == :AIT_Inflated
		AITStar(
			n_samples = n_samples,
			batch_size = batch_size,
			search_radius_factor = search_radius_factor,
			cost_steer_threshold = max_step,
			sampler = UniformSampler(goal_bias = 0.0),
			max_time = max_time,
			include_goal_sample = true,
		)
	else
		error("Unsupported informed benchmark variant: $variant")
	end

	started_at = time()
	try
		# If this benchmark is rerun: use make_growing_kdtree_finder, now the default of the planners, for all of them.
		sol = plan!(planner, problem, make_ntree_finder)
		mc_probs = run_monte_carlo_validation(sol, validation_cost_func; n_samples = n_mc_samples)
		rd_approx = is_successful(sol) ? evaluate_path_cost(sol.path, validation_cost_func) : Inf
		return (
			PlannerVariant = variant,
			ParameterValue = parameter_value,
			RunID = run_id,
			Status = sol.status,
			FinalCost = sol.cost,
			FinalLength = sol.euclidean_length,
			PlanningTime = sol.planning_time,
			MC_Prob_H2 = mc_probs.h2,
			MC_Prob_H3 = mc_probs.h3,
			RD_Approx_Prob = rd_approx,
		)
	catch err
		elapsed = time() - started_at
		@error "Informed benchmark run failed" variant run_id exception = (err, catch_backtrace())
		return (
			PlannerVariant = variant,
			ParameterValue = parameter_value,
			RunID = run_id,
			Status = :error,
			FinalCost = Inf,
			FinalLength = Inf,
			PlanningTime = elapsed,
			MC_Prob_H2 = 1.0,
			MC_Prob_H3 = 1.0,
			RD_Approx_Prob = Inf,
		)
	end
end

"""
	augment_benchmark1_with_informed_planners(; ...)

Append missing BIT*-RD, BIT*-Euclidean, and AIT*-Euclidean runs to a copy of
benchmark 1. The source artifact is never modified. Results are checkpointed
after every batch and existing `(PlannerVariant, RunID)` pairs are skipped.
"""
function augment_benchmark1_with_informed_planners(;
	n_runs::Int = 100,
	n_samples::Int = 5000,
	n_mc_samples::Int = 10000,
	max_step::Float64 = 0.3,
	batch_size::Int = 100,
	checkpoint_batch_size::Int = 5,
	max_tasks::Int = Threads.nthreads(),
	search_radius_factor::Float64 = 1.1,
	max_time::Float64 = 30.0,
	variants = collect(B1_INFORMED_VARIANTS),
	source_filename::String = "benchmark1_baseline_redoCCRRT.jld2",
	output_filename::String = "benchmark1_baseline_redoCCRRT_informed.jld2",
)
	all(variant -> variant in B1_INFORMED_VARIANTS, variants) ||
		error("variants must be selected from $(collect(B1_INFORMED_VARIANTS))")

	source_path = datadir("benchmarks", source_filename)
	output_path = datadir("benchmarks", output_filename)
	load_path = isfile(output_path) ? output_path : source_path
	isfile(load_path) || error("Benchmark artifact not found: $load_path")

	data = wload(load_path)
	df = data["results"]
	Symbol.(names(df)) == B1_RESULT_COLUMNS ||
		error("Unexpected benchmark schema in $load_path: $(names(df))")

	best_chi = Float64(best_inflation_factor(df))
	base_rd_problem = get_paper_scenario(mode = RDMode(max_step))
	inflated_problem = get_paper_scenario(mode = EuclideanMode(max_step, best_chi))
	validation_cost_func = base_rd_problem.bvp.cost

	params = Dict(
		"source_filename" => source_filename,
		"n_runs" => n_runs,
		"n_samples" => n_samples,
		"n_mc_samples" => n_mc_samples,
		"max_step" => max_step,
		"planner_batch_size" => batch_size,
		"checkpoint_batch_size" => checkpoint_batch_size,
		"search_radius_factor" => search_radius_factor,
		"max_time" => max_time,
		"best_chi" => best_chi,
		"variants" => collect(variants),
		"finder" => "make_ntree_finder",
		"sampler" => "UniformSampler(goal_bias=0.0)",
		"include_goal_sample" => true,
	)

	@info "Extending benchmark 1" load_path output_path best_chi n_runs n_samples n_mc_samples max_time
	for variant in variants
		completed = Set(df.RunID[df.PlannerVariant .== variant])
		missing_ids = [run_id for run_id in 1:n_runs if run_id ∉ completed]
		isempty(missing_ids) && (@info "Variant already complete" variant; continue)

		problem = variant == :BIT_RDProb ? base_rd_problem : inflated_problem
		parameter_value = variant == :BIT_RDProb ? 0.0 : best_chi
		@info "Running informed variant" variant remaining = length(missing_ids)

		for batch_start in 1:checkpoint_batch_size:length(missing_ids)
			batch_end = min(batch_start + checkpoint_batch_size - 1, length(missing_ids))
			batch_ids = missing_ids[batch_start:batch_end]
			rows = tmap(batch_ids; scheduler = :dynamic, ntasks = min(max_tasks, length(batch_ids))) do run_id
				informed_result_row(
					variant,
					run_id,
					parameter_value,
					problem,
					validation_cost_func;
					n_samples,
					n_mc_samples,
					max_step,
					batch_size,
					search_radius_factor,
					max_time,
				)
			end
			append!(df, DataFrame(rows); cols = :setequal)
			sort!(df, [:PlannerVariant, :ParameterValue, :RunID])
			save_informed_checkpoint(output_path, df, params)
			@info "Checkpoint saved" variant completed = batch_end total = length(missing_ids) output_path
		end
	end

	return df
end

function parse_variant_env(value::AbstractString)
	return Symbol.(filter(!isempty, strip.(split(value, ','))))
end

if abspath(PROGRAM_FILE) == @__FILE__
	augment_benchmark1_with_informed_planners(
		n_runs = parse(Int, get(ENV, "B1_N_RUNS", "100")),
		n_samples = parse(Int, get(ENV, "B1_N_SAMPLES", "5000")),
		n_mc_samples = parse(Int, get(ENV, "B1_N_MC_SAMPLES", "10000")),
		max_time = parse(Float64, get(ENV, "B1_MAX_TIME", "30.0")),
		checkpoint_batch_size = parse(Int, get(ENV, "B1_CHECKPOINT_BATCH_SIZE", "5")),
		max_tasks = parse(Int, get(ENV, "B1_MAX_TASKS", string(Threads.nthreads()))),
		variants = parse_variant_env(get(ENV, "B1_VARIANTS", join(B1_INFORMED_VARIANTS, ','))),
		output_filename = get(ENV, "B1_OUTPUT_FILENAME", "benchmark1_baseline_redoCCRRT_informed.jld2"),
	)
end
