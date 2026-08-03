using DrWatson
@quickactivate "RiskPlanning"

using CairoMakie
using DataFrames
using JLD2
using LaTeXStrings
using Printf
using Statistics

const SUCCESS_STATUSES = (:success, :success_recovered)

const ANYTIME_PLOT_SPECS = [
	(variant = :Inflated, parameter = 1.05, goal_bias = 0.01, label = "RRT*", color = colorant"#0072B2"),
	(variant = :CCRRT, parameter = 0.2, goal_bias = 0.01, label = "CC-RRT*", color = colorant"#CC79A7"),
	(variant = :RDProb, parameter = 0.0, goal_bias = 0.01, label = "RD-RRT* (prob.)", color = colorant"#D55E00"),
	(variant = :RDRisk, parameter = 1.0, goal_bias = 0.01, label = "RD-RRT* (risk)", color = colorant"#E69F00"),
	(variant = :Hybrid, parameter = 1.0e-4, goal_bias = 0.01, label = "RD-RRT* (hybrid)", color = colorant"#009E73"),
	(variant = :BIT_Inflated, parameter = 1.05, goal_bias = 0.0, label = "BIT*", color = colorant"#56B4E9"),
	(variant = :BIT_RDProb, parameter = 1.0e-8, goal_bias = 0.0, label = "BIT*-RD", color = colorant"#332288"),
	(variant = :AIT_Inflated, parameter = 1.05, goal_bias = 0.0, label = "AIT*", color = colorant"#AA4499"),
	(variant = :AIT_RDProb, parameter = 1.0e-8, goal_bias = 0.0, label = "AIT*-RD", color = colorant"#882255"),
]

const COLLISION_SPECS = filter(
	spec -> spec.variant ∉ (:RDRisk, :Hybrid),
	ANYTIME_PLOT_SPECS,
)

function selected_rows(df, variant, parameter, goal_bias)
	return filter(row ->
		row.PlannerVariant == variant &&
		row.ParameterValue == parameter &&
		row.GoalBias == goal_bias,
		df,
	)
end

function validate_anytime_artifact(summary::DataFrame, history::DataFrame, config::Dict)
	n_runs = config["n_runs"]
	configurations = config["configurations"]
	expected_rows = n_runs * length(configurations)
	nrow(summary) == expected_rows ||
		error("Expected $expected_rows summary rows, found $(nrow(summary))")
	keys = Set(zip(
		summary.PlannerVariant,
		summary.ParameterValue,
		summary.GoalBias,
		summary.RunID,
	))
	length(keys) == nrow(summary) || error("Duplicate planner/parameter/bias/run rows")
	for planner_config in configurations
		count_for_config = count(row ->
			row.PlannerVariant == planner_config.variant &&
			row.GoalBias == planner_config.goal_bias,
			eachrow(summary),
		)
		count_for_config == n_runs || error(
			"Expected $n_runs rows for $(planner_config), found $count_for_config",
		)
	end

	grouped_history = Dict(
		(group.PlannerVariant[1], group.ParameterValue[1], group.GoalBias[1], group.RunID[1]) => group
		for group in groupby(history, [:PlannerVariant, :ParameterValue, :GoalBias, :RunID])
	)
	for row in eachrow(summary)
		key = (row.PlannerVariant, row.ParameterValue, row.GoalBias, row.RunID)
		run_history = get(grouped_history, key, nothing)
		if row.Status in SUCCESS_STATUSES
			run_history === nothing && error("Successful run has no history: $key")
			issorted(run_history.SampleCount) || error("Nonmonotone sample coordinates: $key")
			issorted(run_history.ElapsedTime) || error("Nonmonotone time coordinates: $key")
			costs = run_history.IncumbentCost
			(length(costs) <= 1 ||
				all(diff(costs) .<= 1.0e-10 .* max.(1.0, abs.(costs[1:(end - 1)])))) ||
				error("Nonmonotone incumbent costs: $key")
			isapprox(costs[end], row.FinalCost; rtol = 1.0e-9, atol = 1.0e-12) ||
				error("Final history/summary cost mismatch: $key")
			run_history.SampleCount[1] == row.FirstSolutionSamples ||
				error("First-solution sample mismatch: $key")
			isapprox(run_history.ElapsedTime[1], row.FirstSolutionTime; rtol = 1.0e-9) ||
				error("First-solution time mismatch: $key")
		else
			run_history === nothing || error("Failed run unexpectedly has history: $key")
		end
	end
	return nothing
end

function successful_finite(rows, column)
	successful = filter(row -> row.Status in SUCCESS_STATUSES, rows)
	return filter(isfinite, successful[!, column])
end

function add_collision_violins!(axis, summary, specs)
	for (position, spec) in enumerate(specs)
		rows = selected_rows(summary, spec.variant, spec.parameter, spec.goal_bias)
		values = successful_finite(rows, :MC_Prob_H3)
		if isempty(values)
			text!(axis, position, 0.05; text = "No paths", align = (:center, :bottom))
		else
			violin!(
				axis,
				fill(position, length(values)),
				values;
				color = (spec.color, 0.65),
				strokecolor = spec.color,
				strokewidth = 1.5,
			)
		end
	end
	axis.xticks = (1:length(specs), getproperty.(specs, :label))
	return axis
end

function add_runtime_violins!(axis, summary, specs)
	for (position, spec) in enumerate(specs)
		rows = selected_rows(
			summary,
			spec.variant,
			spec.parameter,
			spec.goal_bias,
		)
		times = log10.(filter(time -> isfinite(time) && time > 0, rows.PlanningTime))
		isempty(times) || violin!(
			axis,
			fill(position, length(times)),
			times;
			color = (spec.color, 0.72),
			strokecolor = spec.color,
			strokewidth = 1.0,
		)
	end
	axis.xticks = (1:length(specs), getproperty.(specs, :label))
	return axis
end

function history_by_run(history, spec, goal_bias)
	rows = selected_rows(history, spec.variant, spec.parameter, goal_bias)
	return Dict(group.RunID[1] => group for group in groupby(rows, :RunID))
end

function normalized_gap_curve(summary, history, spec, goal_bias, grid)
	runs = filter(
		row -> row.Status in SUCCESS_STATUSES,
		selected_rows(summary, spec.variant, spec.parameter, goal_bias),
	)
	histories = history_by_run(history, spec, goal_bias)
	medians = fill(NaN, length(grid))
	lowers = fill(NaN, length(grid))
	uppers = fill(NaN, length(grid))

	for (grid_index, elapsed_time) in enumerate(grid)
		gaps = Float64[]
		for run in eachrow(runs)
			run_history = get(histories, run.RunID, nothing)
			run_history === nothing && continue
			point_index = searchsortedlast(run_history.ElapsedTime, elapsed_time)
			point_index == 0 && continue
			gap = 100.0 * (run_history.IncumbentCost[point_index] / run.FinalCost - 1.0)
			push!(gaps, max(0.0, gap))
		end
		if !isempty(gaps)
			medians[grid_index] = median(gaps)
			lowers[grid_index] = quantile(gaps, 0.25)
			uppers[grid_index] = quantile(gaps, 0.75)
		end
	end
	return medians, lowers, uppers
end

function add_anytime_curves!(axis, summary, history, specs, grid)
	for spec in specs
		median_gap, lower_gap, upper_gap = normalized_gap_curve(
			summary,
			history,
			spec,
			spec.goal_bias,
			grid,
		)
		valid = isfinite.(median_gap)
		any(valid) || continue
		band!(axis, grid[valid], lower_gap[valid], upper_gap[valid]; color = (spec.color, 0.11))
		lines!(axis, grid[valid], median_gap[valid]; color = spec.color, linewidth = 4.0)
		valid_indices = findall(valid)
		marker_indices = valid_indices[1:12:end]
		scatter!(
			axis,
			grid[marker_indices],
			median_gap[marker_indices];
			color = spec.color,
			marker = :circle,
			markersize = 8,
		)
	end
	return axis
end

function planner_summary(summary, specs)
	rows = NamedTuple[]
	safe_median(values) = isempty(values) ? NaN : median(values)
	safe_mean(values) = isempty(values) ? NaN : mean(values)
	for spec in specs
		planner_rows = selected_rows(summary, spec.variant, spec.parameter, spec.goal_bias)
		successful = filter(row -> row.Status in SUCCESS_STATUSES, planner_rows)
		finite_values(column) = filter(isfinite, column)
		push!(rows, (
			Planner = spec.label,
			GoalBias = spec.goal_bias,
			Runs = nrow(planner_rows),
			Successes = nrow(successful),
			MedianPlanningTime = safe_median(finite_values(planner_rows.PlanningTime)),
			MedianFirstSolutionTime = safe_median(finite_values(successful.FirstSolutionTime)),
			MeanFirstCost = safe_mean(finite_values(successful.FirstSolutionCost)),
			MeanFinalCost = safe_mean(finite_values(successful.FinalCost)),
			MeanFirstLength = safe_mean(finite_values(successful.FirstSolutionLength)),
			MeanFinalLength = safe_mean(finite_values(successful.FinalLength)),
			MeanH3 = safe_mean(finite_values(successful.MC_Prob_H3)),
		))
	end
	return DataFrame(rows)
end

function collision_axis(parent, summary; title = nothing)
	axis = Axis(
		parent;
		title = something(title, ""),
		ylabel = "P(Collision)",
		xticklabelrotation = pi / 7,
	)
	add_collision_violins!(axis, summary, COLLISION_SPECS)
	return axis
end


function runtime_axis(parent, summary; title = nothing)
	positive_times = filter(time -> isfinite(time) && time > 0, summary.PlanningTime)
	minimum_exponent = floor(minimum(log10.(positive_times)) * 2) / 2
	maximum_exponent = ceil(maximum(log10.(positive_times)) * 2) / 2
	exponents = collect(minimum_exponent:0.5:maximum_exponent)
	tick_labels = [latexstring("10^{", @sprintf("%.1f", exponent), "}") for exponent in exponents]
	axis = Axis(
		parent;
		title = something(title, ""),
		ylabel = "Planning Time (s)",
		yticks = (exponents, tick_labels),
		xticklabelrotation = pi / 7,
	)
	add_runtime_violins!(axis, summary, ANYTIME_PLOT_SPECS)
	return axis
end

function anytime_axis(parent, summary, history, grid; title = nothing)
	axis = Axis(
		parent;
		title = something(title, ""),
		xlabel = "Elapsed Planning Time (s)",
		ylabel = "Normalized Objective Gap (%)",
		xscale = log10,
		xticks = LogTicks(WilkinsonTicks(6)),
	)
	add_anytime_curves!(axis, summary, history, COLLISION_SPECS, grid)
	return axis
end

function add_figure_legends!(figure, row, specs)
	algorithm_elements = [LineElement(color = spec.color, linewidth = 5) for spec in specs]
	Legend(
		figure[row, 1:2],
		algorithm_elements,
		getproperty.(specs, :label);
		orientation = :horizontal,
		nbanks = 2,
		labelsize = 30,
	)
	return nothing
end

function analyze_benchmark1_anytime_5000(;
	filename = get(ENV, "B1_ANYTIME_FILENAME", "benchmark1_anytime_5000_bucket_v3.jld2"),
)
	data_path = datadir("benchmarks", filename)
	isfile(data_path) || error("Anytime benchmark artifact not found: $data_path")
	data = wload(data_path)
	summary = data["results"]
	history = data["history"]
	config = data["anytime_config"]
	validate_anytime_artifact(summary, history, config)

	CairoMakie.activate!()
	set_theme!(merge(theme_latexfonts(), Theme(fontsize = 50)))

	positive_times = filter(time -> isfinite(time) && time > 0, history.ElapsedTime)
	time_grid = 10.0 .^ collect(range(
		log10(minimum(positive_times)),
		log10(maximum(summary.PlanningTime));
		length = 160,
	))

	fig_collision = Figure(size = (2200, 760))
	collision_axis(fig_collision[1, 1], summary)
	save(plotsdir("analysis1_prob_violin_with_ccrrt_bucket_5000.pdf"), fig_collision)

	fig_runtime = Figure(size = (2400, 820))
	runtime_axis(fig_runtime[1, 1], summary)
	save(plotsdir("analysis1_violintime_with_ccrrt_bucket_5000.pdf"), fig_runtime)

	fig_anytime = Figure(size = (2200, 1050))
	anytime_axis(fig_anytime[1, 1:2], summary, history, time_grid)
	add_figure_legends!(fig_anytime, 2, COLLISION_SPECS)
	rowsize!(fig_anytime.layout, 2, Relative(0.18))
	save(plotsdir("analysis1_anytime_elapsed_bucket_5000.pdf"), fig_anytime)

	fig_combined = Figure(size = (3000, 2200))
	collision_axis(fig_combined[1, 1], summary; title = "(a) Final Collision Probability")
	runtime_axis(
		fig_combined[1, 2],
		summary;
		title = "(b) Planning Time",
	)
	anytime_axis(
		fig_combined[2, 1:2],
		summary,
		history,
		time_grid;
		title = "(c) Anytime Improvement",
	)
	add_figure_legends!(fig_combined, 3, COLLISION_SPECS)
	rowsize!(fig_combined.layout, 3, Relative(0.1))
	save(plotsdir("analysis1_anytime_bucket_5000.pdf"), fig_combined)

	result_summary = planner_summary(summary, ANYTIME_PLOT_SPECS)
	println("--- Benchmark 1 unified 5,000-sample summary ---")
	println(result_summary)
	println("Artifact: $data_path")
	println("History rows: $(nrow(history))")
	return result_summary
end

if abspath(PROGRAM_FILE) == @__FILE__
	analyze_benchmark1_anytime_5000()
end
