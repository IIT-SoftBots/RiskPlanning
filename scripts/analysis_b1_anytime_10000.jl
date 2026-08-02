using DrWatson
@quickactivate "RiskPlanning"

using CairoMakie
using DataFrames
using JLD2
using LaTeXStrings
using Printf
using Statistics

const PRIMARY_GOAL_BIAS = 0.01
const CONTROL_GOAL_BIAS = 0.0
const SUCCESS_STATUSES = (:success, :success_recovered)

const ANYTIME_PLOT_SPECS = [
	(variant = :Inflated, parameter = 1.05, label = "RRT*", color = colorant"#0072B2"),
	(variant = :CCRRT, parameter = 0.2, label = "CC-RRT*", color = colorant"#CC79A7"),
	(variant = :RDProb, parameter = 0.0, label = "RD-RRT* (prob.)", color = colorant"#D55E00"),
	(variant = :RDRisk, parameter = 1.0, label = "RD-RRT* (risk)", color = colorant"#E69F00"),
	(variant = :Hybrid, parameter = 1.0e-4, label = "RD-RRT* (hybrid)", color = colorant"#009E73"),
	(variant = :BIT_Inflated, parameter = 1.05, label = "BIT*", color = colorant"#56B4E9"),
	(variant = :BIT_RDProb, parameter = 0.0, label = "BIT*-RD", color = colorant"#332288"),
	(variant = :AIT_Inflated, parameter = 1.05, label = "AIT*", color = colorant"#AA4499"),
]

const COLLISION_SPECS = filter(
	spec -> spec.variant ∉ (:RDRisk, :Hybrid),
	ANYTIME_PLOT_SPECS,
)

const CONTROL_VARIANTS = Set((
	:Inflated,
	:RDProb,
	:BIT_Inflated,
	:BIT_RDProb,
	:AIT_Inflated,
))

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
		rows = selected_rows(summary, spec.variant, spec.parameter, PRIMARY_GOAL_BIAS)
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

function add_runtime_violins!(axis, summary, specs; add_legend = true)
	for (position, spec) in enumerate(specs)
		primary_rows = selected_rows(
			summary,
			spec.variant,
			spec.parameter,
			PRIMARY_GOAL_BIAS,
		)
		primary_times = log10.(filter(time -> isfinite(time) && time > 0, primary_rows.PlanningTime))
		if spec.variant in CONTROL_VARIANTS
			control_rows = selected_rows(
				summary,
				spec.variant,
				spec.parameter,
				CONTROL_GOAL_BIAS,
			)
			control_times = log10.(filter(time -> isfinite(time) && time > 0, control_rows.PlanningTime))
			isempty(primary_times) || violin!(
				axis,
				fill(position, length(primary_times)),
				primary_times;
				side = :left,
				color = (spec.color, 0.72),
				strokecolor = spec.color,
				strokewidth = 1.0,
			)
			isempty(control_times) || violin!(
				axis,
				fill(position, length(control_times)),
				control_times;
				side = :right,
				color = (spec.color, 0.22),
				strokecolor = spec.color,
				strokewidth = 2.5,
			)
		else
			isempty(primary_times) || violin!(
				axis,
				fill(position, length(primary_times)),
				primary_times;
				color = (spec.color, 0.72),
				strokecolor = spec.color,
				strokewidth = 1.0,
			)
		end
	end
	axis.xticks = (1:length(specs), getproperty.(specs, :label))
	if add_legend
		elements = [
			PolyElement(color = (:gray40, 0.72), strokecolor = :gray20),
			PolyElement(color = (:gray40, 0.22), strokecolor = :gray20, strokewidth = 2.5),
		]
		axislegend(
			axis,
			elements,
			["goal bias = 0.01", "goal bias = 0"];
			position = :lt,
			labelsize = 32,
		)
	end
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

function add_anytime_curves!(axis, summary, history, specs, grid; add_legends = true)
	for spec in specs
		biases = spec.variant in CONTROL_VARIANTS ?
			(PRIMARY_GOAL_BIAS, CONTROL_GOAL_BIAS) : (PRIMARY_GOAL_BIAS,)
		for goal_bias in biases
			median_gap, lower_gap, upper_gap = normalized_gap_curve(
				summary,
				history,
				spec,
				goal_bias,
				grid,
			)
			valid = isfinite.(median_gap)
			any(valid) || continue
			is_control = goal_bias == CONTROL_GOAL_BIAS
			line_style = is_control ? :dash : :solid
			marker = is_control ? :rect : :circle
			band!(
				axis,
				grid[valid],
				lower_gap[valid],
				upper_gap[valid];
				color = (spec.color, is_control ? 0.05 : 0.11),
			)
			lines!(
				axis,
				grid[valid],
				median_gap[valid];
				color = spec.color,
				linestyle = line_style,
				linewidth = is_control ? 3.0 : 4.0,
			)
			valid_indices = findall(valid)
			marker_indices = valid_indices[1:12:end]
			scatter!(
				axis,
				grid[marker_indices],
				median_gap[marker_indices];
				color = spec.color,
				marker,
				markersize = is_control ? 10 : 8,
			)
		end
	end
	if add_legends
		algorithm_elements = [LineElement(color = spec.color, linewidth = 5) for spec in specs]
		bias_elements = [
			LineElement(color = :black, linewidth = 4, linestyle = :solid),
			LineElement(color = :black, linewidth = 3, linestyle = :dash),
		]
		algorithm_legend = Legend(
			axis.parent,
			algorithm_elements,
			getproperty.(specs, :label);
			orientation = :horizontal,
			nbanks = 2,
			labelsize = 30,
		)
		bias_legend = Legend(
			axis.parent,
			bias_elements,
			["goal bias = 0.01", "goal bias = 0"];
			orientation = :horizontal,
			labelsize = 30,
		)
		return axis, algorithm_legend, bias_legend
	end
	return axis
end

function planner_summary(summary, specs)
	rows = NamedTuple[]
	safe_median(values) = isempty(values) ? NaN : median(values)
	safe_mean(values) = isempty(values) ? NaN : mean(values)
	for spec in specs
		biases = spec.variant in CONTROL_VARIANTS ?
			(PRIMARY_GOAL_BIAS, CONTROL_GOAL_BIAS) : (PRIMARY_GOAL_BIAS,)
		for goal_bias in biases
			planner_rows = selected_rows(summary, spec.variant, spec.parameter, goal_bias)
			successful = filter(row -> row.Status in SUCCESS_STATUSES, planner_rows)
			finite_values(column) = filter(isfinite, column)
			push!(rows, (
				Planner = spec.label,
				GoalBias = goal_bias,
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


function runtime_axis(parent, summary; title = nothing, add_legend = true)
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
	add_runtime_violins!(axis, summary, ANYTIME_PLOT_SPECS; add_legend)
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
	add_anytime_curves!(axis, summary, history, COLLISION_SPECS, grid; add_legends = false)
	return axis
end

function add_figure_legends!(figure, row, specs)
	algorithm_elements = [LineElement(color = spec.color, linewidth = 5) for spec in specs]
	bias_elements = [
		LineElement(color = :black, linewidth = 4, linestyle = :solid),
		LineElement(color = :black, linewidth = 3, linestyle = :dash),
	]
	Legend(
		figure[row, 1],
		algorithm_elements,
		getproperty.(specs, :label);
		orientation = :horizontal,
		nbanks = 2,
		labelsize = 30,
	)
	Legend(
		figure[row, 2],
		bias_elements,
		["goal bias = 0.01", "goal bias = 0"];
		orientation = :horizontal,
		labelsize = 30,
	)
	return nothing
end

function analyze_benchmark1_anytime_10000(;
	filename = get(ENV, "B1_ANYTIME_FILENAME", "benchmark1_anytime_10000.jld2"),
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
	save(plotsdir("analysis1_prob_violin_with_ccrrt.pdf"), fig_collision)

	fig_runtime = Figure(size = (2400, 820))
	runtime_axis(fig_runtime[1, 1], summary)
	save(plotsdir("analysis1_violintime_with_ccrrt.pdf"), fig_runtime)

	fig_anytime = Figure(size = (2200, 1050))
	anytime_axis(fig_anytime[1, 1:2], summary, history, time_grid)
	add_figure_legends!(fig_anytime, 2, COLLISION_SPECS)
	rowsize!(fig_anytime.layout, 2, Relative(0.18))
	save(plotsdir("analysis1_anytime_elapsed_10000.pdf"), fig_anytime)

	fig_combined = Figure(size = (3000, 2200))
	collision_axis(fig_combined[1, 1], summary; title = "(a) Final Collision Probability")
	runtime_axis(
		fig_combined[1, 2],
		summary;
		title = "(b) Planning Time",
		add_legend = true,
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
	save(plotsdir("analysis1_anytime_10000.pdf"), fig_combined)

	result_summary = planner_summary(summary, ANYTIME_PLOT_SPECS)
	println("--- Benchmark 1 unified 10,000-sample summary ---")
	println(result_summary)
	println("Artifact: $data_path")
	println("History rows: $(nrow(history))")
	return result_summary
end

if abspath(PROGRAM_FILE) == @__FILE__
	analyze_benchmark1_anytime_10000()
end
