using DrWatson
@quickactivate "RiskPlanning"

using CairoMakie
using DataFrames
using Distributions
using JLD2
using JSON
using Printf
using Random
using Statistics
using StaticArrays

using RiskPlanning

function wilson_interval(k::Integer, n::Integer; z::Real = 1.96)
	n <= 0 && return (NaN, NaN)
	phat = k / n
	denom = 1 + z^2 / n
	center = (phat + z^2 / (2n)) / denom
	margin = z / denom * sqrt(phat * (1 - phat) / n + z^2 / (4n^2))
	return (max(0.0, center - margin), min(1.0, center + margin))
end

function fit_line_with_confband(x_in, y_in; level = 0.95, n_grid = 250)
	x = Float64.(x_in)
	y = Float64.(y_in)
	mask = isfinite.(x) .& isfinite.(y)
	x = x[mask]
	y = y[mask]
	n = length(x)
	n < 3 && error("Need at least 3 finite points for regression. Got n=$n")

	xbar = mean(x)
	ybar = mean(y)
	Sxx = sum((x .- xbar).^2)
	Sxy = sum((x .- xbar) .* (y .- ybar))
	beta = Sxy / Sxx
	alpha = ybar - beta * xbar
	yhat = alpha .+ beta .* x
	sse = sum((y .- yhat).^2)
	sigma2 = sse / (n - 2)
	se_beta = sqrt(sigma2 / Sxx)
	se_alpha = sqrt(sigma2 * (1 / n + (xbar^2) / Sxx))
	tcrit = quantile(TDist(n - 2), 1 - (1 - level) / 2)

	x_grid = collect(range(minimum(x), maximum(x), length = n_grid))
	y_pred = alpha .+ beta .* x_grid
	se_mean = sqrt.(sigma2 .* (1 / n .+ (x_grid .- xbar).^2 ./ Sxx))
	band = tcrit .* se_mean
	return (
		alpha = alpha,
		beta = beta,
		se_alpha = se_alpha,
		se_beta = se_beta,
		tcrit = tcrit,
		x_grid = x_grid,
		y_pred = y_pred,
		y_lo = y_pred .- band,
		y_hi = y_pred .+ band,
		n = n,
	)
end

function h3_sampling_mode_values(df::DataFrame)
	if :H3SamplingMode in propertynames(df)
		return sort(unique(String.(df.H3SamplingMode)))
	end
	return ["joint_valid"]
end

function h3_sampling_mode_mask(df::DataFrame, h3_sampling_mode)
	if :H3SamplingMode in propertynames(df)
		return String.(df.H3SamplingMode) .== String(h3_sampling_mode)
	end
	return trues(nrow(df))
end

function successful_rows(df::DataFrame, heading_mode::AbstractString, h3_sampling_mode = nothing)
	status_ok = map(status -> string(status) in ("success", "success_recovered"), df.Status)
	heading_ok = df.HeadingMode .== heading_mode
	mode_ok = isnothing(h3_sampling_mode) ? trues(nrow(df)) : h3_sampling_mode_mask(df, h3_sampling_mode)
	finite_ok = isfinite.(df.RDApproxP) .& isfinite.(df.MujocoCollisionRate)
	return df[status_ok .& heading_ok .& mode_ok .& finite_ok, :]
end

function top_accuracy_rows(df::DataFrame; n::Integer = 10)
	status_ok = map(status -> string(status) in ("success", "success_recovered"), df.Status)
	finite_ok = isfinite.(df.RDApproxP) .& isfinite.(df.MujocoCollisionRate)
	df_valid = copy(df[status_ok .& finite_ok, :])
	nrow(df_valid) == 0 && return df_valid

	df_valid.AbsoluteError = abs.(Float64.(df_valid.RDApproxP) .- Float64.(df_valid.MujocoCollisionRate))
	group_keys = [:ScenarioSeed]
	:H3SamplingMode in propertynames(df_valid) && push!(group_keys, :H3SamplingMode)
	seed_accuracy = combine(
		groupby(df_valid, group_keys),
		:AbsoluteError => mean => :MeanAbsoluteError,
		:AbsoluteError => minimum => :BestAbsoluteError,
		:AbsoluteError => maximum => :WorstAbsoluteError,
		:HeadingMode => length => :SuccessfulRows,
		:RDApproxP => first => :RDApproxP,
	)
	sort!(seed_accuracy, [:MeanAbsoluteError, :WorstAbsoluteError, :ScenarioSeed])
	row_count = min(n, nrow(seed_accuracy))
	return seed_accuracy[1:row_count, :]
end

function accuracy_detail_rows(df::DataFrame)
	status_ok = map(status -> string(status) in ("success", "success_recovered"), df.Status)
	finite_ok = isfinite.(df.RDApproxP) .& isfinite.(df.MujocoCollisionRate)
	df_valid = copy(df[status_ok .& finite_ok, :])
	nrow(df_valid) == 0 && return df_valid

	df_valid.AbsoluteError = abs.(Float64.(df_valid.RDApproxP) .- Float64.(df_valid.MujocoCollisionRate))
	sort_cols = [:ScenarioSeed]
	:H3SamplingMode in propertynames(df_valid) && push!(sort_cols, :H3SamplingMode)
	push!(sort_cols, :HeadingMode)
	sort!(df_valid, sort_cols)
	selected_cols = [:ScenarioSeed]
	:H3SamplingMode in propertynames(df_valid) && push!(selected_cols, :H3SamplingMode)
	append!(selected_cols, [:HeadingMode, :RDApproxP])
	return select(
		df_valid,
		selected_cols...,
		:MujocoCollisionRate => :SimulatedPC,
		:AbsoluteError,
		:MujocoRolloutCount,
		:MujocoCollisionCount,
		:PathLength,
	)
end

const B9_MODE_COLORS = Dict(
	"joint_valid" => :forestgreen,
	"independent_valid" => :dodgerblue,
	"independent_allow_outside" => :darkorange,
)

const B9_MODE_LABELS = Dict(
	"joint_valid" => "Joint Valid",
	"independent_valid" => "Independent Valid",
	"independent_allow_outside" => "Independent Allow Outside",
)

function _mode_color(h3_sampling_mode)
	return get(B9_MODE_COLORS, String(h3_sampling_mode), :purple)
end

function _mode_label(h3_sampling_mode)
	mode = String(h3_sampling_mode)
	return get(B9_MODE_LABELS, mode, join(uppercasefirst.(split(replace(mode, "_" => " "))), " "))
end

function _fit_label(prefix, fit)
	delta_alpha = fit.tcrit * fit.se_alpha
	delta_beta = fit.tcrit * fit.se_beta
	return @sprintf(
		"%s: y = %.3f ± %.3f + (%.2f ± %.2f)x",
		prefix,
		fit.alpha,
		delta_alpha,
		fit.beta,
		delta_beta,
	)
end

function _plot_probability_series!(
	ax,
	df_mode::DataFrame,
	value_col::Symbol,
	ci_low_col::Symbol,
	ci_high_col::Symbol,
	fit_label_prefix::AbstractString,
	color;
	marker = :circle,
	linestyle = :solid,
)
	if !(value_col in propertynames(df_mode) && ci_low_col in propertynames(df_mode) && ci_high_col in propertynames(df_mode))
		return nothing
	end

	x = Float64.(df_mode.RDApproxP)
	y = Float64.(df_mode[!, value_col])
	yerr_low = y .- Float64.(df_mode[!, ci_low_col])
	yerr_high = Float64.(df_mode[!, ci_high_col]) .- y
	finite_ok = isfinite.(x) .& isfinite.(y) .& isfinite.(yerr_low) .& isfinite.(yerr_high)
	x = x[finite_ok]
	y = y[finite_ok]
	yerr_low = yerr_low[finite_ok]
	yerr_high = yerr_high[finite_ok]
	length(x) == 0 && return nothing

	errorbars!(ax, x, y, yerr_low, yerr_high, color = (color, 0.45), whiskerwidth = 8)
	scatter!(ax, x, y, color = (color, 0.85), markersize = 14, marker = marker)

	if length(x) >= 3 && length(unique(x)) >= 2
		fit = fit_line_with_confband(x, y; level = 0.95)
		band!(ax, fit.x_grid, fit.y_lo, fit.y_hi, color = (color, 0.14))
		lines!(
			ax,
			fit.x_grid,
			fit.y_pred,
			color = color,
			linestyle = linestyle,
			linewidth = 3,
			label = _fit_label(fit_label_prefix, fit),
		)
	end
	return (x = x, y = y, y_hi = y .+ yerr_high)
end

function plot_sampling_mode(
	df::DataFrame,
	heading_mode::AbstractString;
	h3_sampling_mode = "joint_valid",
	output_prefix = "analysis_b9_mujoco_rd_probability",
	include_geometric_h3::Bool = true,
)
	CairoMakie.activate!()
	set_theme!(merge(theme_latexfonts(), Theme(fontsize = 50)))
	fig = Figure(size = (1200, 1350))
	ax = Axis(
		fig[1, 1],
		xlabel = "RD-Approx P(C)",
		ylabel = "Simulated P(C)",
		aspect = DataAspect(),
	)

	axis_max = 0.01
	series_count = 0
	df_mode = successful_rows(df, heading_mode, h3_sampling_mode)
	color = _mode_color(h3_sampling_mode)
	result = _plot_probability_series!(
		ax,
		df_mode,
		:MujocoCollisionRate,
		:MujocoCILow,
		:MujocoCIHigh,
		"MuJoCo",
		color;
		marker = :circle,
	)
	if !isnothing(result)
		axis_max = max(axis_max, maximum(result.x), maximum(result.y_hi))
		series_count += 1
	end

	if include_geometric_h3 && :GeometricH3CollisionRate in propertynames(df_mode)
		geometric_result = _plot_probability_series!(
			ax,
			df_mode,
			:GeometricH3CollisionRate,
			:GeometricH3CILow,
			:GeometricH3CIHigh,
			"Geometric",
			:black;
			marker = :rect,
			linestyle = :solid,
		)
		if !isnothing(geometric_result)
			axis_max = max(axis_max, maximum(geometric_result.x), maximum(geometric_result.y_hi))
			series_count += 1
		end
	end

	if series_count == 0
		@warn "No successful rows for heading mode and H3 sampling mode" heading_mode h3_sampling_mode
		return nothing
	end

	ablines!(ax, 0, 1, color = :red, linestyle = :dashdot, linewidth = 2, label = "Perfect fit")
	xlims!(ax, 0, 1.08 * axis_max)
	ylims!(ax, 0, 1.08 * axis_max)
	Legend(
		fig[0, 1],
		ax,
		orientation = :vertical,
		framevisible = true,
		framecolor = :black,
		backgroundcolor = :white,
		tellwidth = false,
		halign = :left,
	)
	rowsize!(fig.layout, 1, Aspect(1, 1.0))
	rowgap!(fig.layout, 10)

	output_pdf = plotsdir("$(output_prefix)_$(heading_mode)_$(String(h3_sampling_mode)).pdf")
	output_png = plotsdir("$(output_prefix)_$(heading_mode)_$(String(h3_sampling_mode)).png")
	save(output_pdf, fig)
	save(output_png, fig)
	@info "Saved plot" heading_mode h3_sampling_mode output_pdf output_png rows = nrow(df_mode)
	return fig
end

function plot_heading_mode(
	df::DataFrame,
	heading_mode::AbstractString;
	output_prefix = "analysis_b9_mujoco_rd_probability",
	h3_sampling_modes = nothing,
	include_geometric_h3::Bool = true,
)
	sampling_modes = isnothing(h3_sampling_modes) ? h3_sampling_mode_values(df) : String.(collect(h3_sampling_modes))
	figures = Dict{String,Any}()
	for h3_sampling_mode in sampling_modes
		figures[String(h3_sampling_mode)] = plot_sampling_mode(
			df,
			heading_mode;
			h3_sampling_mode = h3_sampling_mode,
			output_prefix = output_prefix,
			include_geometric_h3 = include_geometric_h3,
		)
	end
	return figures
end

function save_mujoco_rd_probability_plots(
	df::DataFrame;
	output_prefix = "analysis_b9_mujoco_rd_probability",
	heading_modes = sort(unique(String.(df.HeadingMode))),
	h3_sampling_modes = nothing,
	include_geometric_h3::Bool = true,
)
	figures = Dict{String,Any}()
	sampling_modes = isnothing(h3_sampling_modes) ? h3_sampling_mode_values(df) : String.(collect(h3_sampling_modes))
	for heading_mode in heading_modes
		for h3_sampling_mode in sampling_modes
			figures["$(String(heading_mode))_$(String(h3_sampling_mode))"] = plot_sampling_mode(
				df,
				String(heading_mode);
				h3_sampling_mode = h3_sampling_mode,
				output_prefix = output_prefix,
				include_geometric_h3 = include_geometric_h3,
			)
		end
	end
	return figures
end

function _default_b9_input_filename(include_geometric_h3::Bool)
	geometric_filename = "benchmark9_mujoco_rd_probability_with_geometric_h3.jld2"
	if include_geometric_h3 && isfile(datadir("benchmarks", geometric_filename))
		return geometric_filename
	end
	return "benchmark9_mujoco_rd_probability.jld2"
end

function save_mujoco_rd_probability_plots(;
	input_filename = nothing,
	output_prefix = "analysis_b9_mujoco_rd_probability",
	heading_modes = nothing,
	h3_sampling_modes = nothing,
	include_geometric_h3::Bool = true,
)
	input_filename = isnothing(input_filename) ? _default_b9_input_filename(include_geometric_h3) : input_filename
	input_path = datadir("benchmarks", input_filename)
	isfile(input_path) || error("Results file not found: $input_path")
	data = wload(input_path)
	df = data["results"]
	selected_heading_modes = isnothing(heading_modes) ? sort(unique(String.(df.HeadingMode))) : heading_modes
	return save_mujoco_rd_probability_plots(
		df;
		output_prefix = output_prefix,
		heading_modes = selected_heading_modes,
		h3_sampling_modes = h3_sampling_modes,
		include_geometric_h3 = include_geometric_h3,
	)
end

function _bundle_svector2(values)
	return SVector{2,Float64}(Float64(values[1]), Float64(values[2]))
end

function geometric_h3_collision_summary(row; n_geometric_h3_samples::Integer = 1000)
	n_geometric_h3_samples > 0 || error("n_geometric_h3_samples must be positive")
	spec = load_scenario_spec(String(row.ScenarioPath))
	bundle = JSON.parsefile(String(row.BundlePath))
	path = [_bundle_svector2(point) - spec.robot_center_offset for point in bundle["robot_centerline"]]
	problem = build_planning_problem(spec, HybridMode(0.3, 1.0e-8))
	validation_cost = RDProb(problem.bvp.cost.obstacles)
	Random.seed!(hash((:benchmark9_geometric_h3, Int(row.ScenarioSeed), String(row.HeadingMode))))
	rate = mc_simulation_h3(path, validation_cost, n_geometric_h3_samples)
	count = round(Int, rate * n_geometric_h3_samples)
	ci_low, ci_high = wilson_interval(count, n_geometric_h3_samples)
	return (count = count, n = n_geometric_h3_samples, rate = rate, ci_low = ci_low, ci_high = ci_high)
end

function _row_has_existing_file(df::DataFrame, row_index::Integer, column::Symbol)
	column in propertynames(df) || return false
	value = df[row_index, column]
	return !ismissing(value) && isfile(String(value))
end

function add_geometric_h3_to_mujoco_results(;
	input_filename = "benchmark9_mujoco_rd_probability.jld2",
	output_filename = "$(splitext(input_filename)[1])_with_geometric_h3.jld2",
	n_geometric_h3_samples::Integer = 1000,
)
	n_geometric_h3_samples > 0 || error("n_geometric_h3_samples must be positive")
	input_path = datadir("benchmarks", input_filename)
	isfile(input_path) || error("Results file not found: $input_path")
	data = wload(input_path)
	df = copy(data["results"])

	counts = Vector{Int}(undef, nrow(df))
	sample_counts = Vector{Int}(undef, nrow(df))
	rates = Vector{Float64}(undef, nrow(df))
	ci_lows = Vector{Float64}(undef, nrow(df))
	ci_highs = Vector{Float64}(undef, nrow(df))
	fill!(counts, 0)
	fill!(sample_counts, 0)
	fill!(rates, NaN)
	fill!(ci_lows, NaN)
	fill!(ci_highs, NaN)

	group_keys = [:ScenarioSeed]
	:HeadingMode in propertynames(df) && push!(group_keys, :HeadingMode)

	for group in groupby(df, group_keys)
		row_indices = parentindices(group)[1]
		valid_indices = Int[]
		for row_index in row_indices
			status_ok = string(df[row_index, :Status]) in ("success", "success_recovered")
			if status_ok && _row_has_existing_file(df, row_index, :ScenarioPath) && _row_has_existing_file(df, row_index, :BundlePath)
				push!(valid_indices, row_index)
			end
		end

		if isempty(valid_indices)
			continue
		end

		summary = geometric_h3_collision_summary(
			df[first(valid_indices), :];
			n_geometric_h3_samples = n_geometric_h3_samples,
		)
		counts[row_indices] .= summary.count
		sample_counts[row_indices] .= summary.n
		rates[row_indices] .= summary.rate
		ci_lows[row_indices] .= summary.ci_low
		ci_highs[row_indices] .= summary.ci_high
	end

	df.GeometricH3CollisionCount = counts
	df.GeometricH3SampleCount = sample_counts
	df.GeometricH3CollisionRate = rates
	df.GeometricH3CILow = ci_lows
	df.GeometricH3CIHigh = ci_highs

	output_path = datadir("benchmarks", output_filename)
	data["results"] = df
	data["geometric_h3_input_path"] = input_path
	data["geometric_h3_samples"] = n_geometric_h3_samples
	data["geometric_h3_group_keys"] = String.(group_keys)
	wsave(output_path, data)
	@info "Saved benchmark 9 results with geometric H3 validation" output_path rows = nrow(df) samples = n_geometric_h3_samples group_keys
	return df
end

function analyze_mujoco_rd_probability(; input_filename = "benchmark9_mujoco_rd_probability.jld2")
	input_path = datadir("benchmarks", input_filename)
	isfile(input_path) || error("Results file not found: $input_path")
	data = wload(input_path)
	df = data["results"]
	top_accuracy = top_accuracy_rows(df; n = 10)
	accuracy_details = accuracy_detail_rows(df)
	top_accuracy_filename = "$(splitext(basename(input_filename))[1])_top_accuracy.jld2"
	top_accuracy_path = datadir("benchmarks", top_accuracy_filename)
	wsave(top_accuracy_path, Dict(
		"top_accuracy" => top_accuracy,
		"accuracy_details" => accuracy_details,
		"input_path" => input_path,
	))
	@info "Top 10 most accurate scenario seeds for estimation" top_accuracy_path top_accuracy

	return save_mujoco_rd_probability_plots(df)
end

analyze_mujoco_rd_probability()
