using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using DataFrames
using DataFramesMeta
using JLD2
using GLMakie
using CairoMakie
using Statistics
using Colors

function ensure_mini_b7_columns(df::DataFrame)
	cols = Set(Symbol.(names(df)))
	if :ConfigIndex in cols && :ConfigLabel in cols
		return df
	end

	@warn "Legacy benchmark7 results detected (missing ConfigIndex/ConfigLabel). Deriving plotting groups from available columns."

	group_cols = Symbol[]
	for c in [:ConfigID, :Scenario, :PlannerVariant, :Sampler, :DistType, :NSamples, :SearchRadius, :SteerThreshold]
		(c in cols) && push!(group_cols, c)
	end

	isempty(group_cols) && error("Cannot derive config grouping columns from results_df")

	cfg = unique(select(df, group_cols))
	sort!(cfg, group_cols)
	cfg.ConfigIndex = collect(1:nrow(cfg))

	has_dist = :DistType in cols
	has_variant = :PlannerVariant in cols
	cfg.ConfigLabel = [
		"$(row.Scenario) | $(has_variant ? string(row.PlannerVariant) * " | " : "")$(row.Sampler) | dist=$(has_dist ? string(row.DistType) : "n/a") | steer=$(row.SteerThreshold)"
		for (i, row) in enumerate(eachrow(cfg))
	]

	return leftjoin(df, cfg; on=group_cols)
end
function prep_bar_data(sub::DataFrame)
	labels = String.(sub.Label)
	values = Float64.(sub.Percent)
	non_other = labels .!= "Other"
	labels = labels[non_other]
	values = values[non_other]

	total = sum(values)
	total > 0.0 && (values = (values ./ total) .* 100.0)

	order_main = sortperm(values, rev=true)
	labels_main = labels[order_main]
	values_main = values[order_main]

	return labels_main, values_main
end

format_high_label(label::String) = replace(label, "Main Loop/" => "")
format_high_label(label) = string(label)

function prep_group_bar_data(sub::DataFrame, group::Symbol)
	labels, values = prep_bar_data(sub)
	display_labels = group == :high ? [format_high_label(l) for l in labels] : labels
	return labels, display_labels, values
end

function plot_stacked_row!(
	ax,
	y::Float64,
	plot_labels::Vector{String},
	values::Vector{Float64},
	group::Symbol,
	color_map::Dict{Tuple{Symbol, String}, Any}
)
	left = 0.0
	for (label, value) in zip(plot_labels, values)
		value <= 0 && continue
		rect = Rect(left, y - 0.3, value, 0.6)
		poly!(ax, rect; color=color_map[(group, label)], strokecolor=:black, strokewidth=0.2)
		left += value
	end
	return ax
end

function build_big_grid_plot(df::DataFrame, color_map::Dict{Tuple{Symbol, String}, Any})
	config_order = sort(unique(Int.(df.ConfigIndex)))
	if length(config_order) != 8
		@warn "Expected 8 configs for mini b7, found $(length(config_order)); plotting first 8."
		config_order = config_order[1:min(8, length(config_order))]
	end

	fig = Figure(size=(1900, 1000))
	grid = fig[1, 1] = GridLayout()
	n_rows, n_cols = 4, 2

	for (k, config_idx) in enumerate(config_order)
		r = ((k - 1) % n_rows) + 1
		c = ((k - 1) ÷ n_rows) + 1
		df_cfg = @rsubset(df, :ConfigIndex == config_idx)

		cfg_label = unique(String.(df_cfg.ConfigLabel))[1]
		cfg_label = replace(cfg_label, r"^\s*\d+\)\s*" => "")
		run_count = unique(Int.(df_cfg.RunCount))[1]
		success_count = unique(Int.(df_cfg.SuccessCount))[1]

		ax = Axis(
			grid[r, c],
			title="$cfg_label"
		)

		xlims!(ax, 0, 100)
		ylims!(ax, 0.4, 2.6)
		if r == n_rows
			ax.xticks = 0:20:100
		end
		if c == 1
			ax.yticks = (1:2, ["Kernel", "High"])
		else
			ax.yticks = (1:2, ["", ""])
		end

		(c == n_cols) && hideydecorations!(ax, ticks=false, ticklabels=false, label=false)
		(r < n_rows) && hidexdecorations!(ax, ticks=false, ticklabels=false, grid=false)

		high_df = @rsubset(df_cfg, :GroupType == ^(:high))
		low_df = @rsubset(df_cfg, :GroupType == ^(:low))

		_, labels_high, values_high = prep_group_bar_data(high_df, :high)
		_, labels_low, values_low = prep_group_bar_data(low_df, :low)

		plot_stacked_row!(ax, 2.0, labels_high, values_high, :high, color_map)
		plot_stacked_row!(ax, 1.0, labels_low, values_low, :low, color_map)
	end

	high_labels = sort(unique([format_high_label(String(l)) for l in unique(df[(df.GroupType .== :high) .& (df.Label .!= "Other"), :Label])]))
	low_labels = sort(unique(String.(unique(df[(df.GroupType .== :low) .& (df.Label .!= "Other"), :Label]))))

	high_elements = [PolyElement(color=color_map[(:high, label)], strokecolor=:black, strokewidth=0.2) for label in high_labels]
	low_elements = [PolyElement(color=color_map[(:low, label)], strokecolor=:black, strokewidth=0.2) for label in low_labels]

	leg_grid = fig[2, 1] = GridLayout()
	Legend(
		leg_grid[1, 1],
		high_elements,
		high_labels,
		"High-level Calls";
		orientation=:horizontal,
		nbanks=3,
		labelsize=28,
		titlesize=28
	)
	Legend(
		leg_grid[1, 2],
		low_elements,
		low_labels,
		"Kernel Calls";
		orientation=:horizontal,
		nbanks=3,
		labelsize=28,
		titlesize=28
	)

	return fig
end

function main(do_save=true)
	results_path = datadir("benchmarks", "benchmark7_timing_breakdown.jld2")
	if !isfile(results_path)
		@error "Results file not found. Please run benchmark7_timing_breakdown.jl first."
		return
	end

	data = wload(results_path)
	df = ensure_mini_b7_columns(data["results_df"])

	high_plot_labels = unique([format_high_label(String(l)) for l in unique(df[(df.GroupType .== :high) .& (df.Label .!= "Other"), :Label])])
	low_plot_labels = unique(String.(unique(df[(df.GroupType .== :low) .& (df.Label .!= "Other"), :Label])))

	all_plot_keys = vcat([(:high, label) for label in high_plot_labels], [(:low, label) for label in low_plot_labels])
	all_palette = distinguishable_colors(length(all_plot_keys))

	color_map = Dict{Tuple{Symbol, String}, Any}()
	for (key, color) in zip(all_plot_keys, all_palette)
		color_map[key] = color
	end

	set_theme!(theme_latexfonts(), fontsize=25)
	fig = build_big_grid_plot(df, color_map)

	if do_save
		CairoMakie.activate!()
		output_name = "analysis_b7_timing_grid.pdf"
		save(plotsdir(output_name), fig)
		@info "Saved plots/$output_name"
	else
		GLMakie.activate!()
		display(GLMakie.Screen(), fig)
	end
end
##
main()
