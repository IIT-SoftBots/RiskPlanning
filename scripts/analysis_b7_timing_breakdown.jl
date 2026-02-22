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

function plot_stacked_bar!(ax, labels::Vector{String}, values::Vector{Float64}; colors)
	left = 0.0
	for (i, (label, value)) in enumerate(zip(labels, values))
		value <= 0 && continue
		rect = Rect(left, 0.75, value, 0.5)
		poly!(ax, rect; color=colors[i], label=label)
		left += value
	end
	return ax
end

function timing_breakdown_plot(df_config::DataFrame, color_map::Dict)
	config_id = unique(df_config.ConfigID)[1]
	scenario = unique(df_config.Scenario)[1]
	sampler = unique(df_config.Sampler)[1]
	n_samples = unique(df_config.NSamples)[1]
	search_radius = unique(df_config.SearchRadius)[1]
	steer_threshold = unique(df_config.SteerThreshold)[1]
	run_count = unique(df_config.RunCount)[1]
	success_count = unique(df_config.SuccessCount)[1]

	fig = Figure(size=(1200, 520))
	ga = fig[1, 1] = GridLayout()

	ax_high = Axis(
		ga[1, 1],
		xlabel="Percent of Main Loop Time",
		yticks=([1], ["High-level"]),
		title="High-level rollup"
	)

	ax_low = Axis(
		ga[2, 1],
		xlabel="Percent of Main Loop Time",
		yticks=([1], ["Low-level"]),
		title="Kernel rollup"
	)

	for ax in (ax_high, ax_low)
		ylims!(ax, 0.5, 1.5)
		xlims!(ax, 0, 100)
		ax.yticklabelsize = 14
		ax.xticklabelsize = 12
	end

	high_df = @rsubset(df_config, :GroupType == ^(:high))
	low_df = @rsubset(df_config, :GroupType == ^(:low))

	function prep_bar_data(sub::DataFrame)
		labels = String.(sub.Label)
		values = Float64.(sub.Percent)
		
		# Normalize values so their sum is exactly 100%
		total = sum(values)
		if total > 0.0
			values = (values ./ total) .* 100.0
		end

		other_mask = labels .== "Other"
		order_main = sortperm(values[.!other_mask], rev=true)
		labels_main = labels[.!other_mask][order_main]
		values_main = values[.!other_mask][order_main]
		
		if any(other_mask)
			labels_main = vcat(labels_main, labels[other_mask])
			values_main = vcat(values_main, values[other_mask])
		end
		
		return labels_main, values_main
	end

	labels_high, values_high = prep_bar_data(high_df)
	labels_low, values_low = prep_bar_data(low_df)

	colors_high = [color_map[label] for label in labels_high]
	colors_low  = [color_map[label] for label in labels_low]

	plot_stacked_bar!(ax_high, labels_high, values_high; colors=colors_high)
	plot_stacked_bar!(ax_low, labels_low, values_low; colors=colors_low)

	Legend(ga[1, 2], ax_high, "High-level labels")
	Legend(ga[2, 2], ax_low, "Kernel labels")

	fig[0, :] = Label(
		fig,
		"Timing Breakdown -- $scenario | $sampler | n_samples=$n_samples | r=$search_radius | steer=$steer_threshold | runs=$run_count | success=$success_count",
		fontsize=18,
		tellwidth=false
	)

	return fig, config_id
end

function main(save=false)
	results_path = datadir("benchmarks", "benchmark7_timing_breakdown.jld2")
	if !isfile(results_path)
		@error "Results file not found. Please run benchmark7_timing_breakdown.jl first."
		return
	end

	data = wload(results_path)
	df = data["results_df"]

	# --- NEW: Create a global color mapping for all unique labels ---
	all_labels = unique(df.Label)
	palette = distinguishable_colors(length(all_labels))
	color_map = Dict{String, Any}(zip(all_labels, palette))
	
	# Override "Other" with a neutral color if it exists
	if haskey(color_map, "Other")
		color_map["Other"] = colorant"darkgray"
	end
	# -----------------------------------------------------------------

	set_theme!(theme_latexfonts(), fontsize=16)

	configs = unique(df.ConfigID)
	for cfg in configs
		df_config = @rsubset(df, :ConfigID == cfg)
		
		# Pass the color_map to the plotting function
		fig, config_id = timing_breakdown_plot(df_config, color_map)

		if save
			# Note: CairoMakieMakie looks like a typo, should be CairoMakie
			CairoMakie.activate!() 
			output_name = "analysis_b7_timing_$(config_id).pdf"
			save(plotsdir(output_name), fig)
			@info "Saved plots/$output_name"
		else
			GLMakie.activate!()
			display(GLMakie.Screen(),fig)
		end
	end
end
main()
