using DrWatson
@quickactivate "RiskPlanning"

using CairoMakie
using LaTeXStrings

"""
    plot_table3_hybrid_dual_axis()

Recreates a plot from the values shown in Table 3 (Hybrid RD-RRT* vs lambda).

Data source: values manually transcribed from the provided table image.
"""
function plot_table3_hybrid_dual_axis()
    # x-axis as log10(lambda)
    log10_lambda = [-4.0, -3.6, -3.1, -2.7, -2.2, -1.8, -1.3, -0.9, -0.4, 0.0]

    # First 3 rows interpreted as probabilities in percent
    # Eq. (28) values are listed as probabilities in [0, 1], converted to [%].
    eq28_pct = 100.0 .* [0.346, 0.346, 0.347, 0.348, 0.355, 0.403, 0.425, 0.586, 0.673, 0.830]
    h2_pct = [34.39, 34.32, 34.32, 34.43, 34.96, 37.71, 39.12, 49.14, 53.96, 61.40]
    h3_pct = [34.32, 34.32, 34.35, 34.41, 34.92, 37.65, 39.21, 48.97, 53.89, 61.37]

    # Fourth row on right y-axis
    path_length = [21.01, 20.62, 20.09, 19.36, 17.96, 13.06, 12.30, 9.75, 9.36, 9.02]

    prob_c1 = RGBf(0.10, 0.35, 0.75)
    prob_c2 = RGBf(0.20, 0.50, 0.90)
    prob_c3 = RGBf(0.00, 0.65, 0.75)
    len_c = RGBf(0.90, 0.45, 0.10)

    set_theme!(theme_latexfonts(), fontsize=40)

    fig = Figure(size=(1200, 700))
    ax_prob = Axis(
        fig[1, 1],
        xlabel=L"\log_{10}(\lambda)",
        ylabel="Collision probability (%)",
        yticklabelcolor=prob_c1,
        ylabelcolor=prob_c1,
        ytickcolor=prob_c1,
        xticks=log10_lambda
    )

    p_eq = lines!(ax_prob, log10_lambda, eq28_pct, color=prob_c1, linewidth=4, label="Eq. (28) [%]")
    scatter!(ax_prob, log10_lambda, eq28_pct, color=prob_c1, markersize=14)

    p_h2 = lines!(ax_prob, log10_lambda, h2_pct, color=prob_c2, linewidth=4, linestyle=:dash, label="H2 [%]")
    scatter!(ax_prob, log10_lambda, h2_pct, color=prob_c2, markersize=14)

    p_h3 = lines!(ax_prob, log10_lambda, h3_pct, color=prob_c3, linewidth=4, linestyle=:dot, label="H3 [%]")
    scatter!(ax_prob, log10_lambda, h3_pct, color=prob_c3, markersize=14)

    ax_len = Axis(
        fig[1, 1],
        ylabel="Path length",
        yaxisposition=:right,
        yticklabelcolor=len_c,
        ylabelcolor=len_c,
        ytickcolor=len_c,
        xticksvisible=false,
        xticklabelsvisible=false,
        xlabelvisible=false,
        xgridvisible=false,
        xminorgridvisible=false,
        backgroundcolor=:transparent
    )

    p_len = lines!(ax_len, log10_lambda, path_length, color=len_c, linewidth=4, label="Length")
    scatter!(ax_len, log10_lambda, path_length, color=len_c, marker=:rect, markersize=13)

    hidespines!(ax_len, :l, :b, :t)

    Legend(
        fig[2, 1],
        [p_eq, p_h2, p_h3, p_len],
        ["Eq. (28) [%]", "H2 [%]", "H3 [%]", "Length"],
        orientation=:horizontal,
        framevisible=true
    )

    output = plotsdir("analysis_table3_hybrid_dual_axis.pdf")
    save(output, fig)
    @info "Saved $output"
    return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
	plot_table3_hybrid_dual_axis()
end
