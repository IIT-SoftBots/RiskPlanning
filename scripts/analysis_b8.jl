using DrWatson
@quickactivate "RiskPlanning"

using DataFrames, DataFramesMeta
using JLD2
using CairoMakie
using Statistics
using Infiltrator

function analyze_lshape_radius()
    # --- 1. Load Data ---
    results_path = datadir("benchmarks", "benchmark8_lshape_radius.jld2")
    if !isfile(results_path)
        @error "Results file not found. Run benchmark8_lshape_radius.jl first."
        return
    end
    df = wload(results_path)["results"]
    
    # Filter only successful runs
    df_success = @rsubset(df, :Status == ^(:success) || :Status == ^(:success_recovered))

    # --- 2. Aggregate Data ---
    df_agg = @chain df_success begin
        @groupby(:BallRadius)
        @combine(
            MeanRD = mean(:RD_Approx),
            StdRD = std(:RD_Approx),
            
            MeanCompH2 = mean(:Comp_MC_H2),
            MeanCompH3 = mean(:Comp_MC_H3),
            
            MeanIndepH2 = mean(:Indep_MC_H2),
            MeanIndepH3 = mean(:Indep_MC_H3)
        )
        @orderby(:BallRadius)
    end

    # --- 3. Plotting ---
    set_theme!(theme_latexfonts(), fontsize=38)
    fig = Figure(size=(1000, 700))
    
    ax_prob = Axis(fig[1, 1], 
        xlabel="Decomposition Ball Radius (m)", 
        ylabel="Collision Probability",
        yscale= log10
    )
    
    ball = df_agg.BallRadius[2:end]
    meanH2 = df_agg.MeanIndepH2[2:end]
    meanH3 = df_agg.MeanIndepH3[2:end]
    meanH2rigid = df_agg.MeanCompH2[2:end]
    meanH3rigid = df_agg.MeanCompH3[2:end]
    meanRD = df_agg.MeanRD[2:end]


    lines!(ax_prob, ball, meanH2, color=:mediumpurple, linewidth=3, linestyle=:dashdot, label="Independent MC (H2)")
    scatter!(ax_prob, ball, meanH2, color=:mediumpurple, marker=:diamond, markersize=12)

    lines!(ax_prob, ball, meanH3, color=:darkorange, linewidth=3, linestyle=:dashdot, label="Independent MC (H3)")
    scatter!(ax_prob, ball, meanH3, color=:darkorange, marker=:diamond, markersize=12)

    # 2. Plot True Rigid Body / Composite MC (The Ground Truth)
    lines!(ax_prob, ball, meanH2rigid, color=:dodgerblue, linewidth=3, linestyle=:dash, label="Rigid Body MC (H2)")
    scatter!(ax_prob, ball, meanH2rigid, color=:dodgerblue, marker=:rect, markersize=12)
    
    lines!(ax_prob, ball, meanH3rigid, color=:forestgreen, linewidth=3, linestyle=:dash, label="Rigid Body MC (H3)")
    scatter!(ax_prob, ball, meanH3rigid, color=:forestgreen, marker=:utriangle, markersize=12)

    # 3. Plot RD Approximation (Our analytical estimate)
    lines!(ax_prob, ball, meanRD, color=:crimson, linewidth=4, label="RD Approx")
    scatter!(ax_prob, ball, meanRD, color=:crimson, markersize=14)
    #@infiltrate

    # Move legend outside the plot area to keep it clean
    Legend(fig[2, 1], ax_prob, "Evaluation Method", orientation = :horizontal, nbanks = 3)

    # Save and display
    save(plotsdir("analysis_b8_lshape_radius.pdf"), fig)
    display(fig)
end

##

analyze_lshape_radius()