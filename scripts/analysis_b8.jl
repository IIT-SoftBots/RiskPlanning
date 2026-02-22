using DrWatson
@quickactivate "RiskPlanning"

using DataFrames, DataFramesMeta
using JLD2
using CairoMakie
using Statistics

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
    set_theme!(theme_latexfonts(), fontsize=20)
    fig = Figure(size=(1000, 700))
    
    ax_prob = Axis(fig[1, 1], 
        title="Approximation Accuracy vs. Decomposition Radius", 
        xlabel="Decomposition Ball Radius (m)", 
        ylabel="Collision Probability / Risk",
        xreversed=true # Finer decomposition moves right
    )
    
    # 1. Plot Independent MC (The worst-case assumption)
    lines!(ax_prob, df_agg.BallRadius, df_agg.MeanIndepH2, color=:mediumpurple, linewidth=3, linestyle=:dashdot, label="Independent MC (H2)")
    scatter!(ax_prob, df_agg.BallRadius, df_agg.MeanIndepH2, color=:mediumpurple, marker=:diamond, markersize=12)

    lines!(ax_prob, df_agg.BallRadius, df_agg.MeanIndepH3, color=:darkorange, linewidth=3, linestyle=:dashdot, label="Independent MC (H3)")
    scatter!(ax_prob, df_agg.BallRadius, df_agg.MeanIndepH3, color=:darkorange, marker=:diamond, markersize=12)

    # 2. Plot True Rigid Body / Composite MC (The Ground Truth)
    lines!(ax_prob, df_agg.BallRadius, df_agg.MeanCompH2, color=:dodgerblue, linewidth=3, linestyle=:dash, label="True Rigid Body MC (H2)")
    scatter!(ax_prob, df_agg.BallRadius, df_agg.MeanCompH2, color=:dodgerblue, marker=:rect, markersize=12)
    
    lines!(ax_prob, df_agg.BallRadius, df_agg.MeanCompH3, color=:forestgreen, linewidth=3, linestyle=:dot, label="True Rigid Body MC (H3)")
    scatter!(ax_prob, df_agg.BallRadius, df_agg.MeanCompH3, color=:forestgreen, marker=:utriangle, markersize=12)

    # 3. Plot RD Approximation (Our analytical estimate)
    band!(ax_prob, df_agg.BallRadius, max.(0, df_agg.MeanRD .- df_agg.StdRD), df_agg.MeanRD .+ df_agg.StdRD, color=(:crimson, 0.15))
    lines!(ax_prob, df_agg.BallRadius, df_agg.MeanRD, color=:crimson, linewidth=4, label="RD Approx (Analytical)")
    scatter!(ax_prob, df_agg.BallRadius, df_agg.MeanRD, color=:crimson, markersize=14)

    # Move legend outside the plot area to keep it clean
    Legend(fig[1, 2], ax_prob, "Evaluation Method", framevisible=false)

    # Save and display
    save(plotsdir("analysis_b8_lshape_radius.pdf"), fig)
    display(fig)
end

analyze_lshape_radius()