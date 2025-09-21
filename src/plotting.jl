module Plotting

using ..PlanningCore
using ..Geometry
using ..RiskCostsDefinitions
using ..CollisionChecking
using ..SolutionUtils
using ..Dynamics
using GLMakie
using ColorSchemes
using StaticArrays
using LinearAlgebra
using Graphs

export plot_solution

"""
Selects a visually distinct colormap based on the cost function type.
"""
function _get_colormap_for_cost(cost_func::CostFunctional)
    if cost_func isa RDProb
        return :dense
    elseif cost_func isa RDRisk
        return :dense
    elseif cost_func isa RDProbHybrid
        return :dense
    elseif cost_func isa EuclideanLength
        return :plasma
    else
        return :turbo # A reasonable default
    end
end


# --- Specialized Plotting Helpers via Multiple Dispatch ---

"""
Plots an uncertain obstacle for the generic (non-RDRisk) case.
"""
function _plot_uncertain_obstacle!(ax, obs::UncertainObstacle, cost_func::CostFunctional)
    # 1. Plot the 2-sigma covariance ellipse (the uncertainty region)
    vals, vecs = eigen(obs.covariance)
    vals = max.(vals, 0.0)
    theta = atan(vecs[2, 1], vecs[1, 1])
    radii = sqrt.(2*vals)
    el_points = [Point2f(radii[1]*cos(t), radii[2]*sin(t)) for t in range(0, 2pi, length=100)]
    rot = SMatrix{2,2}(cos(theta), -sin(theta), sin(theta), cos(theta))
    rotated_points = [rot * p for p in el_points]
    
    poly!(ax, [p + obs.mean for p in rotated_points], color=(:lightsalmon, 0.3), strokecolor=:black, strokewidth=0.5)

    # 2. Plot the nominal shape (the ball) with a standard color
    poly!(ax, Ball(obs.mean, obs.radius), color=(:mediumblue, 0.6), strokecolor=:black, strokewidth=1.5)
    scatter!(ax, obs.mean, color=:lightsalmon, marker=:circle, markersize=10, strokewidth=1, strokecolor=:black)
end


"""
Plots an uncertain obstacle for the RDRisk variant, coloring it by severity.
"""
function _plot_uncertain_obstacle!(ax, obs::UncertainObstacle, cost_func::RDRisk, sev_cmap_object, sev_lims)
    # 1. Plot the 2-sigma covariance ellipse (same as above)
    vals, vecs = eigen(obs.covariance)
    vals = max.(vals, 0.0)
    theta = atan(vecs[2, 1], vecs[1, 1])
    radii = 2 .* sqrt.(vals)
    el_points = [Point2f(radii[1]*cos(t), radii[2]*sin(t)) for t in range(0, 2pi, length=100)]
    rot = SMatrix{2,2}(cos(theta), -sin(theta), sin(theta), cos(theta))
    rotated_points = [rot * p for p in el_points]
    
    poly!(ax, [p + obs.mean for p in rotated_points], color=(:lightsalmon, 0.3))
    
    # 2. Plot the nominal shape, colored by severity
    # Normalize severity to [0, 1] to map to the colormap
    norm_sev = (obs.severity - sev_lims[1]) / (sev_lims[2] - sev_lims[1] + 1e-6)
    # Use get() with the colormap OBJECT, not the symbol. This is the fix.
    nominal_ball_color = get(sev_cmap_object, norm_sev)
    
    poly!(ax, Ball(obs.mean, obs.radius), color=(nominal_ball_color,0.6), strokecolor=:black, strokewidth=1.5)
    scatter!(ax, obs.mean, color=:lightsalmon, marker=:circle, markersize=10, strokewidth=1, strokecolor=:black)
end


# --- Main Plotting Function ---

"""
    plot_solution(...)

Creates a comprehensive, publication-quality visualization of the planning problem and its solution.
"""
function plot_solution(
    problem::PlanningProblem,
    solution::PlannerSolution;
    show_graph=true,
    figure_size=(1200, 900)
)

    with_theme(theme_latexfonts(), fontsize = 20) do
        fig = Figure()
        
        cost_func = problem.bvp.cost
        has_risk_cost = cost_func isa RiskCosts
        is_risk_variant = cost_func isa RDRisk

        ax = Axis(fig[1, 2], aspect=DataAspect())
        ax.xgridvisible = false
        ax.ygridvisible = false

        lines!(ax, problem.workspace, color=:black, linewidth=3)
        for obs in problem.checker.boxes # More specific loop
            poly!(ax, obs, color=:black, strokecolor=:black, strokewidth=1)
        end
        for obs in problem.checker.balls # More specific loop
            poly!(ax, obs, color=:black, strokecolor=:black, strokewidth=1)
        end

        graph_plot_object = nothing
        if show_graph && !isempty(solution.states)
            colormap = _get_colormap_for_cost(cost_func)
            graph_plot_object = plot_graph!(ax, solution, colormap)
            points_for_scatter = [Point2f(s) for s in solution.states]
            scatter!(ax, points_for_scatter, markersize=3, color=(:gray, 0.5))
        end

        # --- Plot Uncertain Obstacles with Advanced Styling ---
        if has_risk_cost && !isempty(cost_func.obstacles)
            if is_risk_variant
                severities = [obs.severity for obs in cost_func.obstacles]
                sev_lims = isempty(severities) ? (0.0, 1.0) : (minimum(severities), maximum(severities))
                
                # Get the reversed RdYlGn colormap object
                sev_cmap_object = reverse(colorschemes[:RdYlGn])
                
                Colorbar(fig[1, 1], label="Severity", colormap=sev_cmap_object, limits=sev_lims,
                        vertical=true, flipaxis=false, tellheight=false, width=40, ticks = WilkinsonTicks(10)) # Added width
                
                for obs in cost_func.obstacles
                    _plot_uncertain_obstacle!(ax, obs, cost_func, sev_cmap_object, sev_lims)
                end
            else
                for obs in cost_func.obstacles
                    _plot_uncertain_obstacle!(ax, obs, cost_func)
                end
            end
        end

        if is_successful(solution)
            lines!(ax, solution.path, color=:crimson, linewidth=4)
        end
        
        scatter!(ax, problem.start, marker=:diamond, color=:maroon2, markersize=15, strokecolor=:black, strokewidth=2)
        poly!(ax, problem.goal.region, color=(:green, 0.3))
        scatter!(ax, problem.goal.region.c, marker=:star5, color=:lightgreen, markersize=25, strokecolor=:black, strokewidth=2)

        if !isnothing(graph_plot_object)
            cost_label = if cost_func isa RDRisk
                "Risk"
            elseif cost_func isa RDProb
                "Probability"
            elseif cost_func isa RDProbHybrid
                "Hybrid cost λ=$(round(cost_func.λ; sigdigits = 2))"
            else
                "Length"
            end
            Colorbar(fig[1, 3], graph_plot_object, label=cost_label, width=40, ticks = WilkinsonTicks(10), tellheight = false)
        end

        colgap!(fig.layout, 5)
        colsize!(fig.layout, 1, Relative(0.05))
        colsize!(fig.layout, 3, Relative(0.08))

        return fig
    end
end


# --- Graph Plotting Helper ---
function plot_graph!(ax, sol::PlannerSolution, colormap)
    costs = sol.costs_to_come
    finite_costs = filter(isfinite, costs)
    max_cost = isempty(finite_costs) ? 1.0 : maximum(finite_costs)
    
    edge_points = Point2f[]
    edge_costs = Float64[]

    if !isempty(edges(sol.graph))
        for edge in edges(sol.graph)
            u, v = src(edge), dst(edge)
            if 1 <= u <= length(sol.states) && 1 <= v <= length(sol.states)
                push!(edge_points, sol.states[u])
                push!(edge_points, sol.states[v])
                push!(edge_costs, costs[v])
            end
        end
    end
    
    return linesegments!(ax, edge_points, color=edge_costs,
                         colormap=colormap,
                         colorrange=(0, max_cost),
                         linewidth=1.5)
end

# --- Makie Plotting Recipes ---
Makie.convert_arguments(P::Type{<:Makie.Lines}, b::AxisAlignedBox{2}) = (Point2f[(b.lo[1], b.lo[2]), (b.hi[1], b.lo[2]), (b.hi[1], b.hi[2]), (b.lo[1], b.hi[2]), (b.lo[1], b.lo[2])],)
Makie.convert_arguments(P::Type{<:Makie.Poly}, b::Ball{2}) = ([Point2f(b.c[1] + b.r * cos(t), b.c[2] + b.r * sin(t)) for t in range(0, 2pi, length=100)],)
Makie.convert_arguments(P::Type{<:Makie.Poly}, b::AxisAlignedBox{2}) = (Makie.Rect(b.lo..., (b.hi - b.lo)...),)

end