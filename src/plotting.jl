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

export plot_solution, plot_scenario!, calculate_figure_size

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

"""
    calculate_figure_size(problem; base_res=800, padding=(350, 250)) -> Tuple{Int, Int}

Calculates figure size based on workspace aspect ratio, adding generous padding
for titles, labels, and colorbars. The padding has been increased to prevent cropping.
"""
function calculate_figure_size(problem::PlanningProblem; base_res=800, padding=(350, 250))
    ws = problem.workspace
    ws_width = ws.hi[1] - ws.lo[1]
    ws_height = ws.hi[2] - ws.lo[2]

    axis_width, axis_height = if ws_width >= ws_height
        w = base_res
        h = round(Int, base_res * (ws_height / ws_width))
        (w, h)
    else
        h = base_res
        w = round(Int, base_res * (ws_width / ws_height))
        (w, h)
    end
    
    return (axis_width + padding[1], axis_height + padding[2])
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
    radii = sqrt.(2 * vals)
    el_points = [Point2f(radii[1] * cos(t), radii[2] * sin(t)) for t in range(0, 2pi, length = 100)]
    rot = SMatrix{2, 2}(cos(theta), -sin(theta), sin(theta), cos(theta))
    rotated_points = [rot * p for p in el_points]

    poly!(ax, [p + obs.mean for p in rotated_points], color = (:lightsalmon, 0.3), strokecolor = :black, strokewidth = 0.5)

    # 2. Plot the nominal shape (the ball) with a standard color
    poly!(ax, Ball(obs.mean, obs.radius), color = (:mediumblue, 0.6), strokecolor = :black, strokewidth = 1.5)
    return scatter!(ax, obs.mean, color = :lightsalmon, marker = :circle, markersize = 10, strokewidth = 1, strokecolor = :black)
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
    el_points = [Point2f(radii[1] * cos(t), radii[2] * sin(t)) for t in range(0, 2pi, length = 100)]
    rot = SMatrix{2, 2}(cos(theta), -sin(theta), sin(theta), cos(theta))
    rotated_points = [rot * p for p in el_points]

    poly!(ax, [p + obs.mean for p in rotated_points], color = (:lightsalmon, 0.3))

    # 2. Plot the nominal shape, colored by severity
    # Normalize severity to [0, 1] to map to the colormap
    norm_sev = (obs.severity - sev_lims[1]) / (sev_lims[2] - sev_lims[1] + 1.0e-6)
    # Use get() with the colormap OBJECT, not the symbol.
    nominal_ball_color = get(sev_cmap_object, norm_sev)

    poly!(ax, Ball(obs.mean, obs.radius), color = (nominal_ball_color, 0.6), strokecolor = :black, strokewidth = 1.5)
    return scatter!(ax, obs.mean, color = :lightsalmon, marker = :circle, markersize = 10, strokewidth = 1, strokecolor = :black)
end

# --- Scenario Plotting Helper ---

"""
    plot_scenario!(ax, problem)

Plots the fundamental elements of a planning problem onto a given Makie axis.
This includes the workspace boundaries, all deterministic and uncertain obstacles,
and the start and goal regions.
"""
function plot_scenario!(ax, problem::PlanningProblem)
    cost_func = problem.bvp.cost
    is_risk_variant = cost_func isa RDRisk

    # --- Plot Deterministic Obstacles ---
    deterministic_checker = problem.checker isa ChanceConstraintChecker ? problem.checker.deterministic_checker : problem.checker
    lines!(ax, problem.workspace, color = :black, linewidth = 3)
    for obs in deterministic_checker.boxes
        poly!(ax, obs, color = :black, strokecolor = :black, strokewidth = 1)
    end
    for obs in deterministic_checker.balls
        poly!(ax, obs, color = :black, strokecolor = :black, strokewidth = 1)
    end

    uncertain_obstacles = if problem.checker isa ChanceConstraintChecker
        problem.checker.uncertain_obstacles
    elseif cost_func isa RiskCosts
        cost_func.obstacles
    else
        []
    end

    if !isempty(uncertain_obstacles)
        if is_risk_variant
            severities = [obs.severity for obs in uncertain_obstacles]
            sev_lims = isempty(severities) ? (0.0, 1.0) : (minimum(severities), maximum(severities))
            sev_cmap_object = reverse(colorschemes[:RdYlGn])

            for obs in uncertain_obstacles
                _plot_uncertain_obstacle!(ax, obs, cost_func, sev_cmap_object, sev_lims)
            end
        else
            for obs in uncertain_obstacles
                _plot_uncertain_obstacle!(ax, obs, cost_func)
            end
        end
    end

    scatter!(ax, problem.start, marker = :diamond, color = :maroon2, markersize = 15, strokecolor = :black, strokewidth = 2)
    poly!(ax, problem.goal.region, color = (:green, 0.3))
    return scatter!(ax, problem.goal.region.c, marker = :star5, color = :lightgreen, markersize = 25, strokecolor = :black, strokewidth = 2)
end


# --- Main Plotting Function ---

"""
    plot_solution(...)

Main plotting function, refactored for robust layout management.
"""
function plot_solution(
        problem::PlanningProblem,
        solution::PlannerSolution;
        show_graph = true,
        show_solution = true,
        show_unc = true,
        show_bound = true,
        show_scenario = true,
        solution_color = :crimson,
        figure = nothing,
        axis = nothing
    )
    return with_theme(theme_latexfonts(), fontsize = 22) do
        fig, ax = if isnothing(figure)
            fig_size = calculate_figure_size(problem)
            f = Figure(size = fig_size)
            # Create axis in the top-left cell, which will be used by all layouts.
            a = Axis(f[1, 1], aspect = DataAspect(), xgridvisible = false, ygridvisible = false)
            (f, a)
        else
            (figure, axis)
        end

        if show_scenario
            plot_scenario!(ax, problem)
        end

        graph_plot_object = nothing
        if show_graph && !isempty(solution.states)
            colormap = _get_colormap_for_cost(problem.bvp.cost)
            graph_plot_object = plot_graph!(ax, solution, colormap)
            points_for_scatter = [Point2f(s) for s in solution.states]
            scatter!(ax, points_for_scatter, markersize = 3, color = (:gray, 0.5))
        end

        if is_successful(solution) && show_solution
            lines!(ax, solution.path, color = solution_color, linewidth = 4)
        end

        if show_bound
            scatter!(ax, problem.start, marker = :diamond, color = :maroon2, markersize = 15, strokecolor = :black, strokewidth = 2)
            poly!(ax, problem.goal.region, color = (:green, 0.3))
            scatter!(ax, problem.goal.region.c, marker = :star5, color = :lightgreen, markersize = 25, strokecolor = :black, strokewidth = 2)
        end

        # ###################################################################### #
        # ### START OF MODIFIED LAYOUT BLOCK ###
        # This logic only applies when we are creating a new figure from scratch.
        if isnothing(figure)
            cost_func = problem.bvp.cost
            is_risk_variant = cost_func isa RDRisk

            # --- CASE 1: RDRisk variant (special layout) ---
            if is_risk_variant && show_unc && !isempty(cost_func.obstacles)
                # --- Severity Colorbar (Bottom) ---
                severities = [obs.severity for obs in cost_func.obstacles]
                sev_lims = isempty(severities) ? (0.0, 1.0) : (minimum(severities), maximum(severities))
                sev_cmap_object = reverse(colorschemes[:RdYlGn])
                
                Colorbar(fig[2, 1], label="Severity", colormap=sev_cmap_object, limits=sev_lims, 
                         vertical=false, flipaxis=false, # Makes it horizontal
                         height=20, tellwidth=false)

                # --- Risk (Cost) Colorbar (Right, Spanning) ---
                if !isnothing(graph_plot_object)
                    Colorbar(fig[1:2, 2], graph_plot_object, label="Risk", width=30)
                end
                
                # Adjust spacing for this specific layout
                rowgap!(fig.layout, 1, 15)
                colgap!(fig.layout, 1, 15)

            # --- CASE 2: All other variants (standard layout) ---
            else
                if !isnothing(graph_plot_object)
                    cost_label = if cost_func isa RDProb
                        "Probability"
                    elseif cost_func isa RDProbHybrid
                        "Hybrid cost λ=$(round(cost_func.λ; sigdigits = 2))"
                    else
                        "Path Length"
                    end
                    
                    # Simple horizontal layout: Axis on left, Colorbar on right
                    Colorbar(fig[1, 2], graph_plot_object, label=cost_label, width=30)
                    colgap!(fig.layout, 1, 15)
                end
            end
        end
        # ### END OF MODIFIED LAYOUT BLOCK ###
        # ###################################################################### #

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

    return linesegments!(
        ax, edge_points, color = edge_costs,
        colormap = colormap,
        colorrange = (0, max_cost),
        linewidth = 1.5
    )
end

# --- Makie Plotting Recipes ---
Makie.convert_arguments(P::Type{<:Makie.Lines}, b::AxisAlignedBox{2}) = (Point2f[(b.lo[1], b.lo[2]), (b.hi[1], b.lo[2]), (b.hi[1], b.hi[2]), (b.lo[1], b.hi[2]), (b.lo[1], b.lo[2])],)
Makie.convert_arguments(P::Type{<:Makie.Poly}, b::Ball{2}) = ([Point2f(b.c[1] + b.r * cos(t), b.c[2] + b.r * sin(t)) for t in range(0, 2pi, length = 100)],)
Makie.convert_arguments(P::Type{<:Makie.Poly}, b::AxisAlignedBox{2}) = (Makie.Rect(b.lo..., (b.hi - b.lo)...),)

end