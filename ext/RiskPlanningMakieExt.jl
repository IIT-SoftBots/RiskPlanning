module RiskPlanningMakieExt

using RiskPlanning.PlanningCore
using RiskPlanning.Geometry
using RiskPlanning.RiskCostsDefinitions
using RiskPlanning.RiskCostsDefinitions: uncertain_obstacles
using RiskPlanning.CollisionChecking
using RiskPlanning.SolutionUtils
using RiskPlanning.Dynamics
using RiskPlanning.Geometry: rounded, support, reach
using RiskPlanning.ErrorModels
using RiskPlanning.Scenes: Scenes, Obstacle, nominal_position # Makie has a Scene too
using RiskPlanning.MonteCarlo
using RiskPlanning.SceneTimelines
using RiskPlanning.SceneProblems
using RiskPlanning.SceneProblems: plan_arguments
using Random: Xoshiro
using Statistics: quantile
using Makie
using ColorSchemes
using StaticArrays
using LinearAlgebra
using Colors
using GeometryBasics
using RiskPlanning.Geometry: dimension

import RiskPlanning.Plotting: plot_solution, plot_scenario!, calculate_figure_size, plot_plan, play_plan, record_plan, play_solution, record_solution

_get_colormap_for_cost(::CostFunctional) = :turbo
_get_colormap_for_cost(::Union{RDProb,RDRisk,RDProbHybrid}) = :dense
_get_colormap_for_cost(::EuclideanLength) = :plasma

_cost_label(::CostFunctional) = "Path Length"
_cost_label(::RDProb) = "Probability"
_cost_label(cost::RDProbHybrid) = "Hybrid cost λ=$(round(cost.λ; sigdigits = 2))"

_uncertainty_color(::AbstractDistributionContext) = (:lightsalmon, 0.3)
_uncertainty_color(::CauchyContext) = (:lightskyblue, 0.3)

_deterministic_checker(checker) = checker
_deterministic_checker(checker::ChanceConstraintChecker) = checker.deterministic_checker

_plot_obstacles(checker, cost) = uncertain_obstacles(cost)
_plot_obstacles(checker::ChanceConstraintChecker, cost) = checker.uncertain_obstacles

pointinaxes(ax::Axis) = Point2f[]
pointinaxes(ax::Axis, s) = Point2f(s)

pointinaxes(ax::Axis3) = Point3f[]
pointinaxes(ax::Axis3, s) = Point3f(s)

# --- Specialized Plotting Helpers via Multiple Dispatch ---

"""
Shared helper to calculate 2-sigma uncertainty geometry parameters from covariance.
Returns (radii, rotation_matrix).
"""
function _get_uncertainty_params(covariance)
    vals, vecs = eigen(covariance)
    vals = max.(vals, 0.0) # Ensure non-negative
    radii = 2 .* sqrt.(vals) # 2-sigma confidence interval
    return radii, vecs
end

"""
Internal implementation for 2D rendering (Axis).
Draws an uncertainty ellipse and a nominal circle.
"""
function _render_uncertain_obstacle!(ax::Axis, obs::UncertainObstacle, nominal_color, unc_color)
    # 1. Calculate geometry
    radii, vecs = _get_uncertainty_params(get_shape_matrix(obs))

    # 2. Generate Ellipse Points
    theta_rot = atan(vecs[2, 1], vecs[1, 1])
    el_points = [Point2f(radii[1] * cos(t), radii[2] * sin(t)) for t in range(0, 2pi, length = 100)]
    rot = SMatrix{2, 2}(cos(theta_rot), -sin(theta_rot), sin(theta_rot), cos(theta_rot))
    rotated_points = [rot * p for p in el_points]

    # 3. Plot Uncertainty
    poly!(ax, [p + Point2f(obs.mean) for p in rotated_points], color = unc_color, strokecolor = :black, strokewidth = 0.5)

    # 4. Plot Nominal
    # Note: Assumes nominal shape is a Ball. If it's 3D projected to 2D, we take the 2D cross section.
    poly!(ax, Ball(obs.mean, obs.radius), color = nominal_color, strokecolor = :black, strokewidth = 1.5)
    scatter!(ax, obs.mean, color = :lightsalmon, marker = :circle, markersize = 10, strokewidth = 1, strokecolor = :black)
end

"""
Internal implementation for 3D rendering (Axis3).
Draws an uncertainty ellipsoid and a nominal sphere.
"""
function _render_uncertain_obstacle!(ax::Axis3, obs::UncertainObstacle, nominal_color, unc_color)
    # 1. Calculate geometry params
    radii, vecs = _get_uncertainty_params(get_shape_matrix(obs))

    # 2. Create the Ellipsoid Mesh Manually
    # We start with a high-resolution sphere
    ref_sphere = Sphere(Point3f(0), 1)
    # Increase tessellation for a smoother ellipsoid looks (default is somewhat coarse)
    ref_mesh = normal_mesh(ref_sphere)

    # We compute the linear transform matrix: T = Rotation * Scale
    # T = V * diag(radii)
    T = vecs * Diagonal(radii)

    # Transform every vertex of the reference sphere
    # x_new = mean + T * x_old
    new_vertices = map(coordinates(ref_mesh)) do p
        # Convert Point3f to SVector for matrix multiplication
        v = SVector(p[1], p[2], p[3])
        transformed_v = obs.mean + T * v
        Point3f(transformed_v)
    end

    # Reconstruct the mesh with new vertices and original faces
    # wrapping in normal_mesh() recalculates normals for the new ellipsoid shape
    ellipsoid_mesh = normal_mesh(GeometryBasics.Mesh(new_vertices, faces(ref_mesh)))

    # 3. Plot Uncertainty
    mesh!(ax, ellipsoid_mesh, color = unc_color, transparency = true)

    # 4. Plot Nominal
    mesh!(ax, Sphere(Point3f(obs.mean), obs.radius), color = nominal_color)
    scatter!(ax, Point3f(obs.mean), color = :lightsalmon, marker = :circle, markersize = 10)
end

"""
Public entry point: Plots an uncertain obstacle for the generic (non-RDRisk) case.
Delegates to internal renderer with standard colors.
"""
function plot_uncertain_obstacle!(ax, obs::UncertainObstacle, cost_func::CostFunctional)
    nominal_color = (:mediumblue, 0.6)
    uncertainty_color = _uncertainty_color(obs.context)
    _render_uncertain_obstacle!(ax, obs, nominal_color, uncertainty_color)
end

"""
Public entry point: Plots an uncertain obstacle for the RDRisk variant.
Delegates to internal renderer with severity-based colors.
"""
function plot_uncertain_obstacle!(ax, obs::UncertainObstacle, cost_func::RDRisk, sev_cmap_object, sev_lims)
    # Normalize severity to [0, 1]
    norm_sev = (obs.severity - sev_lims[1]) / (sev_lims[2] - sev_lims[1] + 1.0e-6)

    # Get color from colormap
    base_color = get(sev_cmap_object, norm_sev)
    nominal_color = (base_color, 0.6)
    uncertainty_color = _uncertainty_color(obs.context)

    _render_uncertain_obstacle!(ax, obs, nominal_color, uncertainty_color)
end

function _plot_uncertain_obstacles!(ax, obstacles, cost::CostFunctional)
    for obs in obstacles
        plot_uncertain_obstacle!(ax, obs, cost)
    end
end

function _plot_uncertain_obstacles!(ax, obstacles, cost::RDRisk)
    isempty(obstacles) && return
    severity_limits = extrema(obs -> obs.severity, obstacles)
    colormap = reverse(colorschemes[:RdYlGn])
    for obs in obstacles
        plot_uncertain_obstacle!(ax, obs, cost, colormap, severity_limits)
    end
end

_plot_goal!(ax::Axis, goal) = poly!(ax, goal, color = (:green, 0.3))
_plot_goal!(ax::Axis3, goal) = mesh!(ax, goal, color = (:green, 0.3))

_plot_deterministic_obstacle!(ax::Axis, obs) =
    poly!(ax, obs, color = :black, strokecolor = :black, strokewidth = 1)

function _plot_deterministic_obstacle!(ax::Axis3, obs)
    return mesh!(ax, obs,
        color = (:grey20, 0.8), shading = false, backlight = 0.3,
        transparency = true, diffuse = Vec3f(0.9, 0.9, 0.9),
        specular = Vec3f(0.7, 0.7, 0.7), fxaa = false, shininess = 1.0f0,
    )
end

# --- Scenario Plotting Helper ---

"""
    plot_scenario!(ax, problem)

Plots the fundamental elements of a planning problem onto a given Makie axis.
"""
function plot_scenario!(ax, problem::PlanningProblem)
    cost_func = problem.bvp.cost

    # --- Plot Deterministic Obstacles ---
    deterministic_checker = _deterministic_checker(problem.checker)

    # Dispatch plotting of bounds/obstacles based on Axis type (handled by Makie recipes generally)
    # 2D uses 'lines!' (continuous loop), 3D uses 'linesegments!' (wireframe edges).
    if dimension(problem.workspace) == 3
        linesegments!(ax, problem.workspace, color = :black, linewidth = 3)
    else
        lines!(ax, problem.workspace, color = :black, linewidth = 3)
    end

    for obs in Iterators.flatten((deterministic_checker.boxes, deterministic_checker.balls))
        _plot_deterministic_obstacle!(ax, obs)
    end

    _plot_uncertain_obstacles!(ax, _plot_obstacles(problem.checker, cost_func), cost_func)

    _plot_goal!(ax, problem.goal.region)
    return scatter!(ax, problem.goal.region.c, marker = :star5, color = :lightgreen, markersize = 25, strokecolor = :black, strokewidth = 2)
end


# --- Main Plotting Function ---

"""
    plot_solution(...)

Main plotting function.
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
        graph_edge_alpha = 0.8,
        figure = nothing,
        axis = nothing,
        fontsize=22
    )
    return with_theme(theme_latexfonts(), fontsize = fontsize) do
        fig, ax = if isnothing(figure)
            fig_size = calculate_figure_size(problem)
            f = Figure(size = fig_size)

            # Create axis based on problem dimension
            if dimension(problem.workspace) == 2
                a = Axis(f[1, 1], aspect = DataAspect(), xgridvisible = false, ygridvisible = false)
            else
                a = Axis3(f[1, 1], aspect = :data, xgridvisible = false, ygridvisible = false, zgridvisible = false)
            end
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
            graph_plot_object = plot_graph!(ax, solution, colormap, graph_edge_alpha)
            points_for_scatter = [pointinaxes(ax, s) for s in solution.states]
            scatter!(ax, points_for_scatter, markersize = 5, color = (:gray, 0.5), overdraw = true)
        end

        if is_successful(solution) && show_solution
            lines!(ax, solution.path, color = solution_color, linewidth = 6)
        end

        if show_bound
            scatter!(ax, problem.start, marker = :diamond, color = :maroon2, markersize = 15, strokecolor = :black, strokewidth = 2)
            _plot_goal!(ax, problem.goal.region)
            scatter!(ax, problem.goal.region.c, marker = :star5, color = :lightgreen, markersize = 25, strokecolor = :black, strokewidth = 2)
        end

        # This logic only applies when we are creating a new figure from scratch.
        if isnothing(figure)
            cost_func = problem.bvp.cost
            is_risk_variant = cost_func isa RDRisk

            # --- CASE 1: RDRisk variant (special layout) ---
            if is_risk_variant && show_unc && !isempty(cost_func.obstacles)
                severities = [obs.severity for obs in cost_func.obstacles]
                sev_lims = isempty(severities) ? (0.0, 1.0) : (minimum(severities), maximum(severities))
                sev_cmap_object = reverse(colorschemes[:RdYlGn])

                Colorbar(fig[2, 1], label="Severity", colormap=sev_cmap_object, limits=sev_lims,
                         vertical=false, flipaxis=false,
                         height=20, tellwidth=false)

                if !isnothing(graph_plot_object)
                    Colorbar(fig[1:2, 2], graph_plot_object, label="Risk", width=30)
                end

                rowgap!(fig.layout, 1, 15)
                colgap!(fig.layout, 1, 15)

            # --- CASE 2: All other variants (standard layout) ---
            else
                if !isnothing(graph_plot_object)

                    Colorbar(fig[1, 2], graph_plot_object, label=_cost_label(cost_func), width=30)
                    colgap!(fig.layout, 1, 15)
                end
            end
        end

        return fig
    end
end

# --- Graph Plotting Helper ---
function plot_graph!(ax, sol::PlannerSolution, colormap, edge_alpha::Float64 = 1.0)
    costs = sol.costs_to_come
    finite_costs = filter(isfinite, costs)
    max_cost = isempty(finite_costs) ? 1.0 : maximum(finite_costs)

    edge_points = pointinaxes(ax)
    edge_costs = Float64[]

    for (u, v) in tree_edges(sol.tree)
        if 1 <= u <= length(sol.states) && 1 <= v <= length(sol.states)
            push!(edge_points, sol.states[u])
            push!(edge_points, sol.states[v])
            push!(edge_costs, costs[v])
        end
    end

    # Apply alpha transparency only in 3D
    alpha_value = ax isa Axis3 ? edge_alpha : 1.0

    return linesegments!(
        ax, edge_points, color = edge_costs,
        overdraw = true,
        colormap = colormap,
        colorrange = (0, max_cost),
        linewidth = 1,
        alpha = alpha_value
    )
end

# --- Makie Plotting Recipes ---
# 2D
Makie.convert_arguments(P::Type{<:Makie.Lines}, b::AxisAlignedBox{2}) = (Point2f[(b.lo[1], b.lo[2]), (b.hi[1], b.lo[2]), (b.hi[1], b.hi[2]), (b.lo[1], b.hi[2]), (b.lo[1], b.lo[2])],)
Makie.convert_arguments(P::Type{<:Makie.Poly}, b::Ball{2}) = ([Point2f(b.c[1] + b.r * cos(t), b.c[2] + b.r * sin(t)) for t in range(0, 2pi, length = 100)],)
Makie.convert_arguments(P::Type{<:Makie.Poly}, b::AxisAlignedBox{2}) = (Makie.Rect(b.lo..., (b.hi - b.lo)...),)

# 3D
Makie.convert_arguments(P::Type{<:Makie.Mesh}, b::Ball{3}) = (normal_mesh(Sphere(Point3f(b.c), b.r)),)
Makie.convert_arguments(::Type{<:Makie.Mesh}, b::AxisAlignedBox{3}) = begin
    lo = Point3f(b.lo)                 # force Float32
    sz = Vec3f(b.hi .- b.lo)           # force Float32
    rect = GeometryBasics.Rect3f(lo, sz)
    (expand_faceviews(normal_mesh(rect)),)
end

function Makie.convert_arguments(P::Type{<:Makie.LineSegments}, b::AxisAlignedBox{3})
    lo, hi = b.lo, b.hi
    ps = Point3f[
        (lo[1], lo[2], lo[3]), (hi[1], lo[2], lo[3]), (hi[1], hi[2], lo[3]), (lo[1], hi[2], lo[3]),
        (lo[1], lo[2], hi[3]), (hi[1], lo[2], hi[3]), (hi[1], hi[2], hi[3]), (lo[1], hi[2], hi[3])
    ]
    edges = [
        ps[1], ps[2], ps[2], ps[3], ps[3], ps[4], ps[4], ps[1], # bottom
        ps[5], ps[6], ps[6], ps[7], ps[7], ps[8], ps[8], ps[5], # top
        ps[1], ps[5], ps[2], ps[6], ps[3], ps[7], ps[4], ps[8]  # sides
    ]
    (edges,)
end

# --- Scenes with moving obstacles ---
include("scene_views/drawing.jl")
include("scene_views/plan_view.jl")
include("scene_views/player.jl")
include("scene_views/solutions.jl")

end
