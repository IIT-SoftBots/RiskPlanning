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
using Colors
using Graphs
using GeometryBasics
using ..Geometry: dimension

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

pointinaxes(ax::Axis) = Point2f[]
pointinaxes(ax::Axis, s) = Point2f(s)

pointinaxes(ax::Axis3) = Point3f[]
pointinaxes(ax::Axis3, s) = Point3f(s)

"""
    calculate_figure_size(problem; base_res=800, padding=(350, 250)) -> Tuple{Int, Int}

Calculates figure size based on workspace aspect ratio, adding generous padding
for titles, labels, and colorbars.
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
    uncertainty_color = if obs.context isa CauchyContext
        (:lightskyblue, 0.3) # Blue-ish for Cauchy
    else
        (:lightsalmon, 0.3)  # Orange-ish for Gaussian (Default)
    end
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
    uncertainty_color = if obs.context isa CauchyContext
        (:lightskyblue, 0.3) # Blue-ish for Cauchy
    else
        (:lightsalmon, 0.3)  # Orange-ish for Gaussian (Default)
    end
    
    _render_uncertain_obstacle!(ax, obs, nominal_color, uncertainty_color)
end

# --- Scenario Plotting Helper ---

"""
    plot_scenario!(ax, problem)

Plots the fundamental elements of a planning problem onto a given Makie axis.
"""
function plot_scenario!(ax, problem::PlanningProblem)
    cost_func = problem.bvp.cost
    is_risk_variant = cost_func isa RDRisk

    # --- Plot Deterministic Obstacles ---
    deterministic_checker = problem.checker isa ChanceConstraintChecker ? problem.checker.deterministic_checker : problem.checker
    
    # Dispatch plotting of bounds/obstacles based on Axis type (handled by Makie recipes generally)
    # 2D uses 'lines!' (continuous loop), 3D uses 'linesegments!' (wireframe edges).
    if dimension(problem.workspace) == 3
        linesegments!(ax, problem.workspace, color = :black, linewidth = 3)
    else
        lines!(ax, problem.workspace, color = :black, linewidth = 3)
    end
    
    for obs in deterministic_checker.boxes
        if ax isa Axis3
             mesh!(ax, obs, color = (:grey20, 0.7), transparency = true,
                   shading = true,
                   specular = Vec3f(0.7), # Strong white reflection
                   shininess = 10f0       # "Plastic" look
             )
        else
             poly!(ax, obs, color = :black, strokecolor = :black, strokewidth = 1)
        end
    end

    # 3. Plot Obstacles (Balls)
    for obs in deterministic_checker.balls
        if ax isa Axis3
            # Same treatment for balls
            mesh!(ax, obs, color = (:grey20, 0.7), transparency = true, 
                  shading = true,
                  specular = Vec3f(0.7), 
                  shininess = 10f0
            )
            # Wireframe on spheres can look messy, maybe skip it or make it very transparent
            # wireframe!(ax, obs, color = (:black, 0.3), linewidth = 0.5, transparency=true)
        else
            poly!(ax, obs, color = :black, strokecolor = :black, strokewidth = 1)
        end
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
                plot_uncertain_obstacle!(ax, obs, cost_func, sev_cmap_object, sev_lims)
            end
        else
            for obs in uncertain_obstacles
                plot_uncertain_obstacle!(ax, obs, cost_func)
            end
        end
    end

    scatter!(ax, problem.start, marker = :diamond, color = :maroon2, markersize = 15, strokecolor = :black, strokewidth = 2)
    
    # Goal Region
    if ax isa Axis3
        mesh!(ax, problem.goal.region, color = (:green, 0.3))
    else
        poly!(ax, problem.goal.region, color = (:green, 0.3))
    end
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
        figure = nothing,
        axis = nothing
    )
    return with_theme(theme_latexfonts(), fontsize = 22) do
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
            graph_plot_object = plot_graph!(ax, solution, colormap)
            points_for_scatter = [pointinaxes(ax, s) for s in solution.states]
            scatter!(ax, points_for_scatter, markersize = 5, color = (:gray, 0.5))
        end

        if is_successful(solution) && show_solution
            lines!(ax, solution.path, color = solution_color, linewidth = 6)
        end

        if show_bound
            scatter!(ax, problem.start, marker = :diamond, color = :maroon2, markersize = 15, strokecolor = :black, strokewidth = 2)
            if ax isa Axis3
                mesh!(ax, problem.goal.region, color = (:green, 0.3))
            else
                poly!(ax, problem.goal.region, color = (:green, 0.3))
            end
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
                    cost_label = if cost_func isa RDProb
                        "Probability"
                    elseif cost_func isa RDProbHybrid
                        "Hybrid cost λ=$(round(cost_func.λ; sigdigits = 2))"
                    else
                        "Path Length"
                    end
                    
                    Colorbar(fig[1, 2], graph_plot_object, label=cost_label, width=30)
                    colgap!(fig.layout, 1, 15)
                end
            end
        end

        return fig
    end
end

# --- Graph Plotting Helper ---
function plot_graph!(ax, sol::PlannerSolution, colormap)
    costs = sol.costs_to_come
    finite_costs = filter(isfinite, costs)
    max_cost = isempty(finite_costs) ? 1.0 : maximum(finite_costs)

    edge_points = pointinaxes(ax)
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
        linewidth = 1
    )
end

# --- Makie Plotting Recipes ---
# 2D
Makie.convert_arguments(P::Type{<:Makie.Lines}, b::AxisAlignedBox{2}) = (Point2f[(b.lo[1], b.lo[2]), (b.hi[1], b.lo[2]), (b.hi[1], b.hi[2]), (b.lo[1], b.hi[2]), (b.lo[1], b.lo[2])],)
Makie.convert_arguments(P::Type{<:Makie.Poly}, b::Ball{2}) = ([Point2f(b.c[1] + b.r * cos(t), b.c[2] + b.r * sin(t)) for t in range(0, 2pi, length = 100)],)
Makie.convert_arguments(P::Type{<:Makie.Poly}, b::AxisAlignedBox{2}) = (Makie.Rect(b.lo..., (b.hi - b.lo)...),)

# 3D
Makie.convert_arguments(P::Type{<:Makie.Mesh}, b::Ball{3}) = (normal_mesh(Sphere(Point3f(b.c), b.r)),)
Makie.convert_arguments(P::Type{<:Makie.Mesh}, b::AxisAlignedBox{3}) = (normal_mesh(Makie.Rect3d(b.lo, b.hi - b.lo)),)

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

end