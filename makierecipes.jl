using Makie
using StaticArrays

# Define the main recipe
@recipe(MPProblemPlot, problem) do scene
    Theme(
        statespace_color=:black,
        statespace_alpha=1.0,
        init_color=:coral4,
        init_alpha=1.0,
        init_marker=:diamond,
        init_markersize=5,
        goal_color=:green,
        goal_alpha=1.0,
        goal_marker=:star5,
        goal_markersize=10,
        obstacle_color=:red,
        obstacle_alpha=1.0,
        show_graph=false,
        graph_color=:grey,
        graph_alpha=0.5,
        graph_markersize=2,
        graph_edge_waypoints=10,
        solution_color=:blue,
        solution_alpha=1.0,
        solution_markersize=2,
        solution_linewidth=2,
        solution_edge_waypoints=10,
        dims=(1, 2)
    )
end

# Conversion for MPProblem
function Makie.convert_arguments(P::Type{<:MPProblemPlot}, prob::MPProblem)
    return (prob,)
end

# Main plotting function
function Makie.plot!(plot::MPProblemPlot)
    prob = plot[1]
    dims = plot.dims[]

    # Plot state space
    plot!(plot, prob.state_space, color=plot.statespace_color, alpha=plot.statespace_alpha)

    # Plot obstacles
    plot!(plot, prob.collision_checker, color=plot.obstacle_color, alpha=plot.obstacle_alpha)

    # Plot graph if requested
    if plot.show_graph[] && haskey(prob.solution.metadata, :graph)
        plot_graph!(plot, prob)
    end

    # Plot solution if solved
    if prob.status === :solved
        plot_solution!(plot, prob)
    end

    # Plot goal
    plot!(plot, prob.goal, color=plot.goal_color, alpha=plot.goal_alpha,
        marker=plot.goal_marker, markersize=plot.goal_markersize)

    # Plot initial state
    scatter!(plot, Point2f(prob.init[dims[]...]),
        color=plot.init_color, alpha=plot.init_alpha,
        marker=plot.init_marker, markersize=plot.init_markersize)

    return plot
end

# Helper functions

# BoundedStateSpace plotting
function Makie.plot!(plot::MPProblemPlot, state_space::BoundedStateSpace)
    # Implementation depends on the specific type of BoundedStateSpace
    # This is a placeholder
    lines!(plot, state_space.bounded_set)
end

# CollisionChecker plotting
function Makie.plot!(plot::MPProblemPlot, CC::CollisionChecker)
    for obstacle in CC.obstacles
        plot!(plot, obstacle)
    end
end

# Obstacle plotting
function Makie.plot!(plot::MPProblemPlot, o::Obstacle)
    if o.set isa AxisAlignedBox
        plot_box!(plot, o.set)
    elseif o.set isa Ball
        plot_ball!(plot, o.set)
    end
end

function plot_box!(plot::MPProblemPlot, B::AxisAlignedBox)
    dims = plot.dims[]
    points = [
        Point2f(B.lo[dims[1]], B.lo[dims[2]]),
        Point2f(B.hi[dims[1]], B.lo[dims[2]]),
        Point2f(B.hi[dims[1]], B.hi[dims[2]]),
        Point2f(B.lo[dims[1]], B.hi[dims[2]])
    ]
    poly!(plot, points)
end

function plot_ball!(plot::MPProblemPlot, B::Ball)
    dims = plot.dims[]
    center = Point2f(B.c[dims[1]], B.c[dims[2]])
    Circle(center, B.r)
end

# Goal plotting
function Makie.plot!(plot::MPProblemPlot, G::Union{ConfigSpaceGoal,StateSpaceGoal})
    dims = plot.dims[]
    if G isa StateSpaceGoal && G.set isa AbstractArray{<:State}
        points = [Point2f(q[dims[1]], q[dims[2]]) for q in G.set]
        scatter!(plot, points)
    else
        @warn "Plotting for this type of goal is not implemented"
    end
end

# Graph plotting
function plot_graph!(plot::MPProblemPlot, prob::MPProblem)
    graph = prob.solution.metadata[:graph]
    edges = graph isa ForwardAdjacencyDict ?
            [prob.graph[i, j] for (i, js) in graph.d for j in js] :
            [prob.graph[i, j] for (j, is) in graph.d for i in is]

    plot_edges!(plot, edges, color=plot.graph_color, alpha=plot.graph_alpha,
        markersize=plot.graph_markersize, num_waypoints=plot.graph_edge_waypoints)
end

# Solution plotting
function plot_solution!(plot::MPProblemPlot, prob::MPProblem)
    solution_edges = [prob.graph[i, j] for (i, j) in pairwise(prob.solution.metadata[:solution_nodes])]
    plot_edges!(plot, solution_edges, color=plot.solution_color, alpha=plot.solution_alpha,
        markersize=plot.solution_markersize, linewidth=plot.solution_linewidth,
        num_waypoints=plot.solution_edge_waypoints)
end

# Edge plotting
function plot_edges!(plot::MPProblemPlot, edges::AbstractVector{<:SteeringEdge};
    color=:grey, alpha=1.0, markersize=2, linewidth=1, num_waypoints=10)
    dims = plot.dims[]
    for e in edges
        pts = waypoints(e, num_waypoints)
        configs = [plot.problem[].collision_checker.state2config(p) for p in pts]
        viz_pts = [Point2f(c[dims[1]], c[dims[2]]) for c in configs]
        lines!(plot, viz_pts, color=color, alpha=alpha, linewidth=linewidth)
        scatter!(plot, [viz_pts[1], viz_pts[end]], color=color, alpha=alpha, markersize=markersize)
    end
end

# Helper function to generate waypoints (needs to be implemented)
function waypoints(e::SteeringEdge, num_waypoints::Int)
    # Implementation depends on how SteeringEdge is defined
    # This is a placeholder
    return [e.x0 + t * (e.xf - e.x0) for t in range(0, 1, length=num_waypoints)]
end

# Type recipe for Circle
Makie.convert_arguments(P::Type{<:AbstractPlot}, x::Circle) = (decompose(Point2f, x),)