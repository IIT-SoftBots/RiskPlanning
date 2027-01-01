module Plotting

using ..PlanningCore: PlanningProblem

export plot_solution, plot_scenario!, calculate_figure_size
export plot_plan, play_plan, record_plan, play_solution, record_solution

"""
	plot_solution(problem, solution; ...)

Plot a planning solution. Load a Makie backend to enable plotting. For a `SceneProblem` the keywords are those of
`plot_plan`: `view = :plane`, `:spacetime` or `:uncertainty`, `show_graph = true`, `snapshots = 5`, `runs = 10_000`.
"""
function plot_solution end

"Draw a planning scenario on a Makie axis."
function plot_scenario! end

"""
	play_solution(problem::SceneProblem, solution; seed = 1, speed = 1.0, show_graph = false, ...)

Window that plays simulated runs of the solution; see `play_plan`. Needs GLMakie.
"""
function play_solution end

"""
	record_solution(file, problem::SceneProblem, solution; framerate = 30, speed = 1.0, ...) -> file

The player as an `.mp4` or `.gif`; see `record_plan`.
"""
function record_solution end

"""
	plot_plan(scene, path[, start]; graph = nothing, others = (), walls = (), view = :plane, snapshots = 5, runs = 10_000) -> Figure
	plot_plan(scene, solution; ...) -> Figure

A plan among obstacles that move, in one picture. Colour is time: the path, the bodies and the bands of the moving obstacles
have the same colour where they are at the same moment. A band or a halo is the body grown by two standard deviations of its
position. `view = :spacetime` draws the time as a third axis, and
`view = :uncertainty` the largest standard deviation of the position of each body over the time.

- `graph`: a `PlannerSolution`, whose tree is drawn with its cost to come, or pairs `(path, cost)` of candidates.
- `others`: paths that were not chosen, such as the other ways around the obstacles, as dashed lines in the plane.
- `walls`: balls and boxes of a collision checker, drawn in black like the obstacles without error.
- `room`: box that holds everything, drawn as a frame.
- `start`: for an `ArcPath`, the `PoseMoments` of the first error.
- `runs`: the title says how many of so many simulated runs collide. `0` leaves the simulation out.
"""
function plot_plan end

"""
	play_plan(scene, path[, start]; graph = nothing, walls = (), seed = 1, speed = 1.0, dt = 0.02, ghosts = 40, runs = 10_000) -> Figure
	play_plan(scene, solution; ...) -> Figure

Window that plays one simulated run on top of the predictions. Solid bodies are where things really are in that run, dashed
outlines are the plan, halos are the bodies grown by two standard deviations of their position. If the heading is
uncertain, `ghosts` bodies drawn from the predicted law of the pose show it. Needs GLMakie; buttons play, draw another run,
or look for the next run with a collision.
Below, the expected entries of the whole plan stand next to the number of collisions in `runs` simulated runs.
"""
function play_plan end

"""
	record_plan(file, scene, path[, start]; framerate = 30, speed = 1.0, ...) -> file

The same as `play_plan`, written to an `.mp4` or `.gif`. Works with every backend.
"""
function record_plan end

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

end

module PlottingUtils

export plot_benchmark_inflated, plot_benchmark_hybrid
export plot_paper_comparison_hybrid, plot_paper_comparison_inflated

function plot_benchmark_inflated end
function plot_benchmark_hybrid end
function plot_paper_comparison_hybrid end
function plot_paper_comparison_inflated end

end
