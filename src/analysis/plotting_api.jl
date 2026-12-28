module Plotting

using ..PlanningCore: PlanningProblem

export plot_solution, plot_scenario!, calculate_figure_size

"Plot a planning solution. Load a Makie backend to enable plotting."
function plot_solution end

"Draw a planning scenario on a Makie axis."
function plot_scenario! end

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
