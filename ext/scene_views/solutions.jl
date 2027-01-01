# The views of a scene for the solution of a `SceneProblem`.

function _arguments(problem::SceneProblem, solution::SceneSolution, show_graph)
	is_successful(solution) || throw(ArgumentError("there is no path to show: the planner found none"))
	return plan_arguments(problem, solution.path), (; graph = show_graph ? solution.graph : nothing, room = problem.workspace)
end
function plot_solution(problem::SceneProblem, solution::SceneSolution; show_graph = true, kw...)
	plan, shown = _arguments(problem, solution, show_graph)
	return plot_plan(problem.scene, plan...; shown..., others = first.(solution.ways[2:end]), kw...)
end
function play_solution(problem::SceneProblem, solution::SceneSolution; show_graph = false, kw...)
	plan, shown = _arguments(problem, solution, show_graph)
	return play_plan(problem.scene, plan...; shown..., kw...)
end
function record_solution(file, problem::SceneProblem, solution::SceneSolution; show_graph = false, kw...)
	plan, shown = _arguments(problem, solution, show_graph)
	return record_plan(file, problem.scene, plan...; shown..., kw...)
end
