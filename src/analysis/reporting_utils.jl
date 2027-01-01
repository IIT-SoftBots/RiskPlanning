module ReportingUtils

using RiskPlanning
using PrettyTables
using Printf
using Statistics
using DrWatson
using ..PlanningCore
using ..Geometry
using ..Dynamics
using ..SceneProblems
using ..SceneProblems: plan_arguments, travel_time, search_problem
using ..SpaceTimePlanner: expected_parents, SpaceTimeGraph
using ..MonteCarlo: simulate
using ..PoseEntryCount
using ..ErrorModels: BicycleError
using JLD2


export summarize_solution, save_planning_result
export process_sampler_results_to_summary, sampler_summary_to_latex


"""
    summarize_solution(sol::PlannerSolution, prob::PlanningProblem, planner::AbstractPlanner)

Prints a comprehensive, formatted summary of a single planning result.

The function creates a dynamic, multi-section table that includes:
1.  A title and subtitle with high-level algorithm information.
2.  Core numerical results (status, cost, time, etc.).
3.  A section detailing the parameters of the main planner (e.g., RRTStar).
4.  A section detailing the parameters of the sampler used.
"""
function summarize_solution(sol::PlannerSolution, prob::PlanningProblem, planner::AbstractPlanner)
    
    # --- 1. Construct Title and Subtitle from Solution Data ---
    planner_name = string(nameof(typeof(planner)))
    sampler_name = string(nameof(typeof(planner.sampler)))
    
    title_str = "Solution Summary for $(planner_name)"
    subtitle_str = "Sampler: $(sampler_name) | Finder: $(sol.finder_name)"

    status_string = string(sol.status)
    if sol.status == :timed_out_corrupted
        status_string *= " (FINAL STATE IS INVALID)"
    end
    

    # --- 2. Build the Data Matrix for Each Section ---
    
    # Helper to create a formatted section from a dictionary
    function build_param_section(dict::Dict, ignores::Vector{Symbol})
        section_data = Matrix{String}(undef, 0, 2)
        for (key, val) in dict
            if key ∉ ignores
                row_label = "  ├─ " * string(key)
                row_val = string(val)
                section_data = [section_data; [row_label row_val]]
            end
        end
        return section_data
    end

    # Section 1: Core Metrics
    core_data = [
        "Start"                  string(prob.start);
        "Goal"                   string(prob.goal.region.c);
        "Max Euclidean Step"     string(prob.bvp.constraints.b);
        "# Deterministic Obstacles"  string(length(prob.checker.balls) + length(prob.checker.boxes));
        "# Uncertain Obstacles"  string(length(prob.bvp.cost.obstacles));
        "Status"                 status_string;
        "Final Cost"             @sprintf("%.4f", sol.cost);
        "Final Euclidean Length" @sprintf("%.4f", sol.euclidean_length);
        "Path Nodes"             string(length(sol.path));
        "Total Nodes in Graph"   string(length(sol.states));
        "Total Planning Time"    @sprintf("%.3f s", sol.planning_time);
    ]
    
    # Section 2: Planner Parameters
    planner_params = struct2dict(planner)
    planner_header = ["--- Planner Parameters ---" ""]
    planner_data = build_param_section(planner_params, [:sampler]) # Ignore sampler, we'll detail it next

    # Section 3: Sampler Parameters
    sampler_params = struct2dict(planner.sampler)
    sampler_header = ["--- Sampler Parameters ---" ""]
    sampler_data = build_param_section(sampler_params, [:heuristic, :pq])


    # --- NEW: First Solution Section ---
    first_sol_header = ["--- First Solution Metrics ---" ""]
    first_sol_data = if !isnothing(sol.first_solution_info)
        fsi = sol.first_solution_info
        [
            "  ├─ Time Found" @sprintf("%.3f s", fsi.time_found);
            "  ├─ Cost" @sprintf("%.4f", fsi.cost);
            "  ├─ Euclidean Length" @sprintf("%.4f", fsi.euclidean_length); # NEW
            "  └─ Nodes in Tree" string(fsi.node_count_at_discovery)
        ]
    else
        ["  └─ No solution found" ""]
    end
    
    full_data = [core_data; first_sol_header; first_sol_data; planner_header; planner_data; sampler_header; sampler_data]

    # --- 4. Print the Final Table ---
    println(title_str)
    println(subtitle_str)
    pretty_table(
        full_data,
        column_labels = ["Metric", "Value"],
        alignment = :l,
    )
end

"""
	summarize_solution(solution::SceneSolution, problem, planner; runs = 10_000)

The plan in numbers, with the collisions in `runs` simulated runs, and the settings that led to it.
"""
function summarize_solution(sol::SceneSolution, prob::SceneProblem, planner::AbstractPlanner; runs = 10_000)
	rows = ["Status" => string(sol.status)]
	if is_successful(sol)
		arguments = plan_arguments(prob, sol.path)
		push!(rows, "Travel time" => @sprintf("%.2f s", travel_time(sol.path)), "Expected entries" => @sprintf("%.3g %%", 100sol.entries))
		append!(rows, _bound_rows(prob, sol.path))
		if runs > 0
			sim = simulate(prob.scene, arguments...; runs)
			push!(rows, "Simulated collisions" => @sprintf("%d of %d runs, %.3g %%", round(Int, sim.collision * sim.runs), sim.runs, 100sim.collision))
		end
		push!(rows, "Value of the objective" => @sprintf("%.4g", sol.value))
	end
	push!(rows, "Search" => @sprintf("%.2f s", sol.planning_time), "Refinement" => @sprintf("%.2f s", sol.refinement_time), "Objective" => string(prob.objective))
	length(sol.ways) > 1 && push!(rows, "Ways around the obstacles" => "values " * join((@sprintf("%.4g", v) for (_, v) in sol.ways), ", "))
	planner isa SpaceTimeGraph && !(prob.scene.robot.error isa BicycleError) && push!(rows, "Possible parents per state" => @sprintf("about %.0f", expected_parents(planner, search_problem(prob, something(planner.reach, 2.0)))))
	append!(rows, ["  $key" => string(value) for (key, value) in pairs(struct2ntuple(planner))])
	println("Solution of $(nameof(typeof(planner)))")
	pretty_table([first.(rows) last.(rows)]; column_labels = ["Metric", "Value"], alignment = :l)
end
function _bound_rows(prob, path::TimedPath)
	bound = collision_bound(prob.scene, [vcat(p, t) for (p, t) in zip(path.points, path.times)])
	return ["Bound on the collision probability" => @sprintf("%.3g %%", 100sum(bound))]
end
function _bound_rows(prob, path::ArcPath)
	rule = HeadingBound()
	bound = start_bound(rule, prob.scene, path, prob.first_error) + first(pose_entry_count(rule, prob.scene, path, prob.first_error))
	return ["Bound over all headings (time by quadrature)" => @sprintf("%.3g %%", 100bound)]
end
struct2ntuple(x) = NamedTuple{fieldnames(typeof(x))}(ntuple(i -> getfield(x, i), fieldcount(typeof(x))))

"""
    _prepare_save_params(planner) -> Dict

Internal helper to create a flat dictionary of parameters suitable for `savename`,
handling the nested sampler struct.
"""
function _prepare_save_params(planner)
    planner_dict = struct2dict(planner)
    
    # Extract sampler, convert it to a dict, and clean it up for the filename
    if haskey(planner_dict, :sampler)
        sampler_obj = pop!(planner_dict, :sampler)
        sampler_dict = struct2dict(sampler_obj)
        
        # Add a prefix to sampler keys to avoid collisions, e.g., "sampler_goal_bias"
        prefixed_sampler_dict = Dict(Symbol("sampler_", k) => v for (k,v) in sampler_dict)

        # Merge the dictionaries to get a single, flat parameter list
        merge!(planner_dict, prefixed_sampler_dict)
    end
    
    return planner_dict
end

"""
    save_planning_result(
        save_dir::String,
        planner,
        result; # Can be a figure, a solution object, etc.
        scenario_name="scenario",
        filetype=".png",
        ignores = ["propagate_cost", "sampler_heuristic", "sampler_pq"]
    )

Saves a planning result (like a plot or solution data) to a structured directory.

# Example Directory Structure
`plots/scenario_name/RRTStar/FrontierSampler/n_samples=5000_sampler_goal_bias=0.05.png`
"""
function save_planning_result(
    save_dir::String,
    planner,
    result;
    scenario_name="scenario",
    filetype=".jld2",
    ignores = ["propagate_cost", "sampler_heuristic", "sampler_pq"]
)
    params = _prepare_save_params(planner)
    sampler_name = string(nameof(typeof(planner.sampler)))
    planner_name = string(nameof(typeof(planner)))

    # Create the nested directory path
    path = joinpath(save_dir, scenario_name, planner_name, sampler_name)

    # Generate the filename from the flat parameter dictionary
    filename = savename(params; ignores, connector="_", allowedtypes=(Real, String, Symbol)) * filetype

    # DrWatson's wsave will create the path if it doesn't exist
    full_path = joinpath(path, filename)
    wsave(full_path, result)
    @info "Result saved to: $full_path"
end

"""
    _calculate_stats(solutions::Vector{PlannerSolution})

Internal helper to robustly calculate summary statistics from a vector of solutions.
Handles the case where no successful runs occurred.
"""
function _calculate_stats(solutions::Vector{PlannerSolution})
    successful_runs = filter(is_successful, solutions)
    first_sols = [s.first_solution_info for s in successful_runs if !isnothing(s.first_solution_info)]
    n_total = length(solutions)
    n_success = length(successful_runs)

    # Helper to safely compute mean and std, returning NaN for empty inputs
    function safe_stats(values)
        isempty(values) && return (mean=NaN, std=NaN)
        return (mean=mean(values), std=std(values))
    end

    return (
        success_rate = n_total > 0 ? n_success / n_total : 0.0,
        cost = safe_stats([s.cost for s in successful_runs]),
        length = safe_stats([s.euclidean_length for s in successful_runs]),
        time = safe_stats([s.planning_time for s in successful_runs]),
        first_time = safe_stats([f.time_found for f in first_sols]),
        first_cost = safe_stats([f.cost for f in first_sols])
    )
end

"Summarize sampler benchmark runs. Available after loading DataFrames."
function process_sampler_results_to_summary end

"Render a sampler benchmark summary as LaTeX. Available after loading DataFrames."
function sampler_summary_to_latex end

end
