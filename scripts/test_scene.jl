# See for yourself: plan among pedestrians and furniture, look at the graph and the plan, and play a simulated run.
# The robot moves in any direction and does NOT turn. For a robot with a heading, see test_bicycle.jl.
# Run the cells in order in VS Code, like test.jl.
using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using GLMakie
using StaticArrays

module SceneExamples
include("entry_count/scene_planning.jl")
end

## Scene: :drawn (the one of the paper), :random (any seed) or :paper (paper_index from 1 to 100)
scene_source = :random
seed = 4221
paper_index = 1
# How many of each, for :random
pedestrians = 2
uncertain = 4 # boxes known within 2 to 30 cm
certain = 1 # boxes whose place is certain
# More certain boxes at places of your choice, for every source: (centre, half sides)
extra_boxes = [] # for instance [((8.6, -1.9), (0.5, 0.5))]

layout = if scene_source == :drawn
	SceneExamples.drawn_scene()
elseif scene_source == :random
	SceneExamples.random_scene(seed; pedestrians, uncertain, certain)
else
	first(SceneExamples.paper_scenes()[paper_index])
end
extra = Tuple(Obstacle(box_polygon(2h[1], 2h[2]), SVector(c), NoError()) for (c, h) in extra_boxes)
scene = RiskPlanning.Scene(layout.robot, (layout.obstacles..., extra...))

## Plan
time_weight = 0.01 # cost = expected entries + time_weight × travel time
risk_limit = 0.01 # soft limit on the expected entries of the whole path; Inf for none
steepness = 10.0 # exceeding the limit by 100 % is as bad as this many more seconds
vmax = 1.5 # m/s
horizon = 14.0 # s, latest arrival
reach = 2.0 # the search radius, in seconds: an edge lasts at most this long, so it spans at most vmax * reach metres
objective = SoftRiskLimit(risk_limit; steepness, time_weight)
planner = SpaceTimeGraph(;
	objective,
	n_samples = 3000,
	seed,
	goal_fraction = 0.03, # share of the samples placed at the goal, at random times
	reach_schedule = constant_radius_fn, # or OptimalRadius(1000): the reach shrinks once n_samples is above 1000
)
refine = true # improve the path of the graph with L-BFGS

cost = EntryCountCost(scene) # expected entries of an edge; the objective adds the time and the limit
problem = SceneExamples.planning_problem(cost; vmax, reach, horizon)
solution = plan!(planner, problem)
is_successful(solution) || error("No path to the goal: use more samples, or a larger reach, vmax or horizon.")
states = refine ? first(refine_path(cost, solution.path, vmax; objective)) : solution.path
path = space_time_path(states)
# The search uses 4 points in time per edge; this recount of the two paths uses 12.
recount(path) = entry_count(EntryCountCost(scene; nodes = Val(12)), path)
@show solution.planning_time recount(solution.path) recount(states) states[end][3]

## The graph and the plan on the plane. Colour is time: same colour, same moment.
display(plot_plan(scene, path; graph = solution))

## The same in space and time
display(GLMakie.Screen(), plot_plan(scene, path; graph = solution, view = :spacetime))

## Player: one simulated run on top of the predictions
display(GLMakie.Screen(), play_plan(scene, path; seed = 1))

## Video of the same
# record_plan("plan.mp4", scene, path; seed = 1)
