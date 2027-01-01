using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using GLMakie

seed = 221

robot = sliding_robot() # moves in any direction, never turns
# robot = bicycle_robot() # steers, and its heading is uncertain: also change the planner below

scene = pedestrian_scene(seed; robot, pedestrians = 2, uncertain = 3, certain = 1, extra_boxes = [((8.6, -1.9), (0.5, 0.5))])
# scene = drawn_scene(; robot) # the one of the paper
# scene = paper_scene(1; robot) # 1 to 100

problem = SceneProblem(scene; horizon = 14.0, objective = SoftRiskLimit(0.01; steepness = 100.0))
# objective = WeightedTime(0.01) for expected entries + 0.01 per second

planner = SpaceTimeGraph(; seed,
	n_samples = 10000,
	reach = 3.0, # search radius in seconds
	reach_schedule = OptimalRadius(1000),
	sampler = SpaceTimeSampler(goal_bias = 0.03),
)
# planner = FixedRoutes() # for the bicycle, until the graph has a heading

##

solution = plan!(planner, problem, refine = false); # refine = false to see the path of the graph

##

summarize_solution(solution, problem, planner)

plot_solution(problem, solution)

##

plot_solution(problem, solution; view = :spacetime)

##

plot_solution(problem, solution; view = :uncertainty)

##

play_solution(problem, solution)

##

# record_solution("plan.mp4", problem, solution)
