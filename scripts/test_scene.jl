using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using GLMakie

seed = 2214324

# robot = sliding_robot(; top_speed = 1.5, position_std = 0.2) # moves in any direction, never turns
robot = bicycle_robot(; speeds = (0.3, 1.5), delay = 0.3, speed_noise = 0.15, steer_noise = 0.12) # steers, and its heading is uncertain; see ?bicycle_robot for its size and gains

scene = pedestrian_scene(seed; robot, pedestrians = 2, uncertain = 3, certain = 1, extra_boxes = [((8.6, -1.9), (0.5, 0.5))])
# scene = drawn_scene(; robot) # the one of the paper
# scene = paper_scene(1; robot) # 1 to 100

problem = SceneProblem(scene; horizon = 14.0, objective = SoftRiskLimit(0.01; steepness = 100.0))
# objective = WeightedTime(0.01) for expected entries + 0.01 per second

planner = SpaceTimeGraph(; seed,
	n_samples = 10000,
	reach = 4.0, # search radius in seconds
	reach_schedule = OptimalRadius(2000),
	sampler = SpaceTimeSampler(goal_bias = 0.03),
	uncertainty = :carried,
	ways = 3, # ways around the obstacles that are kept and refined; 1 is faster
)
# the bicycle needs longer edges, because few pairs of poses can be joined by a drive:
# planner = SpaceTimeGraph(; seed, n_samples = 10000, reach = 3.0, sampler = SpaceTimeSampler(goal_bias = 0.03)) # uncertainty = :carried also works without feedback
# planner = FixedRoutes() # the best of a fixed set of routes, to compare with

##

solution = plan!(planner, problem, refine = true); # refine = false to see the path of the graph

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
