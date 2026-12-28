module RiskPlanning

using LinearAlgebra
using StaticArrays

include("analysis/timingmacros.jl")

# --- 1. Core Modules: Foundational data structures and mathematics ---
include("core/geometry.jl")
include("core/dynamics.jl")
include("risk/risk_costs_definitions.jl")
include("risk/risk_computation.jl")
include("core/error_models.jl")
include("core/scenes.jl")
include("risk/gaussian_integrals.jl")
include("risk/entry_count.jl")
include("risk/entry_count_cost.jl")
include("risk/pose_entry_count.jl")
include("planning/collision_checking.jl")
include("planning/steering.jl")
include("core/planning_core.jl")



# --- 2. Planner Dependencies: Modular components the planner will use ---
include("planning/neighbor_finders.jl")
include("core/solutionutils.jl")
include("planning/sampling_utils.jl") # MUST be included before the planner
include("planning/path_objectives.jl")
include("planning/path_refinement.jl")
include("planning/radius_schedules.jl")
include("planning/scene_problem.jl")


# --- 3. Planner Implementations: The core search algorithm ---
include("planners/search_run.jl")
include("planners/edge_cost_cache.jl")
include("planners/informed_search_utils.jl")
include("planners/RRT.jl")
include("planners/BIT.jl")
include("planners/AIT.jl")
include("planners/SpaceTime.jl")
include("planners/FixedRoutes.jl")

# --- 4. High-Level Utilities: Tools for running experiments and analyzing results ---
include("scenarios/Scenarios.jl")
include("simulation/mujoco.jl")
include("simulation/monte_carlo.jl")
include("simulation/simulationutils.jl")
include("analysis/scene_timeline.jl")
include("analysis/timing.jl")
include("analysis/plotting_api.jl")
include("analysis/reporting_utils.jl")


# --- Re-exports ---

using .TimingMacros
export @maybe_timeit

# Plotting & Reporting
using .Plotting
export plot_solution, plot_scenario!, calculate_figure_size
export plot_plan, play_plan, record_plan, play_solution, record_solution
using .ReportingUtils
export summarize_solution, save_planning_result
using .PlottingUtils
export plot_benchmark_inflated, plot_benchmark_hybrid


# Core Types
using .Geometry
export AxisAlignedBox, Ball, SetComplement
export ConvexPolygon, RoundedPolygon, CompoundShape, box_polygon, regular_polygon, disk, capsule, translate, outer_polygon, minkowski_difference
using .Dynamics
export SteeringBVP, BoundedControlNorm, SingleIntegratorDynamics, CostFunctional
export BicycleDynamics, ArcSegment, steer, biarc, end_pose, path_length, truncate_path, path_curvature, steer_angle, min_turning_radius
export pose_compose, pose_difference, twist_translation, rotation, propagate
export ArcPath, TimedPath, space_time_path, unit_speed_path, duration, BoundedSpeed
using .CollisionChecking
export CollisionChecker, ChanceConstraintChecker, AbstractCollisionChecker
export is_free_state, is_free_motion, rand_free_state
using .PlanningCore
export GoalState, PlanningProblem, PlannerSolution, AbstractPlanner, plan!
export PlanningTree, tree_add_node!, tree_rewire!, tree_get_parent, tree_get_children, tree_is_leaf, tree_edges

# Risk & Cost Definitions
using .RiskCostsDefinitions
export UncertainObstacle, EuclideanLength, UncPoly, CCProb
export RiskCosts, RDProb, RDRisk, RDProbHybrid
export RDProbSteering, RDRiskSteering, HybridSteering, CCProbSteering
export is_probabilistically_feasible

# The simulated world: errors as processes, robots, obstacles
using .ErrorModels
export AbstractErrorModel, NoError, FrozenError, RedrawnError, SettledError, TrackingLoop, ConstantVelocity, error_moments
export BicycleError, PoseMoments, initial_moments, propagate_moments
using .Scenes
export LinearMotion, Obstacle, Robot, Scene, nominal_position

# Entry count: moving Gaussian errors and planar shapes
using .EntryCount
export Boundary, entry_rate, joint_covariance
export OnePoint, OnePointTilted, UpperBound, LowerBound, LogQuadratic, GaussPoints, FirstOrder
using .EntryCountCosts
export EntryCountCost, entry_count, SpaceTimeSteering

# Entry count with an uncertain heading
using .PoseEntryCount
export HeadingGrid, PeakHeading, FlatFaces, FixedHeading, ContactLines, HeadingBound, pose_entry_rate, pose_entry_count, pose_entry_counts, start_bound

# Planners & Components
using .RRTPlanner
export RRTStar
using .BITPlanner
export BITStar
using .AITPlanner
export AITStar
using .RadiusSchedules
export constant_radius_fn, shrinking_radius_fn, linear_decay_fn, exponential_decay_fn
export OptimalRadius, NearOptimalRadius
export bit_constant_radius_fn, bit_rgg_radius_fn, ait_constant_radius_fn, ait_rgg_radius_fn
using .SpaceTimePlanner
export SpaceTimeGraph
using .FixedRoutesPlanner
export FixedRoutes
using .PathObjectives
export EdgeCosts, WeightedTime, SoftRiskLimit, path_value
using .SceneProblems
export SceneProblem, SceneSolution
using .PathRefinement
export refine_path
using .NeighborFinders
export make_kdtree_finder, make_brute_tree_finder, make_ntree_finder, make_bucket_ntree_finder
export BucketNTreeFinder, BufferedKDTreeFinder, make_buffered_kdtree_finder, delete_from_finder!
export GrowingKDTreeFinder, make_growing_kdtree_finder
using .SamplingUtils
export UniformSampler, DispersedSampler, FrontierSampler, MahalanobisFrontierSampler
export on_node_added!, on_planner_init!

# Experimentation
using .Scenarios
export get_paper_scenario, generate_random_scenario, generate_random_obstacles
export generate_narrow_passage_scenario, generate_local_minimum_scenario
export generate_complex_scenario, generate_funnel_trap_scenario, generate_cluttered_passage_scenario, get_simple_3d_scenario
export PlanningMode, RDMode, RiskMode, HybridMode, EuclideanMode
export NominalDiskSpec, NominalBoxSpec, UncertainDiskSpec, UncertainBoxSpec, ScenarioSpec
export load_scenario_spec, write_scenario_spec, scenario_spec_dict
export generate_seeded_scenario_spec, planning_workspace
export build_planning_problem, inflate_obstacle
export decompose_shape, decompose_composite, build_lshape_boxes, get_lshape_decomposition_scenario
export decorate_borders
export sliding_robot, bicycle_robot, pedestrian_scene, drawn_scene, paper_scene, paper_scenes
using .Mujoco
export MujocoExperimentBundle, H3Realization, sample_h3_realizations, build_mujoco_experiment_bundle
export mujoco_experiment_bundle_dict, write_mujoco_experiment_bundle
using .MonteCarlo
export simulate, SimulationResult, simulate_rare, RareResult, simulate_run, SimulatedRun, collided
using .SceneTimelines
export SceneTimeline, scene_timeline, expected_entries
using .Simulation
export mc_simulation_h2, mc_simulation_h3, run_monte_carlo_validation
export mc_simulation_composite_h2, mc_simulation_composite_h3, run_composite_mc_validation
using .SolutionUtils
export is_successful, get_path, get_path_indices, get_tree, get_states, get_costs_to_come, evaluate_path_cost
export get_parent, get_children, get_edge_cost, get_cost_from_parent
export extract_solution, backtrack_path, find_best_goal_node_cost, recalculate_all_costs!


export dimension
export get_inv_shape_matrix, get_shape_matrix
export AbstractDistributionContext, GaussianContext, CauchyContext
using .TimingAnalysis
export flatten_timer, analyze_timing_data

export SectionCost, section_cost, timing_breakdown, print_breakdown
export collect_nodes, exclusive_map, kernel_rollup, rollup_level, print_rollup, print_top, print_kernel, rollup_level2_minus

using .EdgeCaches
export EdgeCostCache, reset!, hascost, cost, setcost!, ensure_capacity!

export rollup_percent, kernel_percent, add_other_bucket!


export make_cc_problem


end 
