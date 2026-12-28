module Scenarios

using ..Geometry
using ..CollisionChecking
using ..Dynamics
using ..RiskCostsDefinitions
using ..RiskCostsDefinitions: uncertain_obstacles
using ..PlanningCore
using ..ErrorModels
using ..Scenes
using StaticArrays
using Random
using LinearAlgebra
using JSON

export get_paper_scenario, generate_random_scenario, generate_random_obstacles
export generate_narrow_passage_scenario, generate_local_minimum_scenario
export generate_complex_scenario, generate_funnel_trap_scenario, generate_cluttered_passage_scenario
export get_simple_3d_scenario
export make_cc_problem
export PlanningMode, RDMode, RiskMode, HybridMode, EuclideanMode
export NominalDiskSpec, NominalBoxSpec, UncertainDiskSpec, UncertainBoxSpec, ScenarioSpec
export load_scenario_spec, write_scenario_spec, scenario_spec_dict
export generate_seeded_scenario_spec, planning_workspace
export build_planning_problem, inflate_obstacle
export decompose_shape, decompose_composite
export build_lshape_boxes, get_lshape_decomposition_scenario
export decorate_borders
export sliding_robot, bicycle_robot, pedestrian_scene, drawn_scene, paper_scene, paper_scenes

include("specifications.jl")
include("planning_modes.jl")
include("construction.jl")
include("seeded_generation.jl")
include("obstacle_transforms.jl")
include("examples.jl")
include("pedestrian_scenes.jl")

end
