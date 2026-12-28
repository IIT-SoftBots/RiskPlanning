# The scenes with furniture and pedestrians of the package, with the names that the scripts of this folder use.
using JSON, Random, RiskPlanning, StaticArrays
using RiskPlanning.Scenarios: furniture, pedestrian

const ROBOT = sliding_robot()
const GOAL = SVector(10.0, 0.0)
const random_scene = pedestrian_scene
