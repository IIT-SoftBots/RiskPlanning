"Export of a scenario and a planned path to the MuJoCo runner in `scripts/mujoco`."
module Mujoco

using ..Geometry
using ..PlanningCore
using ..Scenarios
using ..Scenarios: _nominal_spec_dict, _uncertain_spec_dict, _shape_inside_workspace, _spec_vector
using Distributions
using JSON
using LinearAlgebra
using PDMats
using Random
using StaticArrays

export MujocoExperimentBundle, H3Realization
export sample_h3_realizations, build_mujoco_experiment_bundle
export mujoco_experiment_bundle_dict, write_mujoco_experiment_bundle

"Center of the robot in the room, for a state of the planner."
_physical_center(state::SVector{N}, center_offset::SVector{N,T}) where {N,T} =
	SVector{N,T}((state + center_offset)...)

include("mujoco/worlds.jl")
include("mujoco/bundle.jl")
include("mujoco/json.jl")

end # module Mujoco
