"""
Entry count for a robot with an uncertain heading.

The pose error is Gaussian in exponential coordinates `ξ = (ρ, θ)`, so positions follow a banana. For a fixed heading
error `θ` the position error `V(θ) ρ` is an ordinary Gaussian, and the collision set is a polygon. The rules differ in
how they treat the integral over the heading and over the sides.
"""
module PoseEntryCount

using ..Geometry
using ..Dynamics
using ..ErrorModels
using ..ErrorModels: axis_moments, drift_matrix
using ..Scenes
using ..EntryCount
using ..EntryCount: _side_integral, _window
using ..GaussianIntegrals: _phi, _psi, _log_psi, _mass, _exp_mass, _truncated_mean, _nodes
using LinearAlgebra
using OhMyThreads: tmap
using StaticArrays

export AbstractHeadingRule, HeadingGrid, PeakHeading, FlatFaces, FixedHeading, ContactLines, HeadingBound
export pose_entry_rate, pose_entry_count, pose_entry_counts, start_bound

const J2 = SMatrix{2, 2, Float64, 4}(0, 1, -1, 0)
const _I2 = SMatrix{2, 2, Float64, 4}(1, 0, 0, 1)

"How the integral over the heading is treated."
abstract type AbstractHeadingRule end

include("heading/encounter.jl")
include("heading/one_heading.jl")
include("heading/heading_grid.jl")
include("heading/flat_faces.jl")
include("heading/contact_lines.jl")
include("heading/heading_bound.jl")
include("heading/count.jl")

end # module PoseEntryCount
