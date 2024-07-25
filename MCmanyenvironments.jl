using LinearAlgebra, ColorSchemes, JLD2, MKL
using Random, Distributions
using RiskRRT, MotionPlanning, DifferentialDynamicsModels
using ThreadsX
using Plots
using Dates

includet.("./src/" .* readdir("src"))
save = false

## Fix seed 

Random.seed!(rngseed);

##

stanza = AxisAlignedBox(zeros(dim), [8.5 5.0])
x0 = @SVector[1.0, 4.0]
xf = @SVector[8.0, 2.0]
obstacles = StateSpaceObstacle.([AxisAlignedBox([2.5 2.0], [3.0 5.0]); AxisAlignedBox([3.5 0.0], [4.5 3.0]); AxisAlignedBox([5.0 2.5], [6.75 4.75]); AxisAlignedBox([5.0 0.0], [8.0 1.5])])
lp = 4
maxstep = 0.5
parameters = (lp, maxstep)
maxstep = 0.3

##

