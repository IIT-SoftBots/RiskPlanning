using LinearAlgebra, ColorSchemes, JLD2
using Random, Distributions
using RiskRRT, MotionPlanning
using ThreadsX
#using Makie
using Plots

includet.("./src/" .* readdir("src"))
save = false
#Fix seed 
Random.seed!(rngseed);

##

stanza = AxisAlignedBox(zeros(dim), [8.5 5.0])
x0 = @SVector[1.0, 4.0]
xf = @SVector[8.0, 2.0]
obstacles = StateSpaceObstacle.([AxisAlignedBox([2.5 2.0], [3.0 5.0]); AxisAlignedBox([3.5 0.0], [4.5 3.0]); AxisAlignedBox([5.0 2.5], [6.75 4.75]); AxisAlignedBox([5.0 0.0], [8.0 1.5])])
lp = 6
maxstep= 0.5
parameters = (lp,maxstep)
maxstep = 0.3

(Prisk, steerrisk, biasrisk), (Pgeom, steergeom, biasgeom) = initializebothproblems(x0,xf,stanza,obstacles,parameters,maxstep,safetyfactor=1.1)

## solve both problems
radiusrisk(x) = 0.2
radiusgeom(x) = 0.5
rrtstar!(Prisk, max_sample_count=samples, r=radiusrisk, goal_bias=biasrisk, steering_eps=steerrisk)
rrtstar!(Pgeom, max_sample_count=samples, r=radiusgeom, goal_bias=biasgeom, steering_eps=steergeom)

##

probriskH2, probriskH3 = MCsimulationH2H3(Prisk,5000)
probgeomH2, probgeomH3 = MCsimulationH2H3(s->pathfunction(s,Pgeom),Prisk.bvp.cost,5000)


##
plotboth(Prisk,Pgeom)