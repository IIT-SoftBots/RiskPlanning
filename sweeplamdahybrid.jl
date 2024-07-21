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
lp = 4
maxstep= 0.5
λrange = logrange(0.01,1.0,10)
parameters = (lp,maxstep)
maxstep = 0.3

tuplegeom, tuplehybridarray = createmultiplehybridsandgeom(x0,xf,stanza,obstacles,parameters,λrange,maxstep;safetyfactor = 1.1)

##

for i in 1:length(λrange)
    constradius(x) = 0.2
    rrtstar!(tuplehybridarray[1][i], max_sample_count=samples, r=constradius, goal_bias=tuplehybridarray[3], steering_eps=tuplehybridarray[2])
end
##
constradius(x) = 0.2
rrtstar!(tuplegeom[1], max_sample_count=samples, r=constradius, goal_bias=tuplegeom[3], steering_eps=tuplegeom[2])

## Plots 




## Savestuff