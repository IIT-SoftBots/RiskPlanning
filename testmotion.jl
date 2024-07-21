using LinearAlgebra, ColorSchemes, JLD2
using Random, Distributions
using RiskRRT, MotionPlanning
using ThreadsX
#using Makie
using Plots

includet.("./src/" .* readdir("src"))
save = false

## Fix seed 

Random.seed!(rngseed);

##

stanza = AxisAlignedBox(zeros(dim), [8.5 5.0])
x0 = @SVector[1.0, 4.0]
xf = @SVector[8.0, 2.0]
obstacles = StateSpaceObstacle.([AxisAlignedBox([2.5 2.0], [3.0 5.0]); AxisAlignedBox([3.5 0.0], [4.5 3.0]); AxisAlignedBox([5.0 2.5], [6.75 4.75]); AxisAlignedBox([5.0 0.0], [8.0 1.5])])
lp = 5
maxstep= 0.5
λ = 0.1
parameters = (lp,maxstep,λ)
ishybrid = true
maxstep = 0.3

P, steering, bias = initializeproblem(x0,xf,stanza,obstacles,parameters,maxstep,ishybrid=ishybrid)

##
if rrtchoice
    constradius(x) = 0.2
    rrtstar!(P, max_sample_count=samples, r=constradius, goal_bias=bias, steering_eps=steering)
else
    rrt!(P, max_sample_count=samples, goal_bias=bias, steering_eps=steering, stopifgoal=skipsamples)
end


## Plots

if haskey(P.solution.metadata, :solution_nodes)
    plotall(P)
end

## Save

if save
    savesingleproblem(P,lp,samples,maxstep,steering,bias)
end
display(p4)