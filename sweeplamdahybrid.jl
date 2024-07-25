using LinearAlgebra, ColorSchemes, JLD2
using Random, Distributions
using RiskRRT, MotionPlanning, DifferentialDynamicsModels
using ThreadsX
#using Makie
using Plots
using Dates

includet.("./src/" .* readdir("src"))
save = false
#Fix seed 
Random.seed!(rngseed);

##

includet("deterministicscenario.jl")

λrange = logrange(0.0001, 1.0, 10)
maxstep = 0.3
lp = length(xp)

tuplegeom, tuplehybridarray = createmultiplehybridsandgeom(x0, xf, stanza, obstacles, probsteering, λrange, maxstep; safetyfactor=1.1)

##

for i in 1:length(λrange)
    constradius(x) = 0.2
    rrtstar!(tuplehybridarray[1][i], max_sample_count=samples, r=constradius, goal_bias=tuplehybridarray[3], steering_eps=tuplehybridarray[2])
    println("Problem $i completed with status $(tuplehybridarray[1][i].status)")
end
##
rrtstar!(tuplegeom[1], max_sample_count=samples * 4, goal_bias=tuplegeom[3], steering_eps=tuplegeom[2])

## Plots 



plotted = plotallhybridandgeom(tuplehybridarray[1], tuplegeom[1])


## Savestuff

saveboth(tuplegeom[1], tuplehybridarray[1], lp, samples, maxstep, tuplegeom[2], tuplegeom[3], plotted, "./data/hybridsweep", "./images/hybridsweep", name="hybridsweep")

##
