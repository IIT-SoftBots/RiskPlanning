using LinearAlgebra, ColorSchemes, JLD2, MKL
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
maxstep = 0.5
parameters = (lp, maxstep)
maxstep = 0.3

## 

index = 0
(Prisk, steerrisk, biasrisk), (Pgeom, steergeom, biasgeom) = initializebothproblems(x0, xf, stanza, obstacles, parameters, maxstep, safetyfactor=1.1)
while (index == 0) || (Prisk.status == :failed) || (Pgeom.status == :failed)
    index += 1
    if index == 1
        println("First trial")
    else
        println("Failed to solve both problems, this is trial #$index, reinitializing")
        (Prisk, steerrisk, biasrisk), (Pgeom, steergeom, biasgeom) = initializebothproblems(x0, xf, stanza, obstacles, parameters, maxstep, safetyfactor=1.1)
    end
    ## solve both problems
    radiusrisk(x) = 0.2
    radiusgeom(x) = 0.5
    rrtstar!(Prisk, max_sample_count=samples, r=radiusrisk, goal_bias=biasrisk, steering_eps=steerrisk)
    rrtstar!(Pgeom, max_sample_count=samples, r=radiusgeom, goal_bias=biasgeom, steering_eps=steergeom)
end
println("Both problems solved")

## Load already solved problems when you have those / get deterministic scenarios

probriskH2, probriskH3 = MCsimulationH2H3(Prisk, 5000)
probgeomH2, probgeomH3 = MCsimulationH2H3(s -> pathfunction(s, Pgeom), Prisk.bvp.cost, 5000)

tupleMCriskgeomH2H3 = ((probriskH2, probriskH3), (probgeomH2, probgeomH3))
save_object("./data/MC/rrtstar/tupleMCriskgeomH2H3.jld2", tupleMCriskgeomH2H3)

##
plotboth(Prisk, Pgeom)
plotted = plotbothwithprob(Prisk, Pgeom)

##
saveboth(Pgeom, Prisk, lp, samples, maxstep, steerrisk, biasrisk, plotted)