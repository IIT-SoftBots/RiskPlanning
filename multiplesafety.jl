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

##

## simulate
safetyrange = LinRange(1.05, 3.0, 15)
tuplerisk, tuplegeom = MCwithsameenvironment_multiple(x0, xf, stanza, obstacles, probsteering, samples, safetyrange=safetyrange)
# output
#(((Prisk, steerrisk, biasrisk), probriskH2, probriskH3), ((Pgeomarray, steergeom, biasgeom), probgeomarrayH2, probgeomarrayH3))


## Plots

plottone = plotallsafetyandprob(tuplegeom[1][1], tuplerisk[1][1], safetyrange)

##

saveboth(tuplegeom, tuplerisk, length(probsteering.cost.xp), samples, probsteering.constraints.b, tuplerisk[1][2], tuplerisk[1][3], plottone, "./data/safety", "./images/safety", name="tuple_")