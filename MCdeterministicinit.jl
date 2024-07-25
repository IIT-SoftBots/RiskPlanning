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

includet("deterministicscenario.jl")

## simulate

tuplerisk, tuplegeom = MCwithsameenvironment(x0, xf, stanza, obstacles, probsteering, samples)

## plot

plottot = plotbothwithprob(tuplerisk[1][1], tuplegeom[1][1])