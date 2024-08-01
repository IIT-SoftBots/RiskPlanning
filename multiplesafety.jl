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
##
tuplegeom = load_object("./data/safety/rrtstar/2024-07-25T16/tuple_Geom_6people_5000samples_1.0euclbound_0.05goalbias_0.2probbound.jld2")
tuplerisk = load_object("./data/safety/rrtstar/2024-07-25T16/tuple_Prob_6people_5000samples_1.0euclbound_0.05goalbias_0.2probbound.jld2")
safetyrange = LinRange(1.05, 3.0, 15)

##

PtuplegeomRD = ones(length(tuplegeom[3])) .* 10

for i in eachindex(PtuplegeomRD)
    if tuplegeom[1][1][i].status == :solved
        PtuplegeomRD[i] = last(getprobfromgeom(tuplegeom[1][1][i], probsteering))
    end
end

## Plots
using LaTeXStrings
#fsize = 30
plot_font = "Computer Modern"
default(fontfamily=plot_font, framestyle=:box, label=nothing, grid=false)
scalefontsizes(1.6)
##

plottone = plotallsafetyandprob(tuplegeom[1][1], tuplerisk[1][1], safetyrange)#, ColorSchemes.winter)

##

saveboth(tuplegeom, tuplerisk, length(probsteering.cost.xp), samples, probsteering.constraints.b, tuplerisk[1][2], tuplerisk[1][3], plottone, "./data/safety", "./images/safety", name="tuple_")