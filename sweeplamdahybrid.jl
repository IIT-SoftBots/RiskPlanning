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

##Load if needed
tuplegeom = load_object("./data/hybridsweep/rrtstar/2024-07-25T14/Geom_6people_5000samples_0.3euclbound_0.05goalbias_0.3probbound.jld2")
tuplehybridarray = load_object("./data/hybridsweep/rrtstar/2024-07-25T14/Prob_6people_5000samples_0.3euclbound_0.05goalbias_0.3probbound.jld2")


hybridsolutions = [tuplehybridarray[i].solution.metadata[:solution_nodes][2:end] for i in eachindex(tuplehybridarray)]
hybridpoints = [tuplehybridarray[i].graph[hybridsolutions[i]] for i in eachindex(hybridsolutions)]
hybridlength = [cumsum(norm.(hybridpoints[i][2:end]-hybridpoints[i][1:end-1])) for i in eachindex(hybridpoints)]
#last.(hybridlength)

##

plotted = plotallhybridandgeom(tuplehybridarray, tuplegeom)
saveboth(tuplegeom, tuplehybridarray, 6, samples, 0.3, 0.3, 0.05, plotted, "./data/hybridsweep", "./images/hybridsweep", name="hybridsweep")
((PtuplehybH2, PtuplehybH3), (PgeomH2, PgeomH3)) = MCtupleandsingle(tuplehybridarray, tuplegeom, probsteering)
##
PtuplehybRD = zeros(length(PtuplehybH2))
PgeomRD = last(getprobfromgeom(tuplegeom, probsteering))

for i in eachindex(PtuplehybH2)
    PtuplehybRD[i] = last(getprobfromgeom(tuplehybridarray[i], probsteering))
end

## Plots 

using LaTeXStrings
#fsize = 30
plot_font = "Computer Modern"
default(fontfamily=plot_font, framestyle=:box, label=nothing, grid=false)
scalefontsizes(1.6)
##
#plotted = plotallhybridandgeom(tuplehybridarray[1], tuplegeom[1])
indh = 6

plotted = plotall(tuplehybridarray[indh])
savesingleproblem(tuplehybridarray[indh], 6, samples, true, tuplehybridarray[indh].bvp.constraints.b, 0.3, 0.05, plotted, (PtuplehybH2[indh], PtuplehybH3[indh]), name="Hyb$(round(λrange[indh],sigdigits=2))")
## MC simulations 



## Savestuff

saveboth(tuplegeom[1], tuplehybridarray[1], lp, samples, maxstep, tuplegeom[2], tuplegeom[3], plotted, "./data/hybridsweep", "./images/hybridsweep", name="hybridsweep")

##
