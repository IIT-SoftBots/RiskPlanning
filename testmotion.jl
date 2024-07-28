using LinearAlgebra, ColorSchemes, JLD2
using Random, Distributions
using RiskRRT, MotionPlanning, DifferentialDynamicsModels
using ThreadsX
using Plots
using Dates

includet.("./src/" .* readdir("src"))
save = false

## Fix seed 

Random.seed!(rngseed);
#= 
stanza = AxisAlignedBox(zeros(dim), [8.5 5.0])
x0 = @SVector[1.0, 4.0]
xf = @SVector[8.0, 2.0]
obstacles = StateSpaceObstacle.([AxisAlignedBox([2.5 2.0], [3.0 5.0]); AxisAlignedBox([3.5 0.0], [4.5 3.0]); AxisAlignedBox([5.0 2.5], [6.75 4.75]); AxisAlignedBox([5.0 0.0], [8.0 1.5])])
lp = 6
maxradius = 0.3
parameters = (lp, maxradius)    # together with ishybrid decides what problem gets created
#= λ = 0.01
parameters = (lp, maxstep, λ) =#
ishybrid = false
maxstep = 0.5

P, steering, bias = initializeproblem(x0, xf, stanza, obstacles, parameters, maxstep, ishybrid=ishybrid) =#
##
includet("./deterministicscenario.jl")
P, steering, bias = initializeproblem(x0, xf, stanza, obstacles, probsteering)
#Pgeom, steergeom, biasgeom = initializeproblem(x0, xf, stanza, obstacles, nothing)
#P, steering, bias = initializeproblem(x0, xf, stanza, obstacles, risksteering2)

##
if rrtchoice
    constradius(x) = 0.5
    rrtstar!(P, max_sample_count=samples, r=constradius, goal_bias=bias, steering_eps=steering)
else
    rrt!(P, max_sample_count=samples, goal_bias=bias, steering_eps=steering, stopifgoal=skipsamples)
end
##
MCH2, MCH3 = MCsimulationH2H3(P, 5000)
MCtuple = (MCH2, MCH3)
PcostRD = last(getprobfromgeom(P, probsteering))
## Plots

if haskey(P.solution.metadata, :solution_nodes)
    plotted = plotall(P)
end
display(plotted)

## Save

if save
    savesingleproblem(P, length(xp), samples, true, P.bvp.constraints.b, steering, bias, plotted, MCtuple, name="Risk2")
end
display(plotted)