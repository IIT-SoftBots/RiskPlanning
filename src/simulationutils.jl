includet("miscutils.jl")
## Simulation from graphs

"""
Montecarlo simulation for both H2 and H3. Can be called both with the problem (so our problem with RD/Prob/Risk)
    and with the path function (so with the path given by the normal inflated RRT*)
"""
function MCsimulationH2H3(trajectory,uncertainobjects::RiskCosts{N,T},Ns::Int,Nd::Int=5000) where {N,T}

    srange = LinRange(0,1,Nd)
    collH2 = ThreadsX.sum(checkcollisionH2(trajectory,uncertainobjects,srange) for i in 1:Ns)
    collH3 = ThreadsX.sum(checkcollisionH3(trajectory,uncertainobjects,srange) for i in 1:Ns)

    return (collH2/Ns,collH3/Ns)
end

MCsimulationH2H3(motionproblem::MPProblem,Ns,Nd=5000) = MCsimulationH2H3(x -> pathfunction(x,motionproblem),motionproblem.bvp.cost,Ns,Nd)


"""
Sample trajectory conditional on the fact that the robot has not collided at the step before.
Moreover remember that the obstacles are all independent of eachother -> sample again only the ones that failed the condition
"""
function checkcollisionH2(trajectory,uncertainobjects::RiskCosts,srange)

    dist = [MvNormal(x, y) for (x, y) in zip(uncertainobjects.xp, uncertainobjects.Σ)]

    for (i,s) in enumerate(srange)
        sampledpoints = rand.(dist)

        if s>0.0
            deltaprev = sampledpoints.-Ref(trajectory(srange[i-1]))
            collidedprev = norm.(deltaprev).<= uncertainobjects.r
            while s<1.0 && any(collidedprev)
                sampledpoints[collidedprev] .= rand.(dist[collidedprev]) 
                #Sample and change (check all, else the vector is of variable size and fuckery happens) only the ones that actually collided
                deltaprev = sampledpoints.-Ref(trajectory(srange[i-1]))
                collidedprev = norm.(deltaprev).<= uncertainobjects.r
            end
        end
        #@infiltrate
        delta = sampledpoints.-Ref(trajectory(s)) #Ref makes the vector act as a scalar for broadcasting
        if any(norm.(delta).<= uncertainobjects.r)
            return 1
        end
    end
    return 0
end

function checkcollisionH3(trajectory,uncertainobjects::RDProb,srange)

    dist = [MvNormal(x, y) for (x, y) in zip(uncertainobjects.xp, uncertainobjects.Σ)]

    sampledpoints = rand.(dist)
    trajpoints = trajectory.(srange)
#    @infiltrate
    if any(norm.(sampledpoints.-permutedims(trajpoints)).<= uncertainobjects.r)
        return 1
    end
    return 0
end

"""
Function which takes the environment, the deterministic and the partially known obstacles and internally construct both the geometric and the probability problem and then 
runs the montecarlo simulation. The geometric problem has a safety factor.
"""
function MCwithsameenvironment()
    
    MCsimulationH2H3(trajectory,uncertainobjects::RiskCosts{N,T},Ns::Int)
    MCsimulationH2H3(trajectory,uncertainobjects::RiskCosts{N,T},Ns::Int)
end