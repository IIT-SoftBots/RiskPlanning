includet("miscutils.jl")
includet("initializationutils.jl")
## Simulation from graphs

"""
Montecarlo simulation for both H2 and H3. Can be called both with the problem (so our problem with RD/Prob/Risk)
    and with the path function (so with the path given by the normal inflated RRT*)
"""
function MCsimulationH2H3(trajectoryfun, uncertainobjects::RiskCosts{N,T}, Ns::Int, Nd::Int=5000) where {N,T}

    srange = LinRange(0, 1, Nd)

    trajectory = trajectoryfun.(srange)

    checkH2() = checkcollisionH2(trajectory, uncertainobjects)
    checkH3() = checkcollisionH3(trajectory, uncertainobjects)

    collH2 = ThreadsX.sum(checkH2() for i in 1:Ns)
    collH3 = ThreadsX.sum(checkH3() for i in 1:Ns)

    return (collH2 / Ns, collH3 / Ns)
end

MCsimulationH2H3(motionproblem::MPProblem, Ns, Nd=(length(getpathpoints(motionproblem)) - 1) * 10) = MCsimulationH2H3(x -> pathfunction(x, motionproblem), motionproblem.bvp.cost, Ns, Nd)


"""
Sample trajectory conditional on the fact that the robot has not collided at the step before.
Moreover remember that the obstacles are all independent of eachother -> sample again only the ones that failed the condition
"""
function checkcollisionH2(trajectory, uncertainobjects::RiskCosts)
    # Symmetric needed here cause if the matrix isn't EXACTLY hermitian, then the algorithm starts bitching
    #Main.@infiltrate
    dist = [MvNormal(x, y) for (x, y) in zip(uncertainobjects.xp, Symmetric.(uncertainobjects.Σ))]

    for i in eachindex(trajectory)
        sampledpoints = rand.(dist)

        if i > 1
            deltaprev = sampledpoints .- Ref(trajectory[i-1])
            collidedprev = norm.(deltaprev) .<= uncertainobjects.r
            while i < lastindex(trajectory) && any(collidedprev)
                sampledpoints[collidedprev] .= rand.(dist[collidedprev])
                #Sample and change (check all, else the vector is of variable size and fuckery happens) only the ones that actually collided (independent obstacles)
                deltaprev = sampledpoints .- Ref(trajectory[i-1])
                collidedprev = norm.(deltaprev) .<= uncertainobjects.r
            end
        end
        delta = sampledpoints .- Ref(trajectory[i]) #Ref makes the vector act as a scalar for broadcasting
        if any(norm.(delta) .<= uncertainobjects.r)
            return 1
        end
    end
    return 0
end

function checkcollisionH3(trajectory, uncertainobjects::RiskCosts)

    dist = [MvNormal(x, y) for (x, y) in zip(uncertainobjects.xp, Symmetric.(uncertainobjects.Σ))]

    sampledpoints = rand.(dist)
    if any(norm.(sampledpoints .- permutedims(trajectory)) .<= uncertainobjects.r)
        return 1
    end
    return 0
end

"""
Function which takes the environment, the deterministic and the partially known obstacles and internally construct both the geometric and the probability problem and then 
runs the montecarlo simulation. The geometric problem has a safety factor.
"""
function MCwithsameenvironment(x0, xf, stanza, obstacles, problem::SteeringBVP{SingleIntegratorDynamics{N},<:RDProb{N,T},<:Any,<:Any}, samples, Ntrials=4000; safetyfactor=1.1) where {N,T}

    costrrisk(x) = 0.2
    costrgeom(x) = 0.3

    (Prisk, steerrisk, biasrisk), (Pgeom, steergeom, biasgeom) = initializebothproblems(x0, xf, stanza, obstacles, problem, safetyfactor=safetyfactor)

    rrtstar!(Prisk, max_sample_count=samples, r=costrrisk, goal_bias=biasrisk, steering_eps=steerrisk)
    @assert Prisk.status == :solved "RD-RRT* hasn't found a solution. Check the defined environment."
    rrtstar!(Pgeom, max_sample_count=samples, r=costrgeom, goal_bias=biasgeom, steering_eps=steergeom)
    @assert Pgeom.status == :solved "Deterministic RRT* hasn't found a solution. Check the defined environment feasibility."

    println("Both problems solved, starting MC simulation.")

    trajectory(s) = pathfunction(s, Pgeom)
    Ndiscrg = (length(getpathpoints(Pgeom)) - 1) * 15

    probriskH2, probriskH3 = MCsimulationH2H3(Prisk, Ntrials)
    probgeomH2, probgeomH3 = MCsimulationH2H3(trajectory, Prisk.bvp.cost, Ntrials, Ndiscrg)

    return (((Prisk, steerrisk, biasrisk), probriskH2, probriskH3), ((Pgeom, steergeom, biasgeom), probgeomH2, probgeomH3))
end

function MCwithsameenvironment_multiple(x0, xf, stanza, obstacles, problem::SteeringBVP{SingleIntegratorDynamics{N},<:RDProb{N,T},<:Any,<:Any}, samples; safetyrange=LinRange(1.05, 3.0, 15), Ntrials=4000) where {N,T}

    costrrisk(x) = 0.2
    ls = length(safetyrange)
    (Prisk, steerrisk, biasrisk), (Pgeomarray, steergeom, biasgeom) = createmultiplegeomsandprob(x0, xf, stanza, obstacles, problem, safetyrange)

    rrtstar!(Prisk, max_sample_count=samples, r=costrrisk, goal_bias=biasrisk, steering_eps=steerrisk)
    probriskH2, probriskH3 = MCsimulationH2H3(Prisk, Ntrials)

    #initialize with more than one, so the ones that go unmodified can be distinguished -> unfeasible problems will have 1000% probability of collision
    probgeomarrayH2 = ones(ls) .* 10.0
    probgeomarrayH3 = ones(ls) .* 10.0

    for i in eachindex(safetyrange)
        if isassigned(Pgeomarray, i)  # the problems costructor initialize the array as undef, so if it wasn't defined it means
            rrtstar!(Pgeomarray[i], max_sample_count=samples, goal_bias=biasgeom, steering_eps=steergeom)
            if Pgeomarray[i].status == :solved
                println("Simulating MC $i")
                trajectory(s) = pathfunction(s, Pgeomarray[i])
                Ndiscrg = (length(getpathpoints(Pgeomarray[i])) - 1) * 15
                probgeomarrayH2[i], probgeomarrayH3[i] = MCsimulationH2H3(trajectory, Prisk.bvp.cost, Ntrials, Ndiscrg)
            else
                println("Geometric RRT* with $(safetyrange[i]) didn't find any solution. Breaking loop as higher safety factors will result in the same thing.")
                break
            end
        else
            println("Geometric Problem couldn't be initialized with $(safetyrange[i]). Breaking loop as higher safety factors will result in the same thing.")
            break
        end
    end

    return (((Prisk, steerrisk, biasrisk), probriskH2, probriskH3), ((Pgeomarray, steergeom, biasgeom), probgeomarrayH2, probgeomarrayH3))
end

function MCtupleandsingle(Ptuple, Psingle, problem, Ntrials=5000)

    PsingleH2, PsingleH3 = MCsimulationH2H3(x -> pathfunction(x, Psingle), problem.cost, Ntrials)

    PtupleH2 = zeros(length(Ptuple))
    PtupleH3 = zeros(length(Ptuple))

    for i in eachindex(Ptuple)
        PtupleH2[i], PtupleH3[i] = MCsimulationH2H3(x -> pathfunction(x, Ptuple[i]), problem.cost, Ntrials)
    end

    return ((PtupleH2, PtupleH3), (PsingleH2, PsingleH3))

end