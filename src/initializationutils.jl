# Sto file è una merda ma vabbè

"""
Initialize the problem with the given parameters. If parameters_obst==nothing, create geometric problem, 
else
    
    - Int: generate that number of obstacles inside the given statespace and create riskproblem.
    - Tuple(Int,Float64): generate Int number of obstacles with Float64 maxradius.
    - Tuple(Int,Float64,Float64): generate Int number of obstacles with Float64 maxradius and Float64 maxseverity.
"""
function initializeproblem(x0, xf, stanza, obstacles, parameters_obst, maxstep=0.3; goalbias=0.05, scaling=5e-2, ishybrid=false)

    dim = length(x0)

    statespace = BoundedStateSpace(stanza)
    collisioncheck = DiscreteCollisionChecker(obstacles)
    goal = GoalState(xf)

    @assert is_free_state(collisioncheck, x0) "Initial State not feasible"
    @assert is_free_state(collisioncheck, xf) "Goal State not feasible"

    if ishybrid
        parameters_obst = (parameters_obst..., ishybrid)
    end

    params = obstaclesornothing(statespace, collisioncheck, dim, parameters_obst, scaling=scaling)
    problem = isnothing(params) ? createsteering(dim, maxstep) :
              (ishybrid ? createsteering(ishybrid, maxstep, params...) : createsteering(dim, maxstep, params...))


    steer_eps = isa(problem.cost, RiskCosts) ? 0.2 : 0.3

    return MPProblem(statespace, problem, x0, goal, collisioncheck), steer_eps, goalbias
end
"""
Initialize the problem without randomly placing studd, but from an already defined steeringproblem (RDProbSteering).
"""
function initializeproblem(x0, xf, stanza, obstacles, problem::SteeringBVP; goalbias=0.05)

    statespace = BoundedStateSpace(stanza)
    collisioncheck = DiscreteCollisionChecker(obstacles)
    goal = GoalState(xf)

    @assert is_free_state(collisioncheck, x0) "Initial State not feasible"
    @assert is_free_state(collisioncheck, xf) "Goal State not feasible"

    steer_eps = isa(problem.cost, RiskCosts) ? 0.2 : 0.3

    return MPProblem(statespace, problem, x0, goal, collisioncheck), steer_eps, goalbias
end

"""
Initialize both the risk and the geometric problem with the same environment. Get expected obstacles from Prisk and 
make these deterministic from Pgeom by inflating these by a safety factor.
"""
function initializebothproblems(x0, xf, stanza, obstacles, parameters_obst, maxstep; safetyfactor=1.0, ishybrid=false)

    Prisk, steerrisk, biasrisk = initializeproblem(x0, xf, stanza, obstacles, parameters_obst, maxstep, ishybrid=ishybrid)

    moreobstacles = [Ball(x, r .* safetyfactor) for (x, r) in zip(Prisk.bvp.cost.xp, Prisk.bvp.cost.r)]
    newobsta = [obstacles; moreobstacles]

    Pgeom, steergeom, biasgeom = initializeproblem(x0, xf, stanza, newobsta, nothing)

    return ((Prisk, steerrisk, biasrisk), (Pgeom, steergeom, biasgeom))
end

"""
Initialize both the risk and the geometric problem with the same environment. Get expected obstacles from Prisk and 
make these deterministic from Pgeom by inflating these by a safety factor. This time with an already determined steeringproblem.
"""
function initializebothproblems(x0, xf, stanza, obstacles, problem::SteeringBVP{SingleIntegratorDynamics{N},<:RDProb{N,T},<:Any,<:Any}; safetyfactor=1.0, ishybrid=false) where {N,T}

    Prisk, steerrisk, biasrisk = initializeproblem(x0, xf, stanza, obstacles, problem)

    moreobstacles = [Ball(x, r .* safetyfactor) for (x, r) in zip(Prisk.bvp.cost.xp, Prisk.bvp.cost.r)]
    newobsta = [obstacles; moreobstacles]

    Pgeom, steergeom, biasgeom = initializeproblem(x0, xf, stanza, newobsta, nothing)

    return ((Prisk, steerrisk, biasrisk), (Pgeom, steergeom, biasgeom))
end

"""
Initialize multiple hybrid problems with a range of λs + a geometric problem.
"""
function createmultiplehybridsandgeom(x0, xf, stanza, obstacles, parameters_obst, lambdas, maxstep; safetyfactor=1.1, scaling=5e-2)

    dim = length(x0)

    statespace = BoundedStateSpace(stanza)
    collisioncheck = DiscreteCollisionChecker(obstacles)
    goal = GoalState(xf)

    @assert is_free_state(collisioncheck, x0) "Initial State not feasible"
    @assert is_free_state(collisioncheck, xf) "Goal State not feasible"

    parameters_obst = (parameters_obst..., 0.1, true)

    params = obstaclesornothing(statespace, collisioncheck, dim, parameters_obst, scaling=scaling)
    params = (params[1:end-1])
    problemarray = Vector{MPProblem}(undef, length(lambdas))

    for (i, λ) ∈ enumerate(lambdas)

        problem = createsteering(true, maxstep, params..., λ)
        problemarray[i] = MPProblem(statespace, problem, x0, goal, collisioncheck)

    end

    moreobstacles = [Ball(x, r .* safetyfactor) for (x, r) in zip(problemarray[1].bvp.cost.xp, problemarray[1].bvp.cost.r)]
    newobsta = [obstacles; moreobstacles]

    Pgeom, steergeom, biasgeom = initializeproblem(x0, xf, stanza, newobsta, nothing)


    return (Pgeom, steergeom, biasgeom), (problemarray, 0.2, 0.05)

end

function createmultiplehybridsandgeom(x0, xf, stanza, obstacles, problem, lambdas, maxstep; safetyfactor=1.1, scaling=5e-2)

    dim = length(x0)
    problemarray = Vector{MPProblem}(undef, length(lambdas))
    steer = 0
    bias = 0
    for (i, λ) in enumerate(lambdas)

        problemh = createsteering(problem, λ, maxstep)
        problemarray[i], steer, bias = initializeproblem(x0, xf, stanza, obstacles, problemh)

    end

    moreobstacles = [Ball(x, r .* safetyfactor) for (x, r) in zip(problemarray[1].bvp.cost.xp, problemarray[1].bvp.cost.r)]
    newobsta = [obstacles; moreobstacles]

    Pgeom, steergeom, biasgeom = initializeproblem(x0, xf, stanza, newobsta, nothing)

    return (Pgeom, steergeom, biasgeom), (problemarray, steer, bias)

end

"""
Initialize the risk problem and an array of geom problems with varying safety factors. Both with an already defined steering and randomly.
"""
function createmultiplegeomsandprob(x0, xf, stanza, obstacles, problem::SteeringBVP{SingleIntegratorDynamics{N},<:RDProb{N,T},<:Any,<:Any}, safetyrange) where {N,T}

    Prisk, steerrisk, biasrisk = initializeproblem(x0, xf, stanza, obstacles, problem)

    Pgeomarray = Vector{MPProblem}(undef, length(safetyrange))
    steergeom = 0
    biasgeom = 0
    for (i, saf) in enumerate(safetyrange)

        moreobstacles = [Ball(x, r .* saf) for (x, r) in zip(Prisk.bvp.cost.xp, Prisk.bvp.cost.r)]
        newobsta = [obstacles; moreobstacles]

        try
            Pgeomarray[i], steergeom, biasgeom = initializeproblem(x0, xf, stanza, newobsta, nothing)
        catch e
            println(e, " Problem with $saf safety error (and bigger) makes initial or final state unfeasible.")
            break
        end

    end


    return ((Prisk, steerrisk, biasrisk), (Pgeomarray, steergeom, biasgeom))

end

## Place deterministic obstacles randomly


## Either return tuple of parameters or just give nothing

function obstaclesornothing(statespace, collisioncheck, dim, parameters; scaling=1e-2)
    if isnothing(parameters)
        return nothing
    else
        return uncertainobstacles(statespace, collisioncheck, dim, parameters..., scaling=scaling)
    end
end

## Initialize parameters to crete the problem: uncertain obstacles (mean and covariance) + radiuses + severities + lambdas and combination of these 

# Just mean and covariance
function uncertainobstacles(statespace, collisioncheck, dim::Int, obst::Int; scaling=1e-2)
    xp = MVector(map(x -> rand_free_state(collisioncheck, statespace), 1:obst)...)
    sigma = MVector(map(x -> SMatrix{dim,dim}(x * scaling .* rand(collect(1:5)) + I(dim) .* scaling * 1e-2), [decent_covariance(dim) for _ in 1:obst])...)
    return (xp, sigma)
end

# Also random radiuses
function uncertainobstacles(statespace, collisioncheck, dim::T, obst::T, maxradius::F; scaling=1e-2) where {T,F}
    xp = MVector(map(x -> rand_free_state(collisioncheck, statespace), 1:obst)...)
    sigma = MVector(map(x -> SMatrix{dim,dim}(x * scaling .* rand(collect(1:5)) + I(dim) .* scaling * 1e-2), [decent_covariance(dim) for _ in 1:obst])...)
    radiuses = MVector(map(x -> rand(Uniform(maxradius / 6, maxradius)), 1:obst)...)
    #should probably implement a check to see if the nominal balls are intersecting
    return (xp, sigma, radiuses)
end

# Random severities
function uncertainobstacles(statespace, collisioncheck, dim::T, obst::T, maxradius::F, maxseverity::F; scaling=1e-2) where {T,F}

    xp, sigma, radiuses = unertainobstacles(statespace, collisioncheck, dim, obst, maxradius, scaling=scaling)
    severities = MVector(map(x -> rand(Uniform()) * maxseverity, 1:obst)...)
    #should probably implement a check to see if the nominal balls are intersecting
    return (xp, sigma, radiuses, severities)
end

# Hybrid case 
function uncertainobstacles(statespace, collisioncheck, dim::T, obst::T, maxradius::F, lambda::F, hybrid::Bool; scaling=1e-2) where {T,F}
    xp, sigma, radiuses = unertainobstacles(statespace, collisioncheck, dim, obst, maxradius, scaling=scaling)
    #should probably implement a check to see if the nominal balls are intersecting
    return (xp, sigma, radiuses, lambda)
end

uncertainobstacles(statespace, collisioncheck, dim::T, obst::T, maxradius::F,
    hybrid::Bool; scaling=1e-2) where {T,F} = uncertainobstacles(statespace, collisioncheck, dim, obst, maxradius, lambda, hybrid, scaling=scaling)

# Stuff still not implemented 

function uncertainobstacles(statespace, collisioncheck, dim::Int, obst::Nothing; scaling=1e-2)
    return nothing
end

function uncertainobstacles(statespace, collisioncheck, dim::Int, obst::AbstractVector{T}; scaling=1e-2) where {T<:AbstractVector}
    @warn "Not implemented"
end

function uncertainobstacles(statespace, collisioncheck, dim::Int, obst::AbstractVector{T}, sigmas::AbstractVector{S}) where {T<:AbstractVector,S<:AbstractMatrix}
    @warn "Not implemented"
    ##TODO
end

# Maybe implement check on ball placement

function checkplacedball(c, r, collisioncheck)
    @warn "Not implemented"
    ##TODO
end

## Just create steering with one function that dispatches based on the parameters given

createsteering(dim::Bool, controlbound::Float64, xp, sigma, radiuses, λ) = HybridSteering(xp, sigma, radiuses, λ, controlbound)
createsteering(dim::Int, controlbound::Float64, xp, sigma, radiuses, severity) = RDRiskSteering(xp, sigma, radiuses, severity, controlbound)
createsteering(dim::Int, controlbound::Float64, xp, sigma, radiuses) = RDProbSteering(xp, sigma, radiuses, controlbound)
createsteering(dim::Int, controlbound::Float64, xp, sigma) = RDSteering(xp, sigma, controlbound)
createsteering(dim::Int, controlbound::Float64) = GeometricSteering(dim, controlbound)
createsteering(bvp::SteeringBVP, lambda::T, controlbound::T) where {T<:Number} = HybridSteering(bvp.cost.xp, bvp.cost.Σ, bvp.cost.r, lambda, controlbound)

createbothsteering(dim::Int, controlbound, xp, sigma, radiuses, severity) = (GeometricSteering(dim, controlbound)RDRiskSteering(xp, sigma, radiuses, severity, controlbound))
createbothsteering(dim::Int, controlbound, xp, sigma, radiuses) = (GeometricSteering(dim, controlbound), RDRiskSteering(xp, sigma, radiuses, controlbound))
createbothsteering(dim::Int, controlbound, xp, sigma) = (GeometricSteering(dim, controlbound), RDSteering(xp, sigma, controlbound))