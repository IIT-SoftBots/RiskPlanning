"""
Initialize the problem with the given parameters. If parameters_obst==nothing, create geometric problem, 
else
    
    - Int: generate that number of obstacles inside the given statespace and create riskproblem.
    - Tuple(Int,Float64): generate Int number of obstacles with Float64 maxradius.
    - Tuple(Int,Float64,Float64): generate Int number of obstacles with Float64 maxradius and Float64 maxseverity.
"""
function initializeproblem(x0,xf,stanza,obstacles,parameters_obst,maxstep=0.3; goalbias = 0.05, scaling = 5e-2)

    dim = length(x0)

    statespace = BoundedStateSpace(stanza)
    collisioncheck = DiscreteCollisionChecker(obstacles)
    goal = GoalState(xf)

    @infiltrate

    @assert is_free_state(collisioncheck,x0)    "Initial State not feasible"
    @assert is_free_state(collisioncheck,xf)    "Goal State not feasible"

    params = obstaclesornothing(statespace,collisioncheck,dim,parameters_obst, scaling = scaling)
    problem = isnothing(params) ? createsteering(dim,maxstep) : createsteering(dim,maxstep,params...)

    steer_eps = isa(problem,RiskRRT.RiskCosts) ? 0.2 : 0.5

    return MPProblem(statespace, problem, x0, goal, collisioncheck), steer_eps, goalbias
end

function initializebothproblems(x0,xf,stanza,obstacles,parameters_obst,maxstep;safetyfactor=1.0)
    
    dim = length(x0)

    Prisk, steerrisk, biasrisk = initializeproblem(x0,xf,stanza,obstacles,parameters_obst,maxstep)

    geomproblem = createsteering(dim,maxstep)
    moreobstacles = [Ball(x,r.*safetyfactor) for (x,r) in zip(Prisk.bvp.cost.xp, Prisk.bvp.cost.r)]
    newobsta = [obstacles; moreobstacles]

    Pgeom, steergeom, biasgeom = initializeproblem(x0,xf,stanza,newobsta,nothing)

    return ((Prisk, steerrisk, biasrisk), (Pgeom, steergeom, biasgeom))
end

function obstaclesornothing(statespace,collisioncheck,dim,parameters; scaling = 1e-2)
    if isnothing(parameters)
        return nothing
    else
        return uncertainobstacles(statespace,collisioncheck,dim,parameters...,scaling=scaling)
    end
end


function uncertainobstacles(statespace,collisioncheck,dim::Int,obst::Int;scaling=1e-2)
    xp = MVector(map(x -> rand_free_state(collisioncheck,statespace), 1:obst)...)
    sigma = MVector(map(x -> SMatrix{dim,dim}(x * x' * scaling .* rand(collect(1:5))+I(dim).*scaling*1e-2), [randn(dim, dim) for _ in 1:obst])...)
    return (xp,sigma)
end 

function uncertainobstacles(statespace,collisioncheck,dim::Int,obst::Nothing;scaling=1e-2)
    return nothing
end 

function uncertainobstacles(statespace,collisioncheck,dim::Int,obst::AbstractVector{T};scaling=1e-2) where {T<:AbstractVector}
    @warn "Not implemented"
end

function uncertainobstacles(statespace,collisioncheck,dim::Int,obst::AbstractVector{T},sigmas::AbstractVector{S}) where {T<:AbstractVector,S<:AbstractMatrix}
    @warn "Not implemented"
end


function uncertainobstacles(statespace,collisioncheck,dim::T,obst::T,maxradius::F;scaling=1e-2) where {T,F}
    xp = MVector(map(x -> rand_free_state(collisioncheck,statespace), 1:obst)...)
    sigma = MVector(map(x -> SMatrix{dim,dim}(x * x' * scaling .* rand(collect(1:5))+I(dim).*scaling*1e-2), [randn(dim, dim) for _ in 1:obst])...)
    radiuses = MVector(map(x -> rand(Uniform(maxradius/4,maxradius)), 1:obst)...) 
    #should probably implement a check to see if the nominal balls are intersecting
    return (xp,sigma,radiuses)
end

function uncertainobstacles(statespace,collisioncheck,dim::T,obst::T,maxradius::F,maxseverity::F;scaling=1e-2) where {T,F}
    xp = MVector(map(x -> rand_free_state(collisioncheck,statespace), 1:obst)...)
    sigma = MVector(map(x -> SMatrix{dim,dim}(x * x' * scaling .* rand(collect(1:5))+I(dim).*scaling*1e-2), [randn(dim, dim) for _ in 1:obst])...)
    radiuses = MVector(map(x -> rand(Uniform(maxradius/4,maxradius)), 1:obst)...) 
    severities = MVector(map(x -> rand(Uniform())*maxseverity, 1:obst)...)
    #should probably implement a check to see if the nominal balls are intersecting
    return (xp,sigma,radiuses,severities)
end

function checkplacedball(c,r,collisioncheck)
    @warn "Not implemented"
end


createsteering(dim::Int,controlbound::Float64,xp,sigma,radiuses,severity) = RDRiskSteering(xp, sigma, radiuses, severity, controlbound)
createsteering(dim::Int,controlbound::Float64,xp,sigma,radiuses) = RDProbSteering(xp, sigma, radiuses, controlbound)
createsteering(dim::Int,controlbound::Float64,xp,sigma) = RDSteering(xp, sigma, controlbound)
createsteering(dim::Int,controlbound::Float64) = GeometricSteering(dim,controlbound)

createbothsteering(dim::Int,controlbound,xp,sigma,radiuses,severity) = (GeometricSteering(dim,controlbound)RDRiskSteering(xp, sigma, radiuses, severity, controlbound))
createbothsteering(dim::Int,controlbound,xp,sigma,radiuses) = (GeometricSteering(dim,controlbound),RDRiskSteering(xp, sigma, radiuses, controlbound))
createbothsteering(dim::Int,controlbound,xp,sigma) = (GeometricSteering(dim,controlbound),RDSteering(xp, sigma, controlbound))