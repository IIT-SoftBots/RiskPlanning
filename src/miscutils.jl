## Parse the solution

getcostall(solution::MPSolution) = getindex.(solution.metadata[:node_info].main, :cost_to_come)
getcostall(problem::MPProblem) = getcostall(problem.solution)

function getannotations(solution::MPSolution, size::Int=40)
    #text.(trunc.(getindex.(solution.metadata[:node_info].main, :cost_to_come), digits=4), pointsize=size, color=:black)
    string.(trunc.(getindex.(solution.metadata[:node_info].main, :cost_to_come), digits=4))
end

## Helper function to print the graph

function printgraph(pp::MPSolution)
    for i in eachindex(pp.metadata[:node_info])
        println(pp.metadata[:node_info][i])
    end
end
printgraph(pp::MPProblem) = printgraph(pp.solution)

# function from solution
function getpathpoints(P::MPProblem)
    return unique(P.graph[P.solution.metadata[:solution_nodes]])
end

function getprobfromgeom(Pgeom::MPProblem, Prisk::MPProblem)
    points = getpathpoints(Pgeom)
    prob = Prisk.bvp.cost
    costarray = zeros(length(points) - 1)
    for i in 1:length(points)-1
        costarray[i] = prob(Pgeom.bvp.dynamics, points[i], points[i+1], 1.0)
    end
    return cumsum(costarray)
end

function getprobfromgeom(Pgeom::MPProblem, steering::SteeringBVP)
    points = getpathpoints(Pgeom)
    costarray = zeros(length(points) - 1)
    for i in 1:length(points)-1
        costarray[i] = steering.cost(Pgeom.bvp.dynamics, points[i], points[i+1], 1.0)
    end
    return cumsum(costarray)
end

function pathfunction(s, points)
    @assert (s >= 0.0) && (s <= 1.0)
    l = length(points) - 1
    del = 1.0 / l
    indx = floor(Int, s / del) #julia is one-based
    return indx == l ? points[end] : straightline(points[indx+1], points[indx+2], s - del * indx)
end
pathfunction(s, P::MPProblem) = pathfunction(s, getpathpoints(P))

function straightline(x0::T, xf::T, s::N) where {N,T}
    return x0 * (1.0 - s) + xf * s
end

logrange(start, stop, n) = exp10.(range(log10(start), log10(stop), length=n))

## generate decent covariance matrices 

function decent_covariance(n::Int, condition_number::Float64)
    # Generate random orthogonal matrix
    Q = qr(randn(n, n)).Q

    # Generate eigenvalues with controlled condition number
    λ_min = 1.0
    λ_max = condition_number
    λ = exp.(range(log(λ_min), log(λ_max), length=n))

    # Construct the covariance matrix
    Λ = Diagonal(λ)
    P = Q * Λ * Q'

    return P
end

decent_covariance(n::Int) = decent_covariance(n::Int, rand(Uniform(1.05, 8.0)))

## Ellipses and Spheres

function makeellipse(mu, cov, res)

    dr = 2 * pi / res
    ellipse = Array{eltype(mu)}(undef, 2, res + 1)
    Q = Matrix(cholesky(Symmetric(cov)))
    for i = 1:res+1
        ellipse[:, i] = mu + Q * [cos((i - 1) * dr); sin((i - 1) * dr)]
    end

    return ellipse

end

makeellipse(mu::S, cov, res) where {S<:SVector} = makeellipse(collect(mu), cov, res)

function disk2inequality(mu,radius,segments=8)
    points = makeellipse(mu,I(length(mu))*radius,segments)
    a = zeros(length(mu))
    b = 0.0
    segments = Vector{Tuple}(undef,length(b))
    for i in eachindex(b)
        a[1] = points[2,i]-points[2,i+1]
        a[2] = points[1,i+1]-points[1,i]
        b = points[1,i]*a[1] + points[2,i]*a[2]
        segments[i] = (a,b)
    end
    return segments
end
function alldisks2inequalities(mus,radiuses,segments=8)
    f(i) = disk2inequality(mus[i],radiuses[i],segment)
    return (f.(eachindex(radiuses)))
end