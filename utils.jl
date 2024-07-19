## Set up the problem

## TODO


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

## Color Related Stuff

function getcolor(solution::MPSolution, colorscheme::ColorScheme)

    costs = getindex.(solution.metadata[:node_info].main, :cost_to_come)
    maxcost = maximum(costs)
    normalizedcosts = costs ./ maxcost

    get(colorscheme, normalizedcosts)
end
getcolor(problem::MPProblem, colorscheme::ColorScheme) = getcolor(problem.solution, colorscheme)

function getcoloredge(P::MPProblem, colorscheme::ColorScheme)
    costs = getindex.([P.solution.metadata[:node_info][is] for (j, is) in P.solution.metadata[:graph].d], :cost_to_come)
    costs[isnan.(costs)] .= 0
    maxcost = maximum(costs)
    normalizedcosts = costs ./ maxcost

    get(colorscheme, normalizedcosts)
end
#getcoloredge(problem::MPProblem, colorscheme::ColorScheme) = getcoloredge(problem.solution, colorscheme)

function getcolorscheme(P::MPProblem, colorchoice::ColorScheme)

    edgecolors = getcoloredge(P, colorchoice)
    problemcolor = getcolor(P, colorchoice)

    return (edgecolors, problemcolor)

end
#getcolorscheme(problem::MPProblem, colorscheme::ColorScheme) = getcolorscheme(problem.solution, colorscheme)

function getcolor(arraytocolor::AbstractVector, colorscheme::ColorScheme)

    mincost = minimum(arraytocolor)
    maxcost = maximum(arraytocolor)
    normalizedcosts = (arraytocolor .- mincost) ./ (maxcost - mincost)

    get(colorscheme, normalizedcosts)
end

## Plots 

function makeellipse(mu, cov, res)

    dr = 2 * pi / res
    elplot = Array{eltype(mu)}(undef, 2, res + 1)
    Q = Matrix(cholesky(cov))
    for i = 1:res+1
        elplot[:, i] = mu + Q * [cos((i - 1) * dr); sin((i - 1) * dr)]
    end

    return elplot

end

makeellipse(mu::S, cov, res) where {S<:SVector} = makeellipse(collect(mu), cov, res)