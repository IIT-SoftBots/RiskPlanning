function plotadditionalstuff!(P::MPProblem)
    typeofcost = typeof(P.bvp.cost)
    lp = length(P.bvp.cost.xp)
    dim = length(P.bvp.cost.xp[1])

    if typeofcost <: RDensity
        (; xp, Σ) = P.bvp.cost
        lp != 1 && for i in 1:lp
            shape1 = makeellipse(xp[i], Σ[i], 30)
            circ = Shape(shape1[1, :], shape1[2, :])
            plot!(circ, color=:lightsalmon, alpha=0.3, primary=false)
            scatter!([xp[i][1]], [xp[i][2]], markesize=2.0, color=:lightsalmon, primary=false)
        end# also define cbar
        lp == 1 && begin
            shape1 = makeellipse(xp, Σ, 30)
            circ = Shape(shape1[1, :], shape1[2, :])
            plot!(circ, color=:lightsalmon, alpha=0.1, primary=false)
            scatter!([xp[1]], [xp[2]], markesize=2.0, color=:lightsalmon, primary=false)
        end
    elseif typeofcost <: RDProb
        (; xp, Σ, r) = P.bvp.cost
        lp != 1 && for i in 1:lp
            shape1 = makeellipse(xp[i], Σ[i], 30)
            shape2 = makeellipse(xp[i], I(dim) .* r[i], 30)
            circ = Shape(shape1[1, :], shape1[2, :])
            person = Shape(shape2[1, :], shape2[2, :])
            plot!(circ, color=:lightsalmon, alpha=0.3, primary=false)
            plot!(person, color=:blue, alpha=0.6, primary=false)
            scatter!([xp[i][1]], [xp[i][2]], markesize=2.0, color=:lightsalmon, primary=false)
        end# also define cbar
        lp == 1 && begin
            shape1 = makeellipse(xp, Σ, 30)
            shape2 = makeellipse(xp, I(dim) * r, 30)
            circ = Shape(shape1[1, :], shape1[2, :])
            person = Shape(shape2[1, :], shape2[2, :])
            plot!(person, color=:blue, alpha=0.6, primary=false)
            plot!(circ, color=:lightsalmon, alpha=0.1, primary=false)
            scatter!([xp[1]], [xp[2]], markesize=2.0, color=:lightsalmon, primary=false)
        end
    elseif typeofcost <: RDRisk
        (; xp, Σ, r, sev) = P.bvp.cost
        sevcolors = getcolor(sev, severitycolorscheme)
        lp != 1 && for i in 1:lp
            shape1 = makeellipse(xp[i], Σ[i], 30)
            shape2 = makeellipse(xp[i], I(dim) .* r[i], 30)
            circ = Shape(shape1[1, :], shape1[2, :])
            person = Shape(shape2[1, :], shape2[2, :])
            plot!(circ, color=sevcolors[i], alpha=0.3, primary=false)
            plot!(person, color=:lightsalmon, alpha=0.8, primary=false)
            scatter!([xp[i][1]], [xp[i][2]], markesize=2.0, color=:lightsalmon, primary=false)
        end# also define cbar
        lp == 1 && begin
            shape1 = makeellipse(xp, Σ, 30)
            shape2 = makeellipse(xp, I(dim) * r, 30)
            circ = Shape(shape1[1, :], shape1[2, :])
            person = Shape(shape2[1, :], shape2[2, :])
            plot!(person, color=:blue, alpha=0.6, primary=false)
            plot!(circ, color=:lightsalmon, alpha=0.1, primary=false)
            scatter!([xp[1]], [xp[2]], markesize=2.0, color=:lightsalmon, primary=false)
        end
    end

end

function plotall(P::MPProblem, costcolorscheme::ColorScheme = ColorSchemes.dense; severitycolorscheme::ColorScheme = reverse(ColorSchemes.RdYlGn))

    metricname, costsproblem, typeofcost, edgecolors = getnametypecolor(P,costcolorscheme)

    if typeofcost <: RDRisk
        #l = @layout [a{0.93w} b; c{0.07h}]
        l = @layout [c{0.03w} a{0.94w} b{0.03w}]
        cmapseverity = cgrad(severitycolorscheme)
        p3 = heatmap(rand(2, 2), clims=(minimum(sev), maximum(sev)), framestyle=:none, c=cmapseverity, cbar=true, colorbar_title="Severity", colorbar=:left, colorbar_title_location=:left, colorbar_title_position=:left, lims=(-1, -0.5))
    else
        l = @layout [a{0.93w} b]
    end

    cmap = cgrad(costcolorscheme)

    p2 = heatmap(rand(2, 2),  clims=(0, maximum(costsproblem)), framestyle=:none, c=cmap, cbar=true, colorbar_title=metricname, lims=(-1, -0.5))

    p1 = plot(P,
        show_graph=true,
        ratio=:equal,
        graph_color=edgecolors,
        obstacle_color=:black,
        graph_alpha=0.9,
        graph_markersize=0.2,
        solution_markersize=3,
        solution_linewidth=2,
        graph_edge_waypoints=2,
        annotations_text=getannotations(P.solution))

    plotadditionalstuff!(P)

    if typeofcost <: RDRisk
        p4 = plot(p3, p1, p2, layout=l)
    else
        p4 = plot(p1, p2, layout=l)
    end

    return p4
end

function plotboth(Prisk,Pgeom,riskcolorscheme::ColorScheme = ColorSchemes.dense, lengthcolor::ColorScheme = ColorSchemes.imola)

    riskmetric, costsrisk, typeofcost, edgecolorsrisk, edgesolutioncolorsrisk = getnametypecolor(Prisk,riskcolorscheme)
    geommetric, costsgeom, typeofcost, edgecolorsgeom, edgesolutioncolorsgeom = getnametypecolor(Pgeom,lengthcolor)

    l = @layout [c{0.03w} a{0.94w} b{0.03w}]

    cmaprisk = cgrad(riskcolorscheme)
    cmapgeom = cgrad(lengthcolor)

    p2 = heatmap(rand(2, 2),  clims=(0, maximum(costsrisk)), framestyle=:none, c=cmaprisk, cbar=true, colorbar_title=riskmetric, lims=(-1, -0.5))
    p3 = heatmap(rand(2, 2),  clims=(0, maximum(costsgeom)), framestyle=:none, c=cmapgeom, cbar=true, colorbar_title=geommetric, colorbar=:left, colorbar_title_location=:left, colorbar_title_position=:left, lims=(-1, -0.5))

    

    p1 = plot(Prisk,
                show_graph=false,
                ratio=:equal,
                graph_color=edgecolorsrisk,
                obstacle_color=:black,
                graph_alpha=0.3,
                graph_markersize=0.2,
                solution_markersize=3,
                solution_color = edgesolutioncolorsrisk,
                solution_linewidth=2,
                graph_edge_waypoints=2,
                annotations_text=getannotations(Prisk.solution))   

    plot!(Pgeom,
            show_graph=false,
            ratio=:equal,
            graph_color=edgecolorsgeom,
            obstacle_color=:black,
            graph_alpha=0.3,
            graph_markersize=0.2,
            solution_markersize=3,
            solution_color = edgesolutioncolorsgeom,
            solution_linewidth=2,
            graph_edge_waypoints=2,
            annotations_text=getannotations(Pgeom.solution))  

    plotadditionalstuff!(Prisk)

    p4 = plot(p3, p1, p2, layout=l)

end

function getnametypecolor(P::MPProblem,costcolorscheme::ColorScheme)

    typeofcost = typeof(P.bvp.cost)
    costsproblem = getindex.(P.solution.metadata[:node_info].main, :cost_to_come)

#=     costsedge = getindex.([P.solution.metadata[:node_info][is] for (j, is) in P.solution.metadata[:graph].d], :cost_to_come)
    costsedge[isnan.(costsedge)] .= 0  =#

    if typeofcost <: RDProb
        metricname = "Probability"
    elseif typeofcost <: RDRisk
        metricname = "Risk"
    elseif typeofcost <: Geometric
        metricname = "Length"
    else
        metricname = "Risk Density"
    end

    edgecolors, edgesolutioncolors = getallcoloredges(P, costcolorscheme) #isoluminant_cm_70_c39_n256 densoe devon imola nuuk

    return metricname, costsproblem, typeofcost, edgecolors, edgesolutioncolors
end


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

function getsolutioncoloredge(P::MPProblem, colorscheme::ColorScheme)
    costssol = getindex.([P.solution.metadata[:node_info][is] for is in P.solution.metadata[:solution_nodes][2:end]], :cost_to_come)
    costssol[isnan.(costssol)] .= 0
    costs = getindex.([P.solution.metadata[:node_info][is] for (j, is) in P.solution.metadata[:graph].d], :cost_to_come)
    costs[isnan.(costs)] .= 0
    maxcost = maximum(costs)
    normalizedcosts = costssol ./ maxcost

    get(colorscheme, normalizedcosts)

end

function getallcoloredges(P::MPProblem, colorscheme::ColorScheme)

    edgesolution = getsolutioncoloredge(P, colorscheme)
    edgecolors = getcoloredge(P, colorscheme)

    return (edgecolors, edgesolution)
    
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