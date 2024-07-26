function plotadditionalstuff!(P::MPProblem, size; withsafety=false, externalcolor=:blue, severitycolorscheme::ColorScheme=reverse(ColorSchemes.RdYlGn))

    if withsafety
        balls = P.collision_checker.obstacles.data[2]
        xp = getfield.(balls, :c)
        r = getfield.(balls, :r)
        lp = length(balls)
        dim = length(balls[1].c)
        lp != 1 && for i in 1:lp
            shape2 = makeellipse(xp[i], I(dim) .* r[i], 50)
            person = Shape(shape2[1, :], shape2[2, :])
            plot!(person, size=size, linecolor=externalcolor, fillcolor=plot_color(externalcolor, 0.0), primary=false, linewidth=6)
        end# also define cbar
        lp == 1 && begin
            shape1 = makeellipse(xp, Σ .* sqrt(2), 30)
            shape2 = makeellipse(xp, I(dim) * r, 30)
            circ = Shape(shape1[1, :], shape1[2, :])
            person = Shape(shape2[1, :], shape2[2, :])
            plot!(person, size=size, color=:blue, alpha=0.6, primary=false)
            plot!(circ, color=:lightsalmon, size=size, alpha=0.1, primary=false)
            scatter!([xp[1]], [xp[2]], size=size, markesize=2.0, color=:lightsalmon, primary=false)
        end
    else
        typeofcost = typeof(P.bvp.cost)
        lp = length(P.bvp.cost.xp)
        dim = length(P.bvp.cost.xp[1])
        if typeofcost <: RDensity
            (; xp, Σ) = P.bvp.cost
            lp != 1 && for i in 1:lp
                shape1 = makeellipse(xp[i], Σ[i] .* sqrt(2) .* sqrt(2), 30)
                circ = Shape(shape1[1, :], shape1[2, :])
                plot!(circ, size=size, color=:lightsalmon, alpha=0.3, primary=false)
                scatter!([xp[i][1]], [xp[i][2]], size=size, markesize=2.0, color=:lightsalmon, primary=false)
            end# also define cbar
            lp == 1 && begin
                shape1 = makeellipse(xp, Σ .* sqrt(2), 30)
                circ = Shape(shape1[1, :], shape1[2, :])
                plot!(circ, size=size, color=:lightsalmon, alpha=0.1, primary=false)
                scatter!([xp[1]], [xp[2]], size=size, markesize=2.0, color=:lightsalmon, primary=false)
            end
        elseif typeofcost <: RDProb || typeofcost <: RDProbHybrid
            (; xp, Σ, r) = P.bvp.cost
            lp != 1 && for i in 1:lp
                shape1 = makeellipse(xp[i], Σ[i] .* sqrt(2) .* sqrt(2), 30)
                shape2 = makeellipse(xp[i], I(dim) .* r[i], 30)
                circ = Shape(shape1[1, :], shape1[2, :])
                person = Shape(shape2[1, :], shape2[2, :])
                plot!(circ, size=size, color=:lightsalmon, alpha=0.3, primary=false)
                plot!(person, size=size, color=:blue, alpha=0.6, primary=false)
                scatter!([xp[i][1]], [xp[i][2]], size=size, markesize=2.0, color=:lightsalmon, primary=false)
            end# also define cbar
            lp == 1 && begin
                shape1 = makeellipse(xp, Σ .* sqrt(2), 30)
                shape2 = makeellipse(xp, I(dim) * r, 30)
                circ = Shape(shape1[1, :], shape1[2, :])
                person = Shape(shape2[1, :], shape2[2, :])
                plot!(person, size=size, color=:blue, alpha=0.6, primary=false)
                plot!(circ, color=:lightsalmon, size=size, alpha=0.1, primary=false)
                scatter!([xp[1]], [xp[2]], size=size, markesize=2.0, color=:lightsalmon, primary=false)
            end
        elseif typeofcost <: RDRisk
            (; xp, Σ, r, sev) = P.bvp.cost
            sevcolors = getcolor(sev, severitycolorscheme)
            lp != 1 && for i in 1:lp
                shape1 = makeellipse(xp[i], Σ[i] .* sqrt(2), 30)
                shape2 = makeellipse(xp[i], I(dim) .* r[i], 30)
                circ = Shape(shape1[1, :], shape1[2, :])
                person = Shape(shape2[1, :], shape2[2, :])
                plot!(circ, size=size, color=:lightsalmon, alpha=0.3, primary=false)
                plot!(person, size=size, color=sevcolors[i], alpha=0.8, primary=false)
                scatter!([xp[i][1]], [xp[i][2]], size=size, markesize=2.0, color=:lightsalmon, primary=false)
            end# also define cbar
            lp == 1 && begin
                shape1 = makeellipse(xp, Σ .* sqrt(2), 30)
                shape2 = makeellipse(xp, I(dim) * r, 30)
                circ = Shape(shape1[1, :], shape1[2, :])
                person = Shape(shape2[1, :], shape2[2, :])
                plot!(person, size=size, color=:blue, alpha=0.6, primary=false)
                plot!(circ, size=size, color=:lightsalmon, alpha=0.1, primary=false)
                scatter!([xp[1]], [xp[2]], size=size, markesize=2.0, color=:lightsalmon, primary=false)
            end
        end
    end

end

function plotgeometric(Pgeom, probcolorscheme::ColorScheme=ColorSchemes.dense)
    geommetric, costsolutiongeom, typeofcost, edgecolorsgeom, edgesolutioncolorsgeom = getnametypecolor(Pgeom, probcolorscheme, solution=true)
    plot(Pgeom,
        show_graph=false,
        ratio=:equal,
        size=size,
        graph_color=edgecolorsgeom,
        obstacle_color=:black,
        graph_alpha=0.3,
        graph_markersize=0.2,
        solution_markersize=3,
        solution_color=edgesolutioncolorsgeom,
        solution_linewidth=2,
        graph_edge_waypoints=2,
        annotations_text=getannotations(Pgeom.solution))
end

function plotall(P::MPProblem, costcolorscheme::ColorScheme=ColorSchemes.dense, size=(1200, 700); severitycolorscheme::ColorScheme=reverse(ColorSchemes.RdYlGn))

    metricname, costsproblem, typeofcost, edgecolors, solutioncolors = getnametypecolor(P, costcolorscheme)



    if typeofcost <: RDRisk
        #l = @layout [a{0.93w} b; c{0.07h}]
        sev = P.bvp.cost.sev
        l = @layout [c{0.05w} a{0.92w} b{0.03w}]
        cmapseverity = cgrad(severitycolorscheme)
        p3 = heatmap(rand(2, 2), size=size, clims=(minimum(sev), maximum(sev)), framestyle=:none, c=cmapseverity, cbar=true, colorbar_title="Severity", colorbar=:left, colorbar_title_location=:left, colorbar_title_position=:left, lims=(-1, -0.5))
    else
        l = @layout [a{0.93w} b]
    end

    cmap = cgrad(costcolorscheme)

    p2 = heatmap(rand(2, 2), size=size, clims=(0, maximum(costsproblem)), framestyle=:none, c=cmap, cbar=true, colorbar_title=metricname, lims=(-1, -0.5))

    p1 = plot(P,
        show_graph=true,
        size=size,
        ratio=:equal,
        graph_color=edgecolors,
        obstacle_color=:black,
        solution_color=:red,
        graph_alpha=0.9,
        graph_markersize=0.2,
        solution_markersize=1,
        solution_linewidth=4,
        graph_edge_waypoints=2,
        statespace_width=5,
        annotations_text=getannotations(P.solution))

    plotadditionalstuff!(P, size)

    if typeofcost <: RDRisk
        p4 = plot(p3, p1, p2, layout=l)
    else
        p4 = plot(p1, p2, layout=l)
    end

    return p4
end

function plotboth(Prisk, Pgeom, probcolorscheme::ColorScheme=ColorSchemes.dense, lengthcolor::ColorScheme=ColorSchemes.nuuk, size=(1200, 700))

    riskmetric, costsolutionrisk, typeofcost, edgecolorsrisk, edgesolutioncolorsrisk = getnametypecolor(Prisk, probcolorscheme, solution=true)
    geommetric, costsolutiongeom, typeofcost, edgecolorsgeom, edgesolutioncolorsgeom = getnametypecolor(Pgeom, lengthcolor, solution=true)

    l = @layout [c{0.03w} a{0.94w} b{0.03w}]

    cmaprisk = cgrad(probcolorscheme)
    cmapgeom = cgrad(lengthcolor)

    p2 = heatmap(rand(2, 2), size=size, clims=(0, maximum(costsolutionrisk)), framestyle=:none, c=cmaprisk, cbar=true, colorbar_title=riskmetric, lims=(-1, -0.5))
    p3 = heatmap(rand(2, 2), size=size, clims=(0, maximum(costsolutiongeom)), framestyle=:none, c=cmapgeom, cbar=true, colorbar_title=geommetric, colorbar=:left, colorbar_title_location=:left, colorbar_title_position=:left, lims=(-1, -0.5))



    p1 = plot(Prisk,
        show_graph=false,
        ratio=:equal,
        size=size,
        graph_color=edgecolorsrisk,
        obstacle_color=:black,
        graph_alpha=0.3,
        graph_markersize=0.2,
        solution_markersize=3,
        solution_color=edgesolutioncolorsrisk,
        solution_linewidth=2,
        graph_edge_waypoints=2,
        statespace_width=5,
        annotations_text=getannotations(Prisk.solution))

    plot!(Pgeom,
        show_graph=false,
        ratio=:equal,
        size=size,
        graph_color=edgecolorsgeom,
        obstacle_color=:black,
        graph_alpha=0.3,
        graph_markersize=0.2,
        solution_markersize=3,
        solution_color=edgesolutioncolorsgeom,
        solution_linewidth=2,
        graph_edge_waypoints=2,
        annotations_text=getannotations(Pgeom.solution))

    plotadditionalstuff!(Prisk, size)

    plot(p3, p1, p2, layout=l)

end

function plotbothwithprob(Prisk, Pgeom, probcolorscheme::ColorScheme=ColorSchemes.dense, size=(1200, 700))

    riskmetric, costsolutionrisk, typeofcost, edgecolorsrisk, edgesolutioncolorsrisk = getnametypecolor(Prisk, probcolorscheme, solution=true)
    probgeom, edgesolutioncolorsgeom_prob = getprobcolor(Pgeom, Prisk, probcolorscheme)
    probmaxclim = maximum(probgeom)
    normalizedcostsolutionrisk = costsolutionrisk ./ probmaxclim
    edgesolutioncolorsrisk = get(probcolorscheme, normalizedcostsolutionrisk)


    l = @layout [a{0.96w} b{0.04w}]

    cmaprisk = cgrad(probcolorscheme)
    p2 = heatmap(rand(2, 2), size=size, clims=(0, probmaxclim), framestyle=:none, c=cmaprisk, cbar=true, colorbar_title=riskmetric, lims=(-1, -0.5))

    p1 = plot(Prisk,
        show_graph=false,
        ratio=:equal,
        size=size,
        obstacle_color=:black,
        graph_alpha=0.3,
        graph_markersize=0.2,
        solution_markersize=3,
        solution_color=edgesolutioncolorsrisk,
        solution_linewidth=2,
        graph_edge_waypoints=2,
        statespace_width=5,
        annotations_text=getannotations(Prisk.solution))

    plot!(Pgeom,
        show_graph=false,
        ratio=:equal,
        size=size,
        obstacle_color=:black,
        graph_alpha=0.3,
        graph_markersize=0.2,
        solution_markersize=3,
        solution_color=edgesolutioncolorsgeom_prob,
        solution_linewidth=2,
        graph_edge_waypoints=2,
        annotations_text=getannotations(Pgeom.solution))

    plotadditionalstuff!(Prisk, size)

    plot(p1, p2, layout=l)

end

function plotallhybrid(Phybridarray::AbstractVector, probcolorscheme::ColorScheme=ColorSchemes.dense, size=(1200, 700))

    lambdarange = LinRange(Phybridarray[1].bvp.cost.λ, Phybridarray[end].bvp.cost.λ, length(Phybridarray))

    colorarrays = get(probcolorscheme, LinRange(0.0, 1.0, length(lambdarange)))

    l = @layout [a{0.96w} b{0.04w}]

    cmaprisk = cgrad(probcolorscheme)
    p2 = heatmap(rand(2, 2), size=size, clims=(lambdarange[1], lambdarange[end]), framestyle=:none, c=cmaprisk, cbar=true, colorbar_title="λ", lims=(-1, -0.5))

    p1 = plot(Phybridarray[1],
        show_graph=false,
        ratio=:equal,
        size=size,
        obstacle_color=:black,
        graph_alpha=0.5,
        graph_markersize=0.05,
        solution_markersize=3,
        solution_color=colorarrays[1],
        solution_linewidth=3,
        graph_edge_waypoints=0.5,
        statespace_width=5,
        annotations_text=getannotations(Phybridarray[1].solution))

    for i in eachindex(Phybridarray)[2:end]
        plot!(Phybridarray[i],
            show_graph=false,
            ratio=:equal,
            size=size,
            obstacle_color=:black,
            graph_alpha=0.5,
            graph_markersize=0.05,
            solution_markersize=3,
            solution_color=colorarrays[i],
            solution_linewidth=3,
            graph_edge_waypoints=0.5,
            annotations_text=getannotations(Phybridarray[i].solution))
    end

    plotadditionalstuff!(Phybridarray[end], size)

    plot(p1, p2, layout=l)

end

function plotallhybridandgeom(Phybridarray::AbstractVector, Pgeom::MPProblem, probcolorscheme::ColorScheme=ColorSchemes.dense, size=(1200, 700))

    lambdarange = LinRange(Phybridarray[1].bvp.cost.λ, Phybridarray[end].bvp.cost.λ, length(Phybridarray))

    colorarrays = get(probcolorscheme, LinRange(0.0, 1.0, length(lambdarange)))

    l = @layout [a{0.96w} b{0.04w}]

    cmaprisk = cgrad(probcolorscheme)
    p2 = heatmap(rand(2, 2), size=size, clims=(lambdarange[1], lambdarange[end]), framestyle=:none, c=cmaprisk, cbar=true, colorbar_title="λ", colorbar_scale=:log10, lims=(-1, -0.5),)

    p1 = plot(Phybridarray[1],
        show_graph=false,
        ratio=:equal,
        size=size,
        obstacle_color=:black,
        graph_alpha=0.5,
        graph_markersize=0.05,
        solution_markersize=0,
        solution_color=colorarrays[1],
        solution_linewidth=4,
        graph_edge_waypoints=0.5,
        statespace_width=5,
        annotations_text=getannotations(Phybridarray[1].solution))

    plot!(Pgeom,
        show_graph=false,
        ratio=:equal,
        size=size,
        obstacle_color=:black,
        graph_alpha=0.5,
        graph_markersize=0.05,
        solution_markersize=0,
        solution_color=:red,
        solution_linewidth=4,
        graph_edge_waypoints=2,
        annotations_text=getannotations(Pgeom.solution))


    for i in eachindex(Phybridarray)[2:end]
        plot!(Phybridarray[i],
            show_graph=false,
            ratio=:equal,
            size=size,
            obstacle_color=:black,
            graph_alpha=0.5,
            graph_markersize=0.05,
            solution_markersize=0,
            solution_color=colorarrays[i],
            solution_linewidth=4,
            graph_edge_waypoints=0.5,
            annotations_text=getannotations(Phybridarray[i].solution))
    end

    plotadditionalstuff!(Phybridarray[end], size)

    plot(p1, p2, layout=l)

end

function plotallsafetyandprob(Pgeomarray::AbstractVector, Pprob::MPProblem, safetyvec, probcolorscheme::ColorScheme=ColorSchemes.dense, size=(1200, 700))

    colorarrays = get(probcolorscheme, LinRange(0.0, 1.0, length(safetyvec)))

    l = @layout [a{0.96w} b{0.04w}]

    cmaprisk = cgrad(probcolorscheme)
    p5 = heatmap(rand(2, 2), size=size, clims=(safetyvec[1], safetyvec[end]), framestyle=:none, c=cmaprisk, cbar=true, colorbar_title="χ", lims=(-1, -0.5))

    unsolvedindex = findfirst([Pgeomarray[i].status == :unsolved || Pgeomarray[i].status == :failed for i in eachindex(Pgeomarray)])
    @infiltrate
    if !isnothing(unsolvedindex)
        annotate!((5, 5), "Failure χ: $(safetyvec[unsolvedindex]). Status: $(Pgeomarray[unsolvedindex].status)")
    end

    #plotarray = Vector{AbstractPlot}(undef, 4)
    rangedefined = Int.(floor.(collect(LinRange(1, unsolvedindex - 1, 5))))

    #=     for i in eachindex(rangedefined)
            plotarray[i] = plot(Pgeomarray[rangedefined[i]],
                show_graph=false,
                ratio=:equal,
                size=size,
                obstacle_color=:blue,
                obstacle_alpha=0.9,
                graph_alpha=0.5,
                graph_markersize=0.05,
                solution_markersize=3,
                solution_color=colorarrays[rangedefined[i]],
                solution_linewidth=3,
                graph_edge_waypoints=0.5,
                statespace_width=5,
                annotations_text=getannotations(Pgeomarray[rangedefined[i]].solution),
                title="χ = $(round(safetyvec[rangedefined[i]],digits=2))",
                titlelocation=:left)
            plot!(Pprob,
                show_graph=false,
                ratio=:equal,
                size=size,
                obstacle_color=:black,
                graph_alpha=0.5,
                graph_markersize=0.05,
                solution_markersize=3,
                solution_color=:red,
                solution_linewidth=3,
                graph_edge_waypoints=2,
                statespace_width=5,
                annotations_text=getannotations(Pprob.solution))

            plotadditionalstuff!(Pprob, size)
        end =#

    p1 = plot(Pgeomarray[rangedefined[1]],
        show_graph=false,
        ratio=:equal,
        size=size,
        obstacle_color=:blue,
        obstacle_alpha=0.0,
        graph_alpha=0.5,
        graph_markersize=0.05,
        solution_markersize=0.3,
        solution_color=colorarrays[rangedefined[1]],
        solution_linewidth=4,
        graph_edge_waypoints=0.5,
        statespace_width=5,
        annotations_text=getannotations(Pgeomarray[rangedefined[1]].solution),
        title="χ = $(round(safetyvec[rangedefined[1]],digits=2))",
        titlelocation=:left)

    for i in eachindex(rangedefined)
        plotadditionalstuff!(Pgeomarray[rangedefined[i]], size, externalcolor=colorarrays[rangedefined[i]], withsafety=true)
    end
    for i in eachindex(rangedefined)[2:end]
        plot!(Pgeomarray[rangedefined[i]],
            show_graph=false,
            ratio=:equal,
            size=size,
            obstacle_color=:blue,
            obstacle_alpha=0.0,
            graph_alpha=0.5,
            graph_markersize=0.05,
            solution_markersize=0.3,
            solution_color=colorarrays[rangedefined[i]],
            solution_linewidth=4,
            graph_edge_waypoints=0.5,
            statespace_width=5,
            annotations_text=getannotations(Pgeomarray[rangedefined[i]].solution),
            title="Last feasible χ = $(round(safetyvec[rangedefined[i]],digits=2))")
    end

    plot!(Pprob,
        show_graph=false,
        ratio=:equal,
        size=size,
        obstacle_color=:black,
        graph_alpha=0.5,
        graph_markersize=0.05,
        solution_markersize=0.3,
        solution_color=:red,
        solution_linewidth=4,
        graph_edge_waypoints=2,
        statespace_width=5,
        annotations_text=getannotations(Pprob.solution))

    plotadditionalstuff!(Pprob, size)


    #=     p1 = plot(Pgeomarray[1],
            show_graph=false,
            ratio=:equal,
            size=size,
            obstacle_color=:black,
            obstacle_alpha=0.5,
            graph_alpha=0.5,
            graph_markersize=0.05,
            solution_markersize=3,
            solution_color=colorarrays[1],
            solution_linewidth=3,
            graph_edge_waypoints=0.5,
            statespace_width=5,
            annotations_text=getannotations(Pgeomarray[1].solution))

        for i in eachindex(Pgeomarray)[2:end]
            if Pgeomarray[i].status == :solved
                plot!(Pgeomarray[i],
                    show_graph=false,
                    ratio=:equal,
                    size=size,
                    obstacle_color=:black,
                    obstacle_alpha=0.5,
                    graph_alpha=0.5,
                    graph_markersize=0.05,
                    solution_markersize=3,
                    solution_color=colorarrays[i],
                    solution_linewidth=3,
                    graph_edge_waypoints=0.5,
                    annotations_text=getannotations(Pgeomarray[i].solution))
            else
                unsolvedindex = i
                break
            end
        end =#
    #@infiltrate
    #plottot = plot(plotarray..., layout=4)

    plot(p1, p5, layout=l)
end


function getnametypecolor(P::MPProblem, costcolorscheme::ColorScheme; solution=false)

    typeofcost = typeof(P.bvp.cost)
    costssol = solution ? getindex.([P.solution.metadata[:node_info][is] for is in P.solution.metadata[:solution_nodes][2:end]], :cost_to_come) : getindex.(P.solution.metadata[:node_info].main, :cost_to_come)

    #=     costsedge = getindex.([P.solution.metadata[:node_info][is] for (j, is) in P.solution.metadata[:graph].d], :cost_to_come)
        costsedge[isnan.(costsedge)] .= 0  =#

    if typeofcost <: RDProb
        metricname = "Probability"
    elseif typeofcost <: RDRisk
        metricname = "Risk"
    elseif typeofcost <: DifferentialDynamicsModels.Time
        metricname = "Length"
    elseif typeofcost <: RDensity
        metricname = "Risk Density"
    else
        metricname = "Hybrid with λ = $(round(P.bvp.cost.λ,sigdigits=2))"
    end

    edgecolors, edgesolutioncolors = getallcoloredges(P, costcolorscheme, solution) #isoluminant_cm_70_c39_n256 densoe devon imola nuuk


    return metricname, costssol, typeofcost, edgecolors, edgesolutioncolors
end

function getprobcolor(Pgeom::MPProblem, Prisk::MPProblem, probcolorscheme::ColorScheme)

    probsolution = getprobfromgeom(Pgeom, Prisk)

    return (probsolution, get(probcolorscheme, probsolution ./ maximum(probsolution)))

end

## Color Related Stuff
function getcolor(solution::MPSolution, colorscheme::ColorScheme)

    costs = getindex.(solution.metadata[:node_info].main, :cost_to_come)
    maxcost = maximum(costs)
    normalizedcosts = costs ./ maxcost

    return get(colorscheme, normalizedcosts)
end
getcolor(problem::MPProblem, colorscheme::ColorScheme) = getcolor(problem.solution, colorscheme)

function getcoloredge(P::MPProblem, colorscheme::ColorScheme)
    costs = getindex.([P.solution.metadata[:node_info][is] for (j, is) in P.solution.metadata[:graph].d], :cost_to_come)
    costs[isnan.(costs)] .= 0
    maxcost = maximum(costs)
    normalizedcosts = costs ./ maxcost

    return get(colorscheme, normalizedcosts)
end

function getsolutioncoloredge(P::MPProblem, colorscheme::ColorScheme, solution)
    costssol = getindex.([P.solution.metadata[:node_info][is] for is in P.solution.metadata[:solution_nodes][2:end]], :cost_to_come)
    costssol[isnan.(costssol)] .= 0
    costs = getindex.([P.solution.metadata[:node_info][j] for (j, is) in P.solution.metadata[:graph].d], :cost_to_come)
    costs[isnan.(costs)] .= 0
    maxcost = solution ? maximum(costssol) : maximum(costs)
    normalizedcosts = costssol ./ maxcost

    return get(colorscheme, normalizedcosts)

end

function getallcoloredges(P::MPProblem, colorscheme::ColorScheme, solution)

    edgesolution = P.status == :failed ? :blue : getsolutioncoloredge(P, colorscheme, solution)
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
    Q = Matrix(cholesky(Symmetric(cov)))
    for i = 1:res+1
        elplot[:, i] = mu + Q * [cos((i - 1) * dr); sin((i - 1) * dr)]
    end

    return elplot

end

makeellipse(mu::S, cov, res) where {S<:SVector} = makeellipse(collect(mu), cov, res)