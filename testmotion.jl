using LinearAlgebra, ColorSchemes, JLD2
using Random, Distributions
using RiskRRT, MotionPlanning
using ThreadsX
#using Makie
using Plots

includet.("./src/" .* readdir("src"))
save = false
#Fix seed 
Random.seed!(rngseed);

##

stanza = AxisAlignedBox(zeros(dim), [8.5 5.0])
x0 = @SVector[1.0, 4.0]
xf = @SVector[8.0, 2.0]
obstacles = StateSpaceObstacle.([AxisAlignedBox([2.5 2.0], [3.0 5.0]); AxisAlignedBox([3.5 0.0], [4.5 3.0]); AxisAlignedBox([5.0 2.5], [6.75 4.75]); AxisAlignedBox([5.0 0.0], [8.0 1.5])])
lp = 5
maxstep= 0.5
parameters = (lp,maxstep)
maxstep = 0.3

P, steering, bias = initializeproblem(x0,xf,stanza,obstacles,parameters,maxstep)

##
if rrtchoice
    constradius(x) = 0.2
    rrtstar!(P, max_sample_count=samples, r=constradius, goal_bias=bias, steering_eps=steering)
else
    rrt!(P, max_sample_count=samples, goal_bias=bias, steering_eps=steering, stopifgoal=skipsamples)
end

## Plots 
## Ovviamente scelto la libreria di plotting sbagliata, sarebbe stato meglio Makie
costcolorscheme = ColorSchemes.dense
severitycolorscheme = reverse(ColorSchemes.RdYlGn)


costsproblem = getindex.(P.solution.metadata[:node_info].main, :cost_to_come)
costsedge = getindex.([P.solution.metadata[:node_info][is] for (j, is) in P.solution.metadata[:graph].d], :cost_to_come)
costsedge[isnan.(costsedge)] .= 0

typeofcost = typeof(P.bvp.cost)

if typeofcost <: RDProb 
    metricname = "Probability"
elseif typeofcost <: RDRisk
    metricname = "Risk"
elseif typeofcost <: Geometric
    metricname = "Length"
else
    metricname = "Risk Density"
end

edgecolors, problemcolor = getcolorscheme(P, costcolorscheme) #isoluminant_cm_70_c39_n256 densoe devon imola nuuk

if typeofcost <: RDRisk
    #l = @layout [a{0.93w} b; c{0.07h}]
    l = @layout [c{0.03w} a{0.94w} b{0.03w}]
    cmapseverity = cgrad(severitycolorscheme)
    p3 = heatmap(rand(2, 2), size=(900, 700), clims=(minimum(sev), maximum(sev)), framestyle=:none, c=cmapseverity, cbar=true, colorbar_title="Severity", colorbar=:left, colorbar_title_location=:left, colorbar_title_position=:left, lims=(-1, -0.5))
else
    l = @layout [a{0.93w} b]
end

cmap = cgrad(ColorSchemes.dense)

p2 = heatmap(rand(2, 2), size=(900, 700), clims=(0, maximum(costsproblem)), framestyle=:none, c=cmap, cbar=true, colorbar_title=metricname, lims=(-1, -0.5))

p1 = plot(P,
    show_graph=true,
    #size=(900, 700),
    ratio=:equal,
    graph_color=edgecolors,
    obstacle_color=:black,
    graph_alpha=0.9,
    graph_markersize=0.2,
    solution_markersize=4,
    solution_linewidth=2,
    graph_edge_waypoints=2,
    annotations_text=getannotations(P.solution))


if typeofcost <: RDensity
    (;xp, Σ) = P.bvp.cost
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
    (;xp, Σ, r) = P.bvp.cost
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
    (;xp, Σ, r, sev) = P.bvp.cost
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
if typeofcost <: RDRisk
    p4 = plot(p3, p1, p2, layout=l)
else
    p4 = plot(p1, p2, layout=l)
end
##

if save
    patharray = []
    namearray = []
    if P.solution.metadata[:solved]
        push!(patharray, "success")
    else
        push!(patharray, "fail")
    end
    if any(riskchoice .== [1, 2, 3, 4])
        if riskchoice == 1
            push!(patharray, "RiskDensity")
        elseif riskchoice == 2
            push!(patharray, "Probability")
        elseif riskchoice == 3
            push!(patharray, "Risk")
        end
    else
        push!(patharray, "Geometric")
    end
    if rrtchoice
        push!(patharray, "rrtstar")
    else
        push!(patharray, "rrt")
    end
    if scenario
        if big
            push!(patharray, "bigroom")
        else
            push!(patharray, "room")
        end
    else
        push!(patharray, "simple")
    end
    push!(namearray, "$(lp)people")
    if skipsamples
        push!(namearray, "skip")
    else
        push!(namearray, "saveall")
    end
    push!(namearray, "$(samples)samples")
    push!(namearray, "$(euclideanbound)euclbound")
    push!(namearray, "$(bias)goalbias")
    if any(riskchoice .== [1, 2, 3, 4])
        push!(namearray, "_$(steering)riskbound")
    end
    name = join(namearray, "_")
    datapath = "./data"
    imagepath = "./images"

    for (i, e) in enumerate(patharray)
        datapath = joinpath(datapath, e)
        imagepath = joinpath(imagepath, e)
    end

    mkpath(datapath)
    mkpath(imagepath)
    savefig(p4, imagepath * "/" * name * ".pdf")
    savefig(p4, imagepath * "/" * name * ".svg")
    save_object(datapath * "/" * name * ".jld2", P)

end
display(p4)