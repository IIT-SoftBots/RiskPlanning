using RiskRRT, MotionPlanning, LinearAlgebra, ColorSchemes, JLD2, Random
#using Makie
using Plots

includet("utils.jl")
includet("parameters.jl")
#includet("makierecipes.jl")
save = false
#Fix seed 
Random.seed!(rngseed);

##

if !randpeople
    personposition = [2 3 6 4]
    lp = length(personposition)
    personarray = [[6.0, 4.8], [6.0, 2.0], [4.0, 4.5], [6.0, 1.5], [7.9, 1.8], [1.0, 1.0]]
    xp = MVector(zeros(SVector{dim,Float64}, lp)...)
else
    lp = 4
    xp = MVector(zeros(SVector{dim,Float64}, lp)...)
end

if scenario

    if big
        stanza = AxisAlignedBox(-10.0 * ones(dim), 15.0 * ones(dim))
    else
        stanza = AxisAlignedBox(zeros(dim), [8.5 5.0])
    end

    x0 = @SVector[1.0, 4.0]
    xf = @SVector[8.0, 2.0]
    obstacles = StateSpaceObstacle.([AxisAlignedBox([2.5 2.0], [3.0 5.0]); AxisAlignedBox([3.5 0.0], [4.5 3.0]); AxisAlignedBox([5.0 2.5], [6.75 4.75]); AxisAlignedBox([5.0 0.0], [8.0 1.5])])


    goalset = GoalState(xf)
    statespace = BoundedStateSpace(stanza)
    collisioncheck = DiscreteCollisionChecker(obstacles)

    if !randpeople
        for (i, e) in enumerate(personposition)
            xp[i] = SVector(personarray[e]...)
        end
        if lp == 1
            xp = xp[1]
        end
    else
        for i ∈ 1:lp
            xp[i] = rand_free_state(collisioncheck, statespace)
        end
    end
else
    stanza = Ball(zeros(dim), 10.0)
    x0 = @SVector[-3.0, -3.0]
    xf = 3.0 * @SVector ones(dim)
    obstacles = [StateSpaceObstacle(Ball(zeros(dim), 1.0))]

    xp = @SVector[3.0, 0.0]
    lp = 1

    goalset = GoalState(xf)
    statespace = BoundedStateSpace(stanza)
    collisioncheck = DiscreteCollisionChecker(obstacles)
end

if riskchoice == 1 # RiskDensity
    scaling = 5e-2
    if lp == 1
        Q = randn(dim, dim)
        sigma = Q * Q' * scaling * rand(collect(5:10))
    else
        sigma = MVector(map(x -> SMatrix{dim,dim}(x * x' * scaling .* rand(collect(1:9))), [randn(dim, dim) for _ in 1:lp])...)
    end
    euclideanbound = 1
    geometricproblem = RDSteering(xp, sigma, euclideanbound)
    steering = 0.1
    bias = 0.1
    metricname = "Risk Density"
elseif riskchoice == 2 # Probability with RiskDensity
    scaling = 5e-2
    if lp == 1
        Q = randn(dim, dim)
        sigma = Q * Q' * scaling * rand(collect(5:10))
        radiuses = rand(Float64) .* 0.1
    else
        sigma = MVector(map(x -> SMatrix{dim,dim}(x * x' * scaling .* rand(collect(1:9))), [randn(dim, dim) for _ in 1:lp])...)
        radiuses = @SVector rand(Float64, lp)
        radiuses .*= 0.3
    end
    euclideanbound = 0.3
    geometricproblem = RDProbSteering(xp, sigma, radiuses, euclideanbound)
    steering = 0.2
    bias = 0.05
    metricname = "Probability"
elseif riskchoice == 3 # Risk = Probabability x Severity
    scaling = 5e-2
    if lp == 1
        Q = randn(dim, dim)
        sigma = Q * Q' * scaling * rand(collect(5:10))
        radiuses = rand(Float64) .* 0.1
        severity = rand(Float64) .* 0.1
    else
        sigma = MVector(map(x -> SMatrix{dim,dim}(x * x' * scaling .* rand(collect(1:9))), [randn(dim, dim) for _ in 1:lp])...)
        radiuses = @MVector rand(Float64, lp)
        radiuses .*= 0.3
        severity = @MVector rand(Float64, lp)
    end
    euclideanbound = 0.3
    geometricproblem = RDRiskSteering(xp, sigma, radiuses, severity, euclideanbound)
    steering = 0.2
    bias = 0.05
    metricname = "Risk"
elseif riskchoice == 4 # Probability with something else
else    # Geometric
    euclideanbound = 0.5
    geometricproblem = GeometricSteering(dim, euclideanbound)
    bias = 0.1
    steering = 1
    metricname = "Length"
end

P = MPProblem(statespace, geometricproblem, x0, goalset, collisioncheck)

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

edgecolors, problemcolor = getcolorscheme(P, costcolorscheme) #isoluminant_cm_70_c39_n256 densoe devon imola nuuk

if typeof(geometricproblem.cost) <: RDRisk
    #l = @layout [a{0.93w} b; c{0.07h}]
    l = @layout [c{0.03w} a{0.94w} b{0.03w}]
    cmapseverity = cgrad(severitycolorscheme)
    p3 = heatmap(rand(2, 2), size=(900, 700), clims=(minimum(severity), maximum(severity)), framestyle=:none, c=cmapseverity, cbar=true, colorbar_title="Severity", colorbar=:left, colorbar_title_location=:left, colorbar_title_position=:left, lims=(-1, -0.5))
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



if typeof(geometricproblem.cost) <: RDensity
    lp != 1 && for i in 1:lp
        shape = makeellipse(xp[i], sigma[i], 30)
        circ = Shape(shape[1, :], shape[2, :])
        plot!(circ, color=:lightsalmon, alpha=0.3, primary=false)
        scatter!([xp[i][1]], [xp[i][2]], markesize=2.0, color=:lightsalmon, primary=false)
    end# also define cbar
    lp == 1 && begin
        shape = makeellipse(xp, sigma, 30)
        circ = Shape(shape[1, :], shape[2, :])
        plot!(circ, color=:lightsalmon, alpha=0.1, primary=false)
        scatter!([xp[1]], [xp[2]], markesize=2.0, color=:lightsalmon, primary=false)
    end
elseif typeof(geometricproblem.cost) <: RDProb
    lp != 1 && for i in 1:lp
        shape = makeellipse(xp[i], sigma[i], 30)
        shape2 = makeellipse(xp[i], I(dim) .* radiuses[i], 30)
        circ = Shape(shape[1, :], shape[2, :])
        person = Shape(shape2[1, :], shape2[2, :])
        plot!(circ, color=:lightsalmon, alpha=0.3, primary=false)
        plot!(person, color=:blue, alpha=0.6, primary=false)
        scatter!([xp[i][1]], [xp[i][2]], markesize=2.0, color=:lightsalmon, primary=false)
    end# also define cbar
    lp == 1 && begin
        shape = makeellipse(xp, sigma, 30)
        shape2 = makeellipse(xp, I(dim) * radiuses, 30)
        circ = Shape(shape[1, :], shape[2, :])
        person = Shape(shape2[1, :], shape2[2, :])
        plot!(person, color=:blue, alpha=0.6, primary=false)
        plot!(circ, color=:lightsalmon, alpha=0.1, primary=false)
        scatter!([xp[1]], [xp[2]], markesize=2.0, color=:lightsalmon, primary=false)
    end
elseif typeof(geometricproblem.cost) <: RDRisk
    sevcolors = getcolor(severity, severitycolorscheme)
    lp != 1 && for i in 1:lp
        shape = makeellipse(xp[i], sigma[i], 30)
        shape2 = makeellipse(xp[i], I(dim) .* radiuses[i], 30)
        circ = Shape(shape[1, :], shape[2, :])
        person = Shape(shape2[1, :], shape2[2, :])
        plot!(circ, color=sevcolors[i], alpha=0.3, primary=false)
        plot!(person, color=:lightsalmon, alpha=0.8, primary=false)
        scatter!([xp[i][1]], [xp[i][2]], markesize=2.0, color=:lightsalmon, primary=false)
    end# also define cbar
    lp == 1 && begin
        shape = makeellipse(xp, sigma, 30)
        shape2 = makeellipse(xp, I(dim) * radiuses, 30)
        circ = Shape(shape[1, :], shape[2, :])
        person = Shape(shape2[1, :], shape2[2, :])
        plot!(person, color=:blue, alpha=0.6, primary=false)
        plot!(circ, color=:lightsalmon, alpha=0.1, primary=false)
        scatter!([xp[1]], [xp[2]], markesize=2.0, color=:lightsalmon, primary=false)
    end
end
if typeof(geometricproblem.cost) <: RDRisk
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