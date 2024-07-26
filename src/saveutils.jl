function savesingleproblem(P, lp, samples, rrtchoice, euclideanbound, steering, bias, plotted, tuple, datapath="./data", imagepath="./images"; name="")
    patharray = []
    namearray = []
    costname = typeof(P.bvp.cost)
    if P.solution.metadata[:solved]
        push!(patharray, "success")
    else
        push!(patharray, "fail")
    end
    if costname <: RDensity
        push!(patharray, "RiskDensity")
    elseif costname <: RDProb
        push!(patharray, "Probability")
    elseif costname <: RDRisk
        push!(patharray, "Risk")
    elseif costname <: RDProbHybrid
        push!(patharray, "Hybrid_$(round(P.bvp.cost.λ,sigdigits=2))lambda")
    else
        push!(patharray, "RiskDensity")
    end
    if rrtchoice
        push!(patharray, "rrtstar")
    else
        push!(patharray, "rrt")
    end
    date = string(Dates.now())
    push!(patharray, date[1:13])
    push!(namearray, "$(lp)people")
    push!(namearray, "$(samples)samples")
    push!(namearray, "$(euclideanbound)euclbound")
    push!(namearray, "$(bias)goalbias")
    if costname <: RiskCosts
        push!(namearray, "$(steering)riskbound")
    end
    name1 = join(namearray, "_")

    for (i, e) in enumerate(patharray)
        datapath = joinpath(datapath, e)
        imagepath = joinpath(imagepath, e)
    end

    mkpath(datapath)
    mkpath(imagepath)
    savefig(plotted, imagepath * "/" * name * name1 * ".pdf")
    if name == ""
        save_object(datapath * "/Problem_" * name1 * ".jld2", P)
        save_object(datapath * "/MCtuple_" * name1 * ".jld2", tuple)
    else
        save_object(datapath * "/" * name * "_Problem_" * name1 * ".jld2", P)
        save_object(datapath * "/" * name * "_MCtuple_" * name1 * ".jld2", tuple)
    end
end

function saveboth(Pgeom, Prisk, lp, samples, euclideanbound, steering, bias, plotted, datapath="./data/MC", imagepath="./images/MC"; name="")
    patharray = []
    namearray = []

    push!(patharray, "rrtstar")
    date = string(Dates.now())
    push!(patharray, date[1:13])
    push!(namearray, "$(lp)people")
    push!(namearray, "$(samples)samples")
    push!(namearray, "$(euclideanbound)euclbound")
    push!(namearray, "$(bias)goalbias")
    push!(namearray, "$(steering)probbound")

    name1 = join(namearray, "_")

    for (i, e) in enumerate(patharray)
        datapath = joinpath(datapath, e)
        imagepath = joinpath(imagepath, e)
    end

    mkpath(datapath)
    mkpath(imagepath)
    savefig(plotted, imagepath * "/" * name1 * ".pdf")
    if name == ""
        save_object(datapath * "/Geom_" * name1 * ".jld2", Pgeom)
        save_object(datapath * "/Prob_" * name1 * ".jld2", Prisk)
    else
        save_object(datapath * "/" * name * "_Geom_" * name1 * ".jld2", Pgeom)
        save_object(datapath * "/" * name * "_Prob_" * name1 * ".jld2", Prisk)
    end
end