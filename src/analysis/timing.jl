"Breakdown of the timers that a planner fills."
module TimingAnalysis

using TimerOutputs
using AbstractTrees
using Printf

export flatten_timer, analyze_timing_data
export rollup_percent, kernel_percent, add_other_bucket!

export collect_nodes, exclusive_map, kernel_rollup, rollup_level, print_rollup, print_top, print_kernel, rollup_level2_minus

"""
    flatten_timer(to::TimerOutput) -> Dict{String, Float64}

Converts a nested TimerOutput tree into a flat dictionary of { "SectionName" => Seconds }.
Entries are namespaced, e.g., "Main Loop/Steer/Inverse Problem".
Returns an empty dict if `to` is nothing.
"""
function flatten_timer(to::Nothing)
    return Dict{String, Float64}()
end

function flatten_timer(to::TimerOutput)
    results = Dict{String, Float64}()

    # Recursive helper to walk the tree
    function _traverse(section, prefix)
        # Iterate over (key=Name, value=TimerSection)
        for (name, child) in TimerOutputs.children(section)
            # TimerOutputs stores time in nanoseconds
            t_sec = TimerOutputs.time(child) / 1e9

            # Build the namespaced key
            full_key = isempty(prefix) ? name : "$prefix/$name"
            results[full_key] = t_sec

            # Recurse
            _traverse(child, full_key)
        end
    end

    _traverse(to, "")
    return results
end

"""
    analyze_timing_data(to::TimerOutput)

Analyzes the timer data to produce a summarized breakdown of High-Level (structural)
vs. Low-Level (computational) performance.

Returns a NamedTuple containing dictionaries of `(calls, percent_of_main_loop)`.
"""
function analyze_timing_data(to::TimerOutput)
    # 1. Locate Main Loop
    main_loop_section = nothing

    # Try finding "Main Loop" at root or one level deep
    if haskey(TimerOutputs.children(to), "Main Loop")
        main_loop_section = TimerOutputs.children(to)["Main Loop"]
    else
        for child in values(TimerOutputs.children(to))
            if haskey(TimerOutputs.children(child), "Main Loop")
                main_loop_section = TimerOutputs.children(child)["Main Loop"]
                break
            end
        end
    end

    if isnothing(main_loop_section)
        # If running just a sub-part or unit test, handle gracefully
        return nothing
    end

    total_time_ns = TimerOutputs.time(main_loop_section)
    total_time_sec = total_time_ns / 1e9

    # 2. Define Categories
    high_level_keys = ["Rewire", "Best Parent", "Find Neighbors in Range", "Steer", "Find Nearest", "Sample"]
    low_level_keys  = ["Steer: Cost Eval", "Steer: Inverse Problem", "Collision Check", "Constraint Check"]

    high_level_stats = Dict{String, Tuple{Int, Float64}}() # Name -> (Calls, %Time)
    low_level_accum  = Dict{String, Tuple{Int, Int64}}()   # Name -> (Calls, TotalNS)

    # 3. Recursive helper to find low level kernels anywhere in the subtree
    function _aggregate_low_level!(parent_section)
        for (name, child) in TimerOutputs.children(parent_section)
            # If this child IS a low level kernel, accumulate stats
            if name in low_level_keys
                curr = get(low_level_accum, name, (0, 0))
                low_level_accum[name] = (curr[1] + TimerOutputs.ncalls(child), curr[2] + TimerOutputs.time(child))
            end
            # Continue recursing down
            _aggregate_low_level!(child)
        end
    end

    # 4. Process Main Loop Children
    # We iterate the direct children of Main Loop to find High Level steps
    for (name, section) in TimerOutputs.children(main_loop_section)

        # A. High Level Stats
        if name in high_level_keys
            perc = 100.0 * TimerOutputs.time(section) / total_time_ns
            high_level_stats[name] = (TimerOutputs.ncalls(section), round(perc, digits=2))
        end

        # B. Low Level Stats (Direct children case, e.g., Collision Check in Main Loop)
        if name in low_level_keys
            curr = get(low_level_accum, name, (0, 0))
            low_level_accum[name] = (curr[1] + TimerOutputs.ncalls(section), curr[2] + TimerOutputs.time(section))
        end

        # C. Recurse to find nested low level kernels (e.g., Cost Eval inside Rewire)
        _aggregate_low_level!(section)
    end

    # 5. Finalize Low Level Percentages
    low_level_stats = Dict{String, Tuple{Int, Float64}}()
    for (name, (calls, ns)) in low_level_accum
        perc = 100.0 * ns / total_time_ns
        low_level_stats[name] = (calls, round(perc, digits=2))
    end

    return (
        total_time_sec = total_time_sec,
        high_level = high_level_stats,
        low_level = low_level_stats
    )
end

"""
    rollup_percent(roll::Dict{String,Tuple{Int,Int}}, total_seconds::Real)

Convert a rollup dict (time in ns) into a vector of (Label, TimeNS, Percent)
normalized by total wall time in seconds.
"""
function rollup_percent(roll::Dict{String,Tuple{Int,Int}}, total_seconds::Real)
	out = NamedTuple[]
	total_seconds <= 0 && return out
	for (label, (t_ns, _)) in roll
		percent = 100.0 * (t_ns / 1e9) / total_seconds
		push!(out, (Label=label, TimeNS=Int64(t_ns), Percent=percent))
	end
	return out
end

"""
    kernel_percent(per_kernel::Dict{String,Tuple{Int,Int}}, total_seconds::Real)

Convert a kernel rollup dict (time in ns) into a vector of (Label, TimeNS, Percent)
normalized by total wall time in seconds.
"""
function kernel_percent(per_kernel::Dict{String,Tuple{Int,Int}}, total_seconds::Real)
	out = NamedTuple[]
	total_seconds <= 0 && return out
	for (label, (t_ns, _)) in per_kernel
		percent = 100.0 * (t_ns / 1e9) / total_seconds
		push!(out, (Label=label, TimeNS=Int64(t_ns), Percent=percent))
	end
	return out
end

"""
    add_other_bucket!(entries::Vector{<:NamedTuple}; label="Other")

Append an "Other" bucket so percentages sum to 100.
"""
function add_other_bucket!(entries::Vector{<:NamedTuple}; label::String="Other")
	percent_sum = sum(entry.Percent for entry in entries)
	other = max(0.0, 100.0 - percent_sum)
	push!(entries, (Label=label, TimeNS=0, Percent=other))
	return entries
end

"""
Return a vector of (path, name, ncalls, time_ns, alloc_bytes) for every node.
`path` is like "Main Loop/Rewire/Graph Update".
"""
function collect_nodes(to::TimerOutput)
    out = Vector{NamedTuple{(:path,:name,:ncalls,:time_ns,:alloc),Tuple{String,String,Int,Int64,Int64}}}()

    function walk(section, prefix::String)
        for (name, child) in AbstractTrees.children(section)
            path = isempty(prefix) ? name : string(prefix, "/", name)
            push!(out, (path=path, name=name,
                        ncalls=TimerOutputs.ncalls(child),
                        time_ns=TimerOutputs.time(child),
                        alloc=TimerOutputs.allocated(child)))
            walk(child, path)
        end
    end

    walk(to, "")
    return out
end

"""
Compute exclusive time/alloc for each node: exclusive = node - sum(children).
Returns Dict(path => (exclusive_ns, exclusive_alloc)).
"""
function exclusive_map(to::TimerOutput)
    root = TimerOutputs.todict(to)
    out = Dict{String, NTuple{4, Int}}()

    function walk(node::Dict{String,Any}, path::String)
        inner = get(node, "inner_timers", Dict{String,Any}())

        t_incl = node["time_ns"]::Int
        a_incl = node["allocated_bytes"]::Int

        child_t = 0
        child_a = 0
        for child in values(inner)
            child_t += child["time_ns"]::Int
            child_a += child["allocated_bytes"]::Int
        end

        t_excl = t_incl - child_t
        a_excl = a_incl - child_a

        # store for this node (skip empty root path if you prefer)
        if !isempty(path)
            out[path] = (t_excl, a_excl, t_incl, a_incl)
        end

        for (name, child) in inner
            child_path = isempty(path) ? name : string(path, "/", name)
            walk(child, child_path)
        end
    end

    for (name, child) in get(root, "inner_timers", Dict{String,Any}())
        walk(child, name)
    end

    return out
end

"""
Kernel-only rollup. `kernels` is a Set of timer names you consider "low level".
Returns Dict(kernel_name => total_ns) and Dict(high_level_name => total_kernel_ns_inside_it).
"""
function kernel_rollup(to::TimerOutput; drop_tilde=true)
    d = TimerOutputs.todict(to)

    per_kernel = Dict{String,Tuple{Int,Int}}() # leaf_name => (time_ex_ns, alloc_ex_bytes)
    per_parent = Dict{String,Dict{String,Tuple{Int,Int}}}() # parent_path => Dict(leaf_name => totals)

    function walk(node::Dict{String,Any}, path::String)
        inner = get(node, "inner_timers", Dict{String,Any}())

        # if leaf: treat as kernel
        if isempty(inner)
            leaf_name = split(path, "/")[end]
            parent_path = join(split(path, "/")[1:end-1], "/")

            if drop_tilde && (startswith(leaf_name, "~") || endswith(leaf_name, "~") || occursin("~", leaf_name))
                return
            end

            t = node["time_ns"]::Int
            a = node["allocated_bytes"]::Int
            per_kernel[leaf_name] = get(per_kernel, leaf_name, (0,0)) .+ (t,a)

            pd = get!(per_parent, parent_path, Dict{String,Tuple{Int,Int}}())
            pd[leaf_name] = get(pd, leaf_name, (0,0)) .+ (t,a)
            return
        end

        for (name, child) in inner
            child_path = isempty(path) ? name : string(path, "/", name)
            walk(child, child_path)
        end
    end

    for (name, child) in get(d, "inner_timers", Dict{String,Any}())
        walk(child, name)
    end

    return per_kernel, per_parent
end

function print_kernel(per_kernel::Dict{String,Tuple{Int,Int}}; top=20)
    items = collect(per_kernel)
    sort!(items, by = x -> x[2][1], rev=true)
    println(rpad("Kernel (leaf name)", 30), rpad("time", 18), "alloc")
    println("-"^65)
    for (k,(t,a)) in Iterators.take(items, top)
        @printf("%-30s %-18s %s\n", k, fmt_time(t), fmt_bytes(a))
    end
end

function rollup_level(excl::Dict{String,NTuple{4,Int}}, level::Int)
    # level=1 => "Main Loop"
    # level=2 => "Main Loop/Rewire" etc.
    out = Dict{String,Tuple{Int,Int}}()
    for (path, (t_ex, a_ex, _, _)) in excl
        parts = split(path, "/")
        if length(parts) >= level
            key = join(parts[1:level], "/")
            out[key] = get(out, key, (0,0)) .+ (t_ex, a_ex)
        end
    end
    out
end

function print_rollup(roll::Dict{String,Tuple{Int,Int}}; top=20)
    items = collect(roll)
    sort!(items, by = x -> x[2][1], rev=true)
    println(rpad("Group", 35), rpad("exclusive time", 18), "exclusive alloc")
    println("-"^75)
    for (k,(t,a)) in Iterators.take(items, top)
        @printf("%-35s %-18s %s\n", k, fmt_time(t), fmt_bytes(a))
    end
end



## Nice printing

fmt_time(ns::Integer) = ns < 1_000 ? @sprintf("%d ns", ns) :
                        ns < 1_000_000 ? @sprintf("%.2f μs", ns/1e3) :
                        ns < 1_000_000_000 ? @sprintf("%.2f ms", ns/1e6) :
                        @sprintf("%.2f s", ns/1e9)

fmt_bytes(b::Integer) = b < 1024 ? @sprintf("%d B", b) :
                        b < 1024^2 ? @sprintf("%.2f KiB", b/1024) :
                        b < 1024^3 ? @sprintf("%.2f MiB", b/1024^2) :
                        @sprintf("%.2f GiB", b/1024^3)

function print_top(excl::Dict{String,NTuple{4,Int}};
                   by::Symbol = :exclusive_time, top::Int=15, drop_tilde::Bool=true)
    # by: :exclusive_time, :exclusive_alloc, :inclusive_time, :inclusive_alloc
    idx = by === :exclusive_time ? 1 :
          by === :exclusive_alloc ? 2 :
          by === :inclusive_time ? 3 : 4

    items = collect(excl)
    if drop_tilde
        filter!(((k,_),)->!occursin("/~", k) && !startswith(basename(k), "~") && !occursin("~", split(k, "/")[end]), items)
    end
    sort!(items, by = x -> x[2][idx], rev=true)

    println(rpad("Section", 45), rpad(string(by), 18), "alloc")
    println("-"^80)
    for (k,(t_ex,a_ex,t_in,a_in)) in Iterators.take(items, top)
        t = (idx==1 ? t_ex : idx==2 ? a_ex : idx==3 ? t_in : a_in)
        # show time + alloc together (exclusive time/alloc is usually what you want)
        @printf("%-45s %-18s %s\n", k, fmt_time(t_ex), fmt_bytes(a_ex))
    end
end

"""
Make a level-2 rollup, but subtract known-overhead child paths from their parent.

Example: subtract "Main Loop/Rewire/Graph Update" from the "Main Loop/Rewire" bucket.
"""
function rollup_level2_minus(ex::Dict{String,<:NTuple{4,Int64}};
                             subtract_children::Vector{String}=String[])
    # rollup at level 2: Dict("Main Loop/Rewire" => (t,a), ...)
    lvl2 = rollup_level(ex, 2)

    # Helper: add/subtract (time,alloc)
    add2((t1,a1),(t2,a2)) = (t1+t2, a1+a2)
    sub2((t1,a1),(t2,a2)) = (t1-t2, a1-a2)

    # Build a dict of level-2 child totals we want to subtract
    # child path like "Main Loop/Rewire/Graph Update" maps to parent "Main Loop/Rewire"
    to_sub = Dict{String,Tuple{Int64,Int64}}()
    for child in subtract_children
        # child must exist in ex (exclusive_map), otherwise it's already zero/absent
        haskey(ex, child) || continue
        parent = join(split(child, "/")[1:2], "/")
        # ex stores (t_ex, a_ex, t_inc, a_inc) — we want inclusive for that child subtree?
        # BUT: your ex already has inclusive in slots 3,4. For overhead removal we want inclusive.
        t = ex[child][3]
        a = ex[child][4]
        to_sub[parent] = haskey(to_sub, parent) ? add2(to_sub[parent], (t,a)) : (t,a)
    end

    # Apply subtraction
    out = Dict{String,Tuple{Int64,Int64}}()
    for (k, v) in lvl2
        out[k] = haskey(to_sub, k) ? sub2(v, to_sub[k]) : v
    end
    return out
end

end # module TimingAnalysis
