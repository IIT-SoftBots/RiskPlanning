module ProfileAnalyzer

using Profile
using ..RiskPlanning # To ensure we can see module names if needed

export get_profile_stats

# Configuration: Map function symbols to your readable labels
const HIGH_LEVEL_MAP = Dict(
    :rewire_neighbors! => "Rewire",
    :choose_best_parent => "Best Parent",
    :find_neighbors_in_range! => "Find Neighbors",
    :steer_towards => "Steer",
    :find_nearest_neighbor => "Find Nearest",
    :sample => "Sample"
)

# Functions that define "Low Level" work
# We look for these symbols anywhere deeper in the stack
const LOW_LEVEL_KERNELS = Set([
    :is_free_motion,
    :is_free_state,
    :inverse_problem,
    # Cost functions usually appear as the type name acting as a functor
    # We can catch generic cost evaluations by module or common names
    :risk_density_single, 
    :evaluate_path_cost,
    # If you use the BVP functor:
    Symbol("(::SteeringBVP)"),
    Symbol("(::RDProb)"),       # Add your specific cost types here if needed
    Symbol("(::RDProbHybrid)"),
    Symbol("(::RDRisk)")
])

function get_profile_stats(data, lidict, total_wall_time)
    # Structure: Dict("HighLevel" => Dict("LowLevel" => seconds))
    # We use "Overhead" to denote time spent in the High Level function 
    # but NOT in a known Low Level kernel.
    stats = Dict{String, Dict{String, Float64}}()
    
    # Initialize keys for consistency
    for label in values(HIGH_LEVEL_MAP)
        stats[label] = Dict("Self/Overhead" => 0.0, "Collision Check" => 0.0, "Cost Eval" => 0.0)
    end

    # Total samples in this profile batch
    total_samples = 0

    # 'data' is a flat vector of instruction pointers. 0 is a delimiter between stack traces.
    # We iterate through the raw buffer.
    idx = 1
    while idx <= length(data)
        if data[idx] == 0
            idx += 1
            continue
        end
        
        # We are extracting one full stack trace here
        total_samples += 1
        
        current_hl = nothing
        current_ll = nothing
        
        # Walk up the stack for this sample until we hit a 0
        while idx <= length(data) && data[idx] != 0
            ip = data[idx]
            frame = lidict[ip]
            func_sym = frame.func
            
            # 1. Identify High Level Context (Keep the deepest one if nested, or top one? 
            # Usually HL functions call LL, so HL is higher in stack (later in data array usually, 
            # but Profile format is leaf-first).
            # Profile `data` is usually leaf-first (instruction pointer at idx is leaf).
            
            if haskey(HIGH_LEVEL_MAP, func_sym)
                current_hl = HIGH_LEVEL_MAP[func_sym]
            end
            
            # 2. Identify Low Level Kernel
            if func_sym in LOW_LEVEL_KERNELS
                if func_sym == :is_free_motion || func_sym == :is_free_state
                    current_ll = "Collision Check"
                else
                    current_ll = "Cost Eval"
                end
            end
            
            # Also catch cost functors by looking at the file/module if function name is obscure
            # (Optional refinement)
            
            idx += 1
        end
        
        # 3. Categorize the sample
        if !isnothing(current_hl)
            category = isnothing(current_ll) ? "Self/Overhead" : current_ll
            
            # Accumulate (we will convert to time later)
            d = stats[current_hl]
            d[category] = get(d, category, 0.0) + 1.0
        end
    end
    
    # Convert counts to seconds
    # time_per_sample = total_wall_time / total_samples
    # BUT: 'total_samples' includes everything (GC, Main Loop wrapper, etc).
    # It is safer to use the ratio of the captured stack.
    
    time_per_sample = total_wall_time / total_samples

    for (hl, subdict) in stats
        for (ll, count) in subdict
            subdict[ll] = count * time_per_sample
        end
    end
    
    return stats
end

end