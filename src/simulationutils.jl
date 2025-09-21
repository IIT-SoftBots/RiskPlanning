module Simulation

using ..RiskCostsDefinitions
using ..CollisionChecking
using ..Geometry
using StaticArrays
using LinearAlgebra
using Distributions
using ThreadsX
using Infiltrator

export mc_simulation_h2, mc_simulation_h3


"""
Performs a Monte Carlo simulation for H2, corrected to match the paper's logic.
"""
function mc_simulation_h2(path::AbstractVector{SVector{N,T}}, cost_func::RiskCosts, n_samples::Int) where {N,T}
    length(path) < 2 && return 0.0
    
    # Create distributions once for efficiency
    distributions = [MvNormal(obs.mean, Symmetric(obs.covariance)) for obs in cost_func.obstacles]
    radii = [obs.radius for obs in cost_func.obstacles]

    # ThreadsX.sum will run each trial in parallel
    n_collisions = ThreadsX.sum(1 for _ in 1:n_samples if _trial_h2_corrected!(path, distributions, radii))
    
    return n_collisions / n_samples
end

"""
Internal helper for a single H2 trial with corrected, independent rejection sampling.
"""
function _trial_h2_corrected!(
    path::AbstractVector{SVector{N,T}},
    distributions,
    radii
) where {N,T}
    
    num_obstacles = length(distributions)
    # Sample the initial state of the world for the first segment
    sampled_obstacles = [Ball(SVector{N,T}(rand(dist)), r) for (dist, r) in zip(distributions, radii)]

    # --- Check for collision on the first segment ---
    for k in 1:num_obstacles
        if sweep_intersecting(sampled_obstacles[k], path[1], path[2])
            return true # Collision in this trial
        end
    end

    # --- Iterate through all subsequent segments ---
    # The loop starts at the 3rd waypoint, corresponding to the 2nd segment
    for i in eachindex(path)[3:end]
        prev_segment_start = path[i-2]
        prev_segment_end = path[i-1]

        # --- Rejection Sampling Step ---
        # Identify which obstacles would have collided with the PREVIOUS segment
        would_collide_mask = Bool[sweep_intersecting(sampled_obstacles[k], prev_segment_start, prev_segment_end) for k in 1:num_obstacles]
        
        # While any obstacle is in a state inconsistent with past survival, re-sample ONLY that obstacle
        while any(would_collide_mask)
            for k in 1:num_obstacles
                if would_collide_mask[k]
                    # Re-sample only the conflicting obstacle
                    sampled_obstacles[k] = Ball(SVector{N,T}(rand(distributions[k])), radii[k])
                end
            end
            # Re-check the condition with the newly sampled obstacles
            would_collide_mask = Bool[sweep_intersecting(sampled_obstacles[k], prev_segment_start, prev_segment_end) for k in 1:num_obstacles]
        end

        # --- Forward Check Step ---
        # With a valid conditional sample, check for collision on the CURRENT segment
        current_segment_start = path[i-1]
        current_segment_end = path[i]
        
        for k in 1:num_obstacles
            if sweep_intersecting(sampled_obstacles[k], current_segment_start, current_segment_end)
                return true # A collision occurred in this trial
            end
        end
    end

    return false # No collision occurred in this trial
end



"""
    mc_simulation_h3(path, cost_func, n_samples) -> Float64

Performs a Monte Carlo simulation for hypothesis H3 (stopped process).
The uncertainty is sampled once at the beginning and remains static.
"""
function mc_simulation_h3(path::AbstractVector{SVector{N,T}}, cost_func::RiskCosts, n_samples::Int) where {N,T}
    length(path) < 2 && return 0.0
    # Helper function to sample and create a typed Ball TODO -> ugly but w\e for now
    sample_ball(dist, r)  = Ball(SVector{N,T}(rand(dist)), r)
    distributions = [MvNormal(obs.mean, Symmetric(obs.covariance)) for obs in cost_func.obstacles]
    radii = [obs.radius for obs in cost_func.obstacles]

    n_collisions = ThreadsX.sum(1 for _ in 1:n_samples if check_collision_h3(path, distributions, radii, sample_ball))
    return n_collisions / n_samples
end

function check_collision_h3(path, distributions, radii, sample_ball)
    # Sample all obstacle positions once at the beginning of the trial.
    sampled_obstacles = [sample_ball(dist, r) for (dist, r) in zip(distributions, radii)]
    for i in eachindex(path)[2:end]
        for obs in sampled_obstacles
             if sweep_intersecting(obs, path[i-1], path[i])
                return true 
            end
        end
    end
    return false 
end

end