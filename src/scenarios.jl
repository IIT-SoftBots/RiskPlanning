module Scenarios

using ..Geometry
using ..CollisionChecking
using ..Dynamics
using ..RiskCostsDefinitions
using ..PlanningCore
using StaticArrays
using Random
using LinearAlgebra
using Infiltrator
using IterTools

export get_paper_scenario, generate_random_scenario
export generate_narrow_passage_scenario, generate_local_minimum_scenario
export generate_complex_scenario, generate_funnel_trap_scenario, generate_cluttered_passage_scenario
export get_simple_3d_scenario


# TODO this file is pretty ugly

_get_bounding_ball(b::Ball) = b
_get_bounding_ball(b::AxisAlignedBox) = Ball((b.lo + b.hi) / 2, norm(b.hi - b.lo) / 2)


"""
    get_paper_scenario() -> PlanningProblem

Constructs the specific planning problem described in the RD-RRT* paper,
with hardcoded obstacle locations and parameters, using the new `UncertainObstacle` struct.
"""
function get_paper_scenario(; cost_type=:RDProb, max_step=0.3, sev_case=1, lambda=0.01, inflation=1.0)
    dim = 2
    T = Float64
    workspace = AxisAlignedBox(SVector{dim,T}(0.0, 0.0), SVector{dim,T}(8.5, 5.0))
    start_state = SVector{dim,T}(1.0, 4.0)
    goal_state = SVector{dim,T}(8.0, 2.0)
    goal = GoalState(goal_state, 0.05)

    det_obstacles = [
        AxisAlignedBox(SVector(2.5, 2.0), SVector(3.0, 5.0)),
        AxisAlignedBox(SVector(3.5, 0.0), SVector(4.5, 3.0)),
        AxisAlignedBox(SVector(5.0, 2.5), SVector(6.75, 4.75)),
        AxisAlignedBox(SVector(5.0, 0.0), SVector(8.0, 1.5))
    ]
    
    # Data from the paper
    means = [
        SVector(4.0, 4.5), SVector(0.75, 2.5), SVector(5.9, 2.1),
        SVector(2.7, 1.6), SVector(7.6, 4.5), SVector(7.15, 2.5)
    ]
# --- FIX: Ensure all elements are concretely typed SMatrix before creating the vector ---
cov1 = SMatrix{2,2,T}(0.175, -0.082, -0.082, 0.134)
cov2 = SMatrix{2,2,T}(0.059, -0.004, -0.004, 0.052) * 8 # Multiplication happens here
cov3 = SMatrix{2,2,T}(0.7, 0.0, 0.0, 0.15)
cov4 = SMatrix{2,2,T}(0.090, 0.002, 0.002, 0.101) * 2.5 # And here
cov5 = SMatrix{2,2,T}(0.141, -0.059, -0.059, 0.157)
cov6 = SMatrix{2,2,T}(0.107, 0.048, 0.048, 0.221)

# Now, the array is constructed from variables of the *same concrete type*.
covariances = SMatrix{dim,dim,T}[cov1, cov2, cov3, cov4, cov5, cov6]
    radii = [0.2, 0.35, 0.17, 0.27, 0.1, 0.15] .* inflation
    severities1 = [2.1, 0.1, 5.0, 3.5, 2.5, 2.5]
    severities2 = [0.35, 5.0, 0.01, 0.27, 2.6, 1.5]
    
    # Select severities based on the case
    severities = (sev_case == 1) ? severities1 : severities2

    # Create the vector of UncertainObstacle structs
    unc_obstacles = [
        UncertainObstacle(means[i], covariances[i], radii[i], severities[i])
        for i in eachindex(means)
    ]

    is_euclidean = cost_type != :RDProb && cost_type != :RDRisk && cost_type != :RDProbHybrid

    local checker, static_obst
    if is_euclidean
        new_det_obstacles = [Ball(o.mean, o.radius) for o in unc_obstacles]
        all_det_obstacles = vcat(det_obstacles, new_det_obstacles)
        checker = CollisionChecker(all_det_obstacles)
        static_obst = SVector{0, UncertainObstacle{2, T}}()
    else
        checker = CollisionChecker(det_obstacles)
        static_obst = SVector{6, UncertainObstacle{2, T}}(unc_obstacles)
    end
    
    # Create the BVP based on the desired cost type
    bvp = if cost_type == :RDProb
        RDProbSteering(static_obst, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(static_obst, T(max_step))
    elseif cost_type == :RDProbHybrid # NEW CASE
        HybridSteering(static_obst, T(lambda), T(max_step))
    else # Fallback to Euclidean 
        SteeringBVP(SingleIntegratorDynamics{2}(), EuclideanLength(), BoundedControlNorm(max_step))
    end

    return PlanningProblem(start_state, goal, workspace, checker, bvp)
end


"""
    generate_random_obstacles(
        n_det::Int, n_unc::Int, workspace::AxisAlignedBox;
        existing_obstacles=[],
        det_size_range=(0.2, 1.0),
        unc_radius_range=(0.1, 0.4),
        unc_severity_range=(1.0, 5.0),
        unc_covariance_scale=0.1
    ) -> (Vector{<:SimpleConvexSet}, Vector{UncertainObstacle})

A powerful utility to generate random, non-overlapping obstacles.
"""
function generate_random_obstacles(
    n_det::Int, n_unc::Int, workspace::AxisAlignedBox{N,T};
    existing_obstacles::Vector{<:SimpleConvexSet} = SimpleConvexSet[], # Add default
    det_size_range=(0.2, 1.0),
    unc_radius_range=(0.1, 0.4),
    unc_severity_range=(1.0, 5.0),
    unc_covariance_scale=0.1,
    inflation=1.0
) where {N,T}

    all_obstacles = Vector{SimpleConvexSet}(existing_obstacles)
    
    det_obstacles_generated = SimpleConvexSet[]
    
    # Generate deterministic obstacles (using Balls for simplicity in random generation)
    for _ in 1:n_det
        for attempt in 1:200 # More attempts for denser packing
            size = rand() * (det_size_range[2] - det_size_range[1]) + det_size_range[1]
            center = rand(workspace)
            # Use a Ball for the new obstacle for simple intersection checks
            new_obs = Ball(center, size/2) 
            
            # --- FIX: Use the robust `intersects` function ---
            if !any(existing_obs -> intersects(new_obs, existing_obs), all_obstacles)
                push!(all_obstacles, new_obs)
                push!(det_obstacles_generated, new_obs)
                break
            end
        end
    end

    unc_obstacles_generated = UncertainObstacle{N,T}[]
    for _ in 1:n_unc
         for attempt in 1:200
            radius = (rand() * (unc_radius_range[2] - unc_radius_range[1]) + unc_radius_range[1]) * inflation
            center = rand(workspace)
            
            # --- FIX: Use the robust `intersects` function ---
            # Treat the uncertain obstacle as a Ball for this placement check
            new_obs_ball = Ball(center, radius)
            if !any(existing_obs -> intersects(new_obs_ball, existing_obs), all_obstacles)
                A = randn(SMatrix{N, N, T})
                cov = A' * A * unc_covariance_scale
                sev = rand() * (unc_severity_range[2] - unc_severity_range[1]) + unc_severity_range[1]
                
                push!(unc_obstacles_generated, UncertainObstacle(center, cov, radius, sev))
                push!(all_obstacles, new_obs_ball) # Add to list for subsequent checks
                break
            end
        end
    end
    
    return det_obstacles_generated, unc_obstacles_generated
end


"""
    generate_random_scenario(args...; kwargs...) -> PlanningProblem

Creates a complete random planning problem. Ensures start and goal are collision-free.
"""
function generate_random_scenario(
    workspace::AxisAlignedBox{N,T};
    n_det=5, n_unc=5,
    cost_type=:RDProb, # :RDProb, :RDRisk, etc.
    max_step=0.5,
    inflation=1.0,
    kwargs...
) where {N,T}
    
    det_obstacles, unc_obstacles_gen = generate_random_obstacles(n_det, n_unc, workspace; inflation=inflation, kwargs...)

    is_euclidean = cost_type != :RDProb && cost_type != :RDRisk

    local checker, unc_obstacles
    if is_euclidean
        new_det_obstacles = [Ball(o.mean, o.radius) for o in unc_obstacles_gen]
        all_det_obstacles = vcat(det_obstacles, new_det_obstacles)
        checker = CollisionChecker(all_det_obstacles)
        unc_obstacles = []
    else
        checker = CollisionChecker(det_obstacles)
        unc_obstacles = unc_obstacles_gen
    end

    # Generate collision-free start and goal
    start_state = rand_free_state(checker, workspace)
    goal_state = rand_free_state(checker, workspace)
    goal = GoalState(goal_state, 0.5)

    # Create the BVP
    bvp = if cost_type == :RDProb
        RDProbSteering(unc_obstacles, max_step)
    elseif cost_type == :RDRisk
        RDRiskSteering(unc_obstacles, max_step)
    else # Fallback to Euclidean
        SteeringBVP(SingleIntegratorDynamics{N}(), EuclideanLength(), BoundedControlNorm(max_step))
    end

    return PlanningProblem(start_state, goal, workspace, checker, bvp)
end

"""
    generate_complex_scenario(;
        workspace = AxisAlignedBox(SVector(0.0, 0.0), SVector(15.0, 10.0)),
        n_boxes = 8,
        n_balls = 8,
        n_unc = 6,
        box_size_range = (0.5, 2.5),
        ball_radius_range = (0.3, 1.2),
        unc_radius_range = (0.2, 0.5),
        min_start_goal_dist = 7.0,
        cost_type = :RDProb,
        max_step = 0.4
    ) -> PlanningProblem

Generates a complex, random planning problem with a mix of deterministic shapes.

This function improves upon simple random generation by:
1.  Generating both AxisAlignedBox and Ball obstacles.
2.  Ensuring the start and goal points are sufficiently far apart.
3.  Attempting to find a start/goal pair that does not have a trivial straight-line solution,
    making the planning problem more challenging and meaningful.
"""
function generate_complex_scenario(
    ;
    workspace::AxisAlignedBox{N,T} = AxisAlignedBox(SVector(0.0, 0.0), SVector(15.0, 10.0)),
    n_boxes::Int = 8,
    n_balls::Int = 8,
    n_unc::Int = 6,
    box_size_range = (0.5, 2.5),
    ball_radius_range = (0.3, 1.2),
    unc_radius_range = (0.2, 0.5),
    unc_covariance_scale = 1.0,
    min_start_goal_dist = 7.0,
    cost_type = :RDProb,
    max_step = 0.4,
    lambda = 0.01,
    inflation = 1.0
) where {N,T}
    
    all_det_obstacles = SimpleConvexSet[]

    # --- Generate Deterministic Obstacles (Boxes first, as they are less flexible) ---
    for _ in 1:n_boxes
        for attempt in 1:100 # Try 100 times to place an obstacle
            width = rand() * (box_size_range[2] - box_size_range[1]) + box_size_range[1]
            height = rand() * (box_size_range[2] - box_size_range[1]) + box_size_range[1]
            lo = rand(workspace)
            hi = lo + SVector(width, height)
            
            # Ensure the box is within the workspace
            if all(hi .<= workspace.hi)
                new_box = AxisAlignedBox(lo, hi)
                # Check for overlap with existing obstacles
                if !any(obs -> intersects(new_box, obs), all_det_obstacles)
                    push!(all_det_obstacles, new_box)
                    break
                end
            end
        end
    end
    
    for _ in 1:n_balls
        for attempt in 1:100
            radius = rand() * (ball_radius_range[2] - ball_radius_range[1]) + ball_radius_range[1]
            center = rand(workspace)
            new_ball = Ball(center, radius)
            
            if !any(obs -> intersects(new_ball, obs), all_det_obstacles)
                push!(all_det_obstacles, new_ball)
                break
            end
        end
    end

    # --- Generate Uncertain Obstacles ---
    unc_obstacles_vec = UncertainObstacle{N,T}[]
    # For checking overlaps, we'll use bounding balls for all deterministic obstacles
    bounding_balls_for_check = [_get_bounding_ball(obs) for obs in all_det_obstacles]

    for _ in 1:n_unc
        for attempt in 1:100
            radius = (rand() * (unc_radius_range[2] - unc_radius_range[1]) + unc_radius_range[1]) * inflation
            mean = rand(workspace)
            
            # Check for overlaps with deterministic and other uncertain obstacles
            if !any(b -> intersects(Ball(mean, radius), b), bounding_balls_for_check)
                A = randn(SMatrix{N, N, T})
                cov = A' * A * rand(collect(0.3:0.05:unc_covariance_scale))
                sev = 1.0 # Default severity
                
                new_unc = UncertainObstacle(mean, cov, radius, sev)
                push!(unc_obstacles_vec, new_unc)
                push!(bounding_balls_for_check, Ball(mean, radius)) # Add for next checks
                break
            end
        end
    end

    is_euclidean = cost_type != :RDProb && cost_type != :RDRisk && cost_type != :RDProbHybrid

    local checker, static_unc_obstacles
    if is_euclidean
        new_det_obstacles = [Ball(o.mean, o.radius) for o in unc_obstacles_vec]
        current_det_obstacles = vcat(all_det_obstacles, new_det_obstacles)
        checker = CollisionChecker(current_det_obstacles)
        static_unc_obstacles = SVector{0, UncertainObstacle{N,T}}()
    else
        checker = CollisionChecker(all_det_obstacles)
        static_unc_obstacles = SVector{length(unc_obstacles_vec), UncertainObstacle{N,T}}(unc_obstacles_vec)
    end

    # --- Generate a non-trivial Start and Goal ---
    start_state, goal_state = nothing, nothing
    for _ in 1:100 # Max attempts to find a good pair
        s = rand_free_state(checker, workspace)
        g = rand_free_state(checker, workspace)
        
        # Criteria: far apart AND no direct line-of-sight
        if norm(s - g) > min_start_goal_dist && !is_free_motion(checker, s, g)
            start_state, goal_state = s, g
            break
        end
    end

    if isnothing(start_state) # Fallback if a non-trivial pair isn't found
        @warn "Could not generate a non-trivial start/goal pair. Falling back to simple generation."
        start_state = rand_free_state(checker, workspace)
        goal_state = rand_free_state(checker, workspace)
    end
    
    goal = GoalState(goal_state, 0.5)

    # --- Create the BVP and Final Problem ---
    bvp = if cost_type == :RDProb
        RDProbSteering(static_unc_obstacles, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(static_unc_obstacles, T(max_step))
    elseif cost_type == :RDProbHybrid # NEW CASE
        HybridSteering(static_unc_obstacles, T(lambda), T(max_step))
    else # Fallback to Euclidean 
        SteeringBVP(SingleIntegratorDynamics{2}(), EuclideanLength(), BoundedControlNorm(max_step))
    end

    return PlanningProblem(start_state, goal, workspace, checker, bvp)
end


"""
Generates a 'bug trap' scenario with a narrow passage, a classic challenge for RRTs.
Uniform samplers will struggle immensely, while goal-biased or frontier samplers
might perform better.
"""
function generate_narrow_passage_scenario(;
    max_step::T=0.3, cost_type=:RDProb, dim::Int=2, lambda=0.01, inflation=1.0) where {T}

    workspace = AxisAlignedBox(SVector{dim,T}(0, 0), SVector{dim,T}(10, 10))
    start_state = SVector{dim,T}(1, 5)
    goal_state = SVector{dim,T}(9, 5)
    goal = GoalState(goal_state, 0.5)

    det_obstacles = [
        # The two large walls creating the passage
        AxisAlignedBox(SVector{dim,T}(4.5, 0), SVector{dim,T}(5.5, 4.7)),
        AxisAlignedBox(SVector{dim,T}(4.5, 5.3), SVector{dim,T}(5.5, 10.0)),
    ]
    checker = CollisionChecker(det_obstacles)
    
    # No uncertain obstacles to keep the focus on the geometric challenge
    unc_obstacles = SVector{0, UncertainObstacle{dim,T}}()

    bvp = if cost_type == :RDProb
        RDProbSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDProbHybrid # NEW CASE
        HybridSteering(unc_obstacles, T(lambda), T(max_step))
    else # Fallback to Euclidean
        SteeringBVP(SingleIntegratorDynamics{2}(), EuclideanLength(), BoundedControlNorm(max_step))
    end

    return PlanningProblem(start_state, goal, workspace, checker, bvp)
end


"""
Generates a scenario with two paths to the goal:
1. A short, direct path guarded by a high-risk uncertain obstacle.
2. A long, winding, but safe path around a deterministic obstacle.

This tests whether a sampler can avoid the temptation of the 'greedy' path.
Frontier samplers might get stuck on the risky path, while Dispersed or
risk-aware samplers might find the safer, globally better one.
"""
function generate_local_minimum_scenario(;
    max_step::T=0.3, cost_type=:RDProb, dim::Int=2, lambda = 0.01, inflation=1.0
) where {T}
    workspace = AxisAlignedBox(SVector{dim,T}(0, 0), SVector{dim,T}(12, 10))
    start_state = SVector{dim,T}(1, 1)
    goal_state = SVector{dim,T}(11, 1)
    goal = GoalState(goal_state, 0.5)

    det_obstacles = [
        # A large U-shaped obstacle forcing a long detour
        AxisAlignedBox(SVector{dim,T}(3, 2), SVector{dim,T}(9, 8)),
        AxisAlignedBox(SVector{dim,T}(2, 2), SVector{dim,T}(3, 9)),
        AxisAlignedBox(SVector{dim,T}(9, 2), SVector{dim,T}(10, 9)),
    ]
    
    # A single, high-variance uncertain obstacle guarding the direct path
    mean = SVector{dim,T}(6.0, 1.0)
    cov = SMatrix{dim,dim,T}(2.5, 0, 0, 0.5) # High variance horizontally
    radius = 0.2 * inflation
    severity = 10.0 # High severity
    unc_obstacle = UncertainObstacle(mean, cov, radius, severity)

    is_euclidean = cost_type != :RDProb && cost_type != :RDRisk && cost_type != :RDProbHybrid

    local checker, unc_obstacles
    if is_euclidean
        new_det_obstacle = Ball(unc_obstacle.mean, unc_obstacle.radius)
        all_det_obstacles = vcat(det_obstacles, [new_det_obstacle])
        checker = CollisionChecker(all_det_obstacles)
        unc_obstacles = SVector{0, UncertainObstacle{dim,T}}()
    else
        checker = CollisionChecker(det_obstacles)
        unc_obstacles = SVector(unc_obstacle)
    end

    bvp = if cost_type == :RDProb
        RDProbSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDProbHybrid # NEW CASE
        HybridSteering(unc_obstacles, T(lambda), T(max_step))
    else # Fallback to Euclidean 
        SteeringBVP(SingleIntegratorDynamics{2}(), EuclideanLength(), BoundedControlNorm(max_step))
    end

    return PlanningProblem(start_state, goal, workspace, checker, bvp)
end

"""
    generate_funnel_trap_scenario(; ... )

Implements a scenario based on the user's "funnel trap" drawing.

A V-shaped deterministic obstacle configuration creates a funnel that appears to be
the most direct route to the goal. However, the narrow exit of this funnel is
blocked by a cluster of high-risk uncertain obstacles. This baits greedy,
heuristic-driven samplers into a dead-end, forcing a costly backtrack.

The true optimal path requires avoiding the funnel entirely and taking one of the
side routes, which may be guarded by less severe uncertain obstacles. This is a
strong test for escaping local cost minima.
"""
function generate_funnel_trap_scenario(;
    max_step::T=0.4, cost_type=:RDProb, dim::Int=2, lambda=0.01, inflation=1.0
) where {T}
    workspace = AxisAlignedBox(SVector{dim,T}(0, 0), SVector{dim,T}(10, 16))
    start_state = SVector{dim,T}(5, 1.5)
    goal_state = SVector{dim,T}(5, 15.0)
    goal = GoalState(goal_state, 0.5)

    # Use two large boxes to create the V-shaped funnel.
    # We can approximate the rotated bars with long, thin AxisAlignedBoxes.
    det_obstacles = [
        # This is an approximation of the user's drawing
        AxisAlignedBox(SVector{dim,T}(1.0, 3.5), SVector{dim,T}(4.0, 13.0)),
        AxisAlignedBox(SVector{dim,T}(6.0, 3.5), SVector{dim,T}(9.0, 13.0)),
    ]
    
    # Create the cluster of 3 uncertain obstacles blocking the funnel's exit.
    # Create the 2 uncertain obstacles flanking the entrance.
    unc_obstacles_defs = [
        # Flankers at the bottom (entrance)
        (SVector{dim,T}(2.0, 2.0), SMatrix{dim,dim,T}(1.2, -0.8, -0.8, 1.2), 0.3, 2.0),
        (SVector{dim,T}(8.0, 2.0), SMatrix{dim,dim,T}(1.2, 0.8, 0.8, 1.2), 0.3, 2.0),
        
        # High-risk blockers at the top (exit)
        (SVector{dim,T}(5.0, 13.5), SMatrix{dim,dim,T}(0.8, 0.0, 0.0, 0.4), 0.2, 10.0),
        (SVector{dim,T}(3.5, 13.0), SMatrix{dim,dim,T}(0.6, 0.2, 0.2, 0.6), 0.2, 8.0),
        (SVector{dim,T}(6.5, 13.0), SMatrix{dim,dim,T}(0.6, -0.2, -0.2, 0.6), 0.2, 8.0)
    ]
    unc_obstacles_list = [UncertainObstacle(d[1], d[2], d[3] * inflation, d[4]) for d in unc_obstacles_defs]

    is_euclidean = cost_type != :RDProb && cost_type != :RDRisk && cost_type != :RDProbHybrid

    local checker, unc_obstacles
    if is_euclidean
        new_det_obstacles = [Ball(o.mean, o.radius) for o in unc_obstacles_list]
        all_det_obstacles = vcat(det_obstacles, new_det_obstacles)
        checker = CollisionChecker(all_det_obstacles)
        unc_obstacles = SVector{0, UncertainObstacle{dim,T}}()
    else
        checker = CollisionChecker(det_obstacles)
        unc_obstacles = SVector{length(unc_obstacles_list), UncertainObstacle{dim,T}}(unc_obstacles_list)
    end

    bvp = if cost_type == :RDProb
        RDProbSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDProbHybrid # NEW CASE
        HybridSteering(unc_obstacles, T(lambda), T(max_step))
    else # Fallback to Euclidean 
        SteeringBVP(SingleIntegratorDynamics{2}(), EuclideanLength(), BoundedControlNorm(max_step))
    end

    return PlanningProblem(start_state, goal, workspace, checker, bvp)
end

"""
    generate_cluttered_passage_scenario(;
        max_step::T=0.3, cost_type=:RDProb, dim::Int=2
    ) -> PlanningProblem

Generates a scenario with two topologically distinct paths to the goal:
1. A short, direct path through a narrow passage.
2. A longer, but wider, path around the central obstacle block.

The free space is also populated with random clutter, making it a robust test
for various sampling strategies.
"""
function generate_cluttered_passage_scenario(;
    max_step::T=0.3, cost_type=:RDProb, dim::Int=2, n_clutter=15, lambda=0.01, inflation=1.0
) where {T}

    workspace = AxisAlignedBox(SVector{dim,T}(0, 0), SVector{dim,T}(15, 10))
    start_state = SVector{dim,T}(1, 5)
    goal_state = SVector{dim,T}(14, 5)
    goal = GoalState(goal_state, 0.5)

    # Central block with the narrow passage
    central_block = [
        AxisAlignedBox(SVector{dim,T}(7, 0), SVector{dim,T}(8, 4.7)),
        AxisAlignedBox(SVector{dim,T}(7, 5.3), SVector{dim,T}(8, 10.0)),
    ]

    # Use the existing utility to generate non-overlapping clutter
    # The central block is passed as an existing obstacle to avoid overlaps
    clutter_obstacles, unc_obstacles_gen = generate_random_obstacles(
        n_clutter, 0, workspace; # n_det, n_unc
        existing_obstacles=central_block,
        det_size_range=(0.2, 0.8),
        inflation=inflation
    )

    all_obstacles = [central_block; clutter_obstacles]
    checker = CollisionChecker(all_obstacles)
    
    # Use an empty SVector for the uncertain obstacles in this geometric challenge
    static_unc_obstacles = SVector{0, UncertainObstacle{dim,T}}()
    
    bvp = if cost_type == :RDProb
        RDProbSteering(static_unc_obstacles, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(static_unc_obstacles, T(max_step))
    elseif cost_type == :RDProbHybrid # NEW CASE
        HybridSteering(static_unc_obstacles, T(lambda), T(max_step))
    else 
        SteeringBVP(SingleIntegratorDynamics{2}(), EuclideanLength(), BoundedControlNorm(max_step))
    end

    return PlanningProblem(start_state, goal, workspace, checker, bvp)
end


function get_simple_3d_scenario(; cost_type=:RDProb, max_step=1.0, lambda = 1.0e-6)
    N = 3
    T = Float64
    
    # 1. Workspace: A 10x10x10 cube
    workspace = AxisAlignedBox(SVector{N,T}(0,0,0), SVector{N,T}(10,10,10))
    
    # 2. Start and Goal (Opposite corners)
    start_state = SVector{N,T}(1.0, 1.0, 1.0)
    goal_state  = SVector{N,T}(9.0, 9.0, 9.0)
    goal = GoalState(goal_state, 0.5)

    # 3. Deterministic Obstacles (Blocks in the way)
    det_obstacles = [
        # A large floor block forcing the robot to fly up
        AxisAlignedBox(SVector(3.0, 3.0, 0.0), SVector(7.0, 7.0, 4.0)),
        # A sphere floating near the goal
        Ball(SVector(8.0, 8.0, 6.0), 1.0)
    ]
    
    # 4. Uncertain Obstacles (Risky clouds)
    # Define a risky region that blocks the "over the top" route slightly
    mean1 = SVector(5.0, 5.0, 6.0)
    # 3x3 Covariance Matrix (diagonal for simplicity, ellipsoidal shape)
    cov1  = SMatrix{3,3,T}(
        0.5, 0.0, 0.0,
        0.0, 0.5, 0.0,
        0.0, 0.0, 0.2
    )
    obs1 = UncertainObstacle(mean1, cov1, 0.5, 2.0) # radius=0.5, severity=2.0

    unc_obstacles = [obs1]

    # 5. Setup Collision Checker and Cost Function
    # (Note: For visualization logic, we usually put unc obstacles in the cost function 
    # and determinstic ones in the checker, though RDProb handles uncertains as "soft" costs)
    
    if cost_type == :RDProb
        # Pure Euclidean checker for deterministic obstacles
        checker = CollisionChecker(det_obstacles)
        
        # Risk cost for uncertain obstacles
        static_obst = SVector{1, UncertainObstacle{N,T}}(unc_obstacles)
        bvp = RDProbSteering(static_obst, T(max_step))
    elseif cost_type == :RDRisk

        checker = CollisionChecker(det_obstacles)
        
        # Risk cost for uncertain obstacles
        static_obst = SVector{1, UncertainObstacle{N,T}}(unc_obstacles)
        bvp = RDRiskSteering(static_obst, T(max_step))
    elseif cost_type == :RDProbHybrid 

        checker = CollisionChecker(det_obstacles)
        
        # Risk cost for uncertain obstacles
        static_obst = SVector{1, UncertainObstacle{N,T}}(unc_obstacles)
        bvp = HybridSteering(static_obst, T(lambda), T(max_step))
    else # Fallback to Standard RRT* (Treat uncertains as deterministic balls)
        extra_balls = [Ball(o.mean, o.radius) for o in unc_obstacles]
        checker = CollisionChecker(vcat(det_obstacles, extra_balls))
        
        bvp = SteeringBVP(
            SingleIntegratorDynamics{3}(), 
            EuclideanLength(), 
            BoundedControlNorm(T(max_step))
        )
    end

    return PlanningProblem(start_state, goal, workspace, checker, bvp)
end


end # module Scenarios
