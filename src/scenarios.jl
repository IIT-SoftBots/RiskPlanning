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
export make_cc_problem
export decompose_shape, decompose_composite
export build_lshape_boxes, get_lshape_decomposition_scenario
export decorate_borders


# TODO this file is a mess, but w/e, function here get called just at the setup phase
# TODO for now the gaussian kw is just estetics, make it actually choose something

_get_bounding_ball(b::Ball) = b
_get_bounding_ball(b::AxisAlignedBox) = Ball((b.lo + b.hi) / 2, norm(b.hi - b.lo) / 2)

"""
    make_cc_problem(problem::PlanningProblem, safety_threshold::Float64) -> PlanningProblem

Transforms a risk-aware planning problem (e.g., set up with `RDProb`) into a 
Chance-Constrained problem.

1. Extracts uncertain obstacles from the original cost function.
2. Wraps the original collision checker in a `ChanceConstraintChecker`.
3. Replaces the cost function with `EuclideanLength`.
"""
function make_cc_problem(problem::PlanningProblem, safety_threshold::Float64)
    # 1. Validation: Ensure we have uncertainty data to work with
    if !(problem.bvp.cost isa RiskCosts)
        error("Input problem must have a RiskCosts cost function (e.g., RDProb) containing uncertain obstacles.")
    end

    # 2. Extract uncertain obstacles from the risk cost
    uncertain_obstacles = problem.bvp.cost.obstacles

    # 3. Create the ChanceConstraintChecker
    # This wraps the existing deterministic checker and adds the uncertainty check
    cc_checker = ChanceConstraintChecker(
        problem.checker, 
        uncertain_obstacles, 
        safety_threshold
    )

    # 4. Create a Euclidean BVP
    # CC-RRT* minimizes path length, not risk density
    euclidean_bvp = SteeringBVP(
        problem.bvp.dynamics,
        EuclideanLength(),
        problem.bvp.constraints
    )

    # 5. Return the new problem definition
    return PlanningProblem(
        problem.start,
        problem.goal,
        problem.workspace,
        cc_checker,
        euclidean_bvp
    )
end



"""
    get_paper_scenario() -> PlanningProblem

Constructs the specific planning problem described in the RD-RRT* paper,
with hardcoded obstacle locations and parameters, using the new `UncertainObstacle` struct.
"""
function get_paper_scenario(; cost_type=:RDProb, max_step=0.3, sev_case=1, lambda=0.01, inflation=1.0, dist_type=:gaussian)
    dim = 2
    T = Float64
    C = (dist_type == :gaussian) ? GaussianContext{2,T,4} : CauchyContext{2,T,4}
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
    # --- Ensure all elements are concretely typed SMatrix before creating the vector ---
    cov1 = SMatrix{2,2,T}(0.175, -0.082, -0.082, 0.134)
    cov2 = SMatrix{2,2,T}(0.059, -0.004, -0.004, 0.052) * 8 # Multiplication happens here
    cov3 = SMatrix{2,2,T}(0.7, 0.0, 0.0, 0.15)
    cov4 = SMatrix{2,2,T}(0.090, 0.002, 0.002, 0.101) * 2.5 # And here
    cov5 = SMatrix{2,2,T}(0.141, -0.059, -0.059, 0.157)
    cov6 = SMatrix{2,2,T}(0.107, 0.048, 0.048, 0.221)

    covariances = SMatrix{dim,dim,T}[cov1, cov2, cov3, cov4, cov5, cov6]
    radii = [0.2, 0.35, 0.17, 0.27, 0.1, 0.15] .* inflation
    severities1 = [2.1, 0.1, 5.0, 3.5, 2.5, 2.5]
    severities2 = [0.35, 5.0, 0.01, 0.27, 2.6, 1.5]
    
    # Select severities based on the case
    severities = (sev_case == 1) ? severities1 : severities2

    # Create the vector of UncertainObstacle structs
    unc_obstacles = [
        UncertainObstacle(means[i], covariances[i], radii[i], severities[i]; dist_type = dist_type)
        for i in eachindex(means)
    ]

    is_euclidean = cost_type != :RDProb && cost_type != :RDRisk && cost_type != :RDProbHybrid

    local checker, static_obst
    if is_euclidean
        new_det_obstacles = [Ball(o.mean, o.radius) for o in unc_obstacles]
        all_det_obstacles = vcat(det_obstacles, new_det_obstacles)
        checker = CollisionChecker(all_det_obstacles)
        static_obst = SVector{0, UncertainObstacle{2, T, C}}()
    else
        checker = CollisionChecker(det_obstacles)
        static_obst = SVector{6, UncertainObstacle{2, T, C}}(unc_obstacles)
    end
    
    # Create the BVP based on the desired cost type
    bvp = if cost_type == :RDProb
        RDProbSteering(static_obst, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(static_obst, T(max_step))
    elseif cost_type == :RDProbHybrid 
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
    inflation=1.0,
    dist_type=:gaussian
) where {N,T}

    N2 = N^2
    all_obstacles = Vector{SimpleConvexSet}(existing_obstacles)
    C = (dist_type == :gaussian) ? GaussianContext{N,T,N2} : CauchyContext{N,T,N2}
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

    unc_obstacles_generated = UncertainObstacle{N,T,C}[]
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
                
                push!(unc_obstacles_generated, UncertainObstacle(center, cov, radius, sev; dist_type=dist_type))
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
    dist_type=:gaussian,
    kwargs...
) where {N,T}
    
    det_obstacles, unc_obstacles_gen = generate_random_obstacles(n_det, n_unc, workspace; inflation=inflation, kwargs...)
    C = (dist_type == :gaussian) ? GaussianContext{N,T,N2} : CauchyContext{N,T,N2}

    is_euclidean = cost_type != :RDProb && cost_type != :RDRisk

    local checker, unc_obstacles
    if is_euclidean
        new_det_obstacles = [Ball(o.mean, o.radius) for o in unc_obstacles_gen]
        all_det_obstacles = vcat(det_obstacles, new_det_obstacles)
        checker = CollisionChecker(all_det_obstacles)
        unc_obstacles = SVector{0, UncertainObstacle{N, T, C}}()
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
    workspace::AxisAlignedBox{N,T},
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
    inflation = 1.0,
    dist_type=:gaussian
) where {N,T}
    
    N2 = N^2
    all_det_obstacles = SimpleConvexSet[]
    C = (dist_type == :gaussian) ? GaussianContext{N,T,N2} : CauchyContext{N,T,N2}
     # --- Deterministic Boxes ---
    for _ in 1:n_boxes
        for _attempt in 1:100
            # random side lengths per axis (works in 2D and 3D)
            box_dims = rand(SVector{N,T}) .* T(box_size_range[2] - box_size_range[1]) .+ T(box_size_range[1])
            lo = rand(workspace)
            hi = lo + box_dims

            if all(hi .<= workspace.hi)
                new_box = AxisAlignedBox(lo, hi)
                if !any(obs -> intersects(new_box, obs), all_det_obstacles)
                    push!(all_det_obstacles, new_box)
                    break
                end
            end
        end
    end

    # --- Deterministic Balls ---
    for _ in 1:n_balls
        for _attempt in 1:100
            radius = T(rand() * (ball_radius_range[2] - ball_radius_range[1]) + ball_radius_range[1])
            center = rand(workspace)
            new_ball = Ball(center, radius)

            if !any(obs -> intersects(new_ball, obs), all_det_obstacles)
                push!(all_det_obstacles, new_ball)
                break
            end
        end
    end

    # --- Generate Uncertain Obstacles ---
    unc_obstacles_vec = UncertainObstacle{N,T,C}[]
    # For checking overlaps, we'll use bounding balls for all deterministic obstacles
    bounding_balls_for_check = [_get_bounding_ball(obs) for obs in all_det_obstacles]

    scale_choices = collect(T(0.3):T(0.05):T(unc_covariance_scale))

    for _ in 1:n_unc
        for _attempt in 1:100
            radius = T((rand() * (unc_radius_range[2] - unc_radius_range[1]) + unc_radius_range[1]) * inflation)
            mean = rand(workspace)

            if !any(b -> intersects(Ball(mean, radius), b), bounding_balls_for_check)
                A = randn(SMatrix{N,N,T,N2})
                cov = (A' * A) * rand(scale_choices)
                sev = T(1.0)

                push!(unc_obstacles_vec, UncertainObstacle(mean, cov, radius, sev; dist_type=dist_type))
                push!(bounding_balls_for_check, Ball(mean, radius))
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
        static_unc_obstacles = SVector{0, UncertainObstacle{N,T,C}}()
    else
        checker = CollisionChecker(all_det_obstacles)
        static_unc_obstacles = SVector{length(unc_obstacles_vec), UncertainObstacle{N,T,C}}(unc_obstacles_vec)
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
    elseif cost_type == :RDProbHybrid 
        HybridSteering(static_unc_obstacles, T(lambda), T(max_step))
    else # Fallback to Euclidean 
        SteeringBVP(SingleIntegratorDynamics{N}(), EuclideanLength(), BoundedControlNorm(max_step))
    end

    return PlanningProblem(start_state, goal, workspace, checker, bvp)
end

"""
Generates a 'bug trap' scenario with a narrow passage, a classic challenge for RRTs.
Uniform samplers will struggle immensely, while goal-biased or frontier samplers
might perform better.
"""
function generate_narrow_passage_scenario(;
    max_step::T=0.3, cost_type=:RDProb, dim::Int=2, lambda=0.01, inflation=1.0, dist_type=:gaussian) where {T}

    workspace = AxisAlignedBox(SVector{dim,T}(0, 0), SVector{dim,T}(10, 10))
    start_state = SVector{dim,T}(1, 5)
    goal_state = SVector{dim,T}(9, 5)
    goal = GoalState(goal_state, 0.5)
    C = (dist_type == :gaussian) ? GaussianContext{dim,T,dim^2} : CauchyContext{dim,T,dim^2}

    det_obstacles = [
        # The two large walls creating the passage
        AxisAlignedBox(SVector{dim,T}(4.5, 0), SVector{dim,T}(5.5, 4.7)),
        AxisAlignedBox(SVector{dim,T}(4.5, 5.3), SVector{dim,T}(5.5, 10.0)),
    ]
    checker = CollisionChecker(det_obstacles)
    
    # No uncertain obstacles 
    unc_obstacles = SVector{0, UncertainObstacle{dim,T,C}}()

    bvp = if cost_type == :RDProb
        RDProbSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDProbHybrid 
        HybridSteering(unc_obstacles, T(lambda), T(max_step))
    else # Fallback to Euclidean
        SteeringBVP(SingleIntegratorDynamics{dim}(), EuclideanLength(), BoundedControlNorm(max_step))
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
    max_step::T=0.3, cost_type=:RDProb, dim::Int=2, lambda = 0.01, inflation=1.0, dist_type=:gaussian
) where {T}
    workspace = AxisAlignedBox(SVector{dim,T}(0, 0), SVector{dim,T}(12, 10))
    start_state = SVector{dim,T}(1, 1)
    goal_state = SVector{dim,T}(11, 1)
    goal = GoalState(goal_state, 0.5)
    C = (dist_type == :gaussian) ? GaussianContext{dim,T,dim^2} : CauchyContext{dim,T,dim^2}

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
    unc_obstacle = UncertainObstacle(mean, cov, radius, severity, dist_type=dist_type)

    is_euclidean = cost_type != :RDProb && cost_type != :RDRisk && cost_type != :RDProbHybrid

    local checker, unc_obstacles
    if is_euclidean
        new_det_obstacle = Ball(unc_obstacle.mean, unc_obstacle.radius)
        all_det_obstacles = vcat(det_obstacles, [new_det_obstacle])
        checker = CollisionChecker(all_det_obstacles)
        unc_obstacles = SVector{0, UncertainObstacle{dim,T,C}}()
    else
        checker = CollisionChecker(det_obstacles)
        unc_obstacles = SVector(unc_obstacle)
    end

    bvp = if cost_type == :RDProb
        RDProbSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDProbHybrid 
        HybridSteering(unc_obstacles, T(lambda), T(max_step))
    else # Fallback to Euclidean 
        SteeringBVP(SingleIntegratorDynamics{dim}(), EuclideanLength(), BoundedControlNorm(max_step))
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
    max_step::T=0.4, cost_type=:RDProb, dim::Int=2, lambda=0.01, inflation=1.0, dist_type=:gaussian
) where {T}
    workspace = AxisAlignedBox(SVector{dim,T}(0, 0), SVector{dim,T}(10, 16))
    start_state = SVector{dim,T}(5, 1.5)
    goal_state = SVector{dim,T}(5, 15.0)
    goal = GoalState(goal_state, 0.5)
    C = (dist_type == :gaussian) ? GaussianContext{dim,T,dim^2} : CauchyContext{dim,T,dim^2}

    det_obstacles = [
        AxisAlignedBox(SVector{dim,T}(1.0, 3.5), SVector{dim,T}(4.0, 13.0)),
        AxisAlignedBox(SVector{dim,T}(6.0, 3.5), SVector{dim,T}(9.0, 13.0)),
    ]
    
    unc_obstacles_defs = [
        # Flankers at the bottom (entrance)
        (SVector{dim,T}(2.0, 2.0), SMatrix{dim,dim,T}(1.2, -0.8, -0.8, 1.2), 0.3, 2.0),
        (SVector{dim,T}(8.0, 2.0), SMatrix{dim,dim,T}(1.2, 0.8, 0.8, 1.2), 0.3, 2.0),
        
        # High-risk blockers at the top (exit)
        (SVector{dim,T}(5.0, 13.5), SMatrix{dim,dim,T}(0.8, 0.0, 0.0, 0.4), 0.2, 10.0),
        (SVector{dim,T}(3.5, 13.0), SMatrix{dim,dim,T}(0.6, 0.2, 0.2, 0.6), 0.2, 8.0),
        (SVector{dim,T}(6.5, 13.0), SMatrix{dim,dim,T}(0.6, -0.2, -0.2, 0.6), 0.2, 8.0)
    ]
    unc_obstacles_list = [UncertainObstacle(d[1], d[2], d[3] * inflation, d[4], dist_type=dist_type) for d in unc_obstacles_defs]

    is_euclidean = cost_type != :RDProb && cost_type != :RDRisk && cost_type != :RDProbHybrid

    local checker, unc_obstacles
    if is_euclidean
        new_det_obstacles = [Ball(o.mean, o.radius) for o in unc_obstacles_list]
        all_det_obstacles = vcat(det_obstacles, new_det_obstacles)
        checker = CollisionChecker(all_det_obstacles)
        unc_obstacles = SVector{0, UncertainObstacle{dim,T,C}}()
    else
        checker = CollisionChecker(det_obstacles)
        unc_obstacles = SVector{length(unc_obstacles_list), UncertainObstacle{dim,T,C}}(unc_obstacles_list)
    end

    bvp = if cost_type == :RDProb
        RDProbSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(unc_obstacles, T(max_step))
    elseif cost_type == :RDProbHybrid 
        HybridSteering(unc_obstacles, T(lambda), T(max_step))
    else # Fallback to Euclidean 
        SteeringBVP(SingleIntegratorDynamics{dim}(), EuclideanLength(), BoundedControlNorm(max_step))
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
    max_step::T=0.3, cost_type=:RDProb, dim::Int=2, n_clutter=15, lambda=0.01, inflation=1.0, dist_type=:gaussian
) where {T}

    workspace = AxisAlignedBox(SVector{dim,T}(0, 0), SVector{dim,T}(15, 10))
    start_state = SVector{dim,T}(1, 5)
    goal_state = SVector{dim,T}(14, 5)
    goal = GoalState(goal_state, 0.5)
    C = (dist_type == :gaussian) ? GaussianContext{dim,T,dim^2} : CauchyContext{dim,T,dim^2}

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
    static_unc_obstacles = SVector{0, UncertainObstacle{dim,T,C}}()
    
    bvp = if cost_type == :RDProb
        RDProbSteering(static_unc_obstacles, T(max_step))
    elseif cost_type == :RDRisk
        RDRiskSteering(static_unc_obstacles, T(max_step))
    elseif cost_type == :RDProbHybrid 
        HybridSteering(static_unc_obstacles, T(lambda), T(max_step))
    else 
        SteeringBVP(SingleIntegratorDynamics{dim}(), EuclideanLength(), BoundedControlNorm(max_step))
    end

    return PlanningProblem(start_state, goal, workspace, checker, bvp)
end


"""
	decompose_shape(shape, ball_radius, covariance, severity; dist_type=:gaussian)

Decomposes a deterministic shape into a collection of `UncertainObstacle`s by
volume-filling it with balls of the given radius. Each ball becomes an uncertain
obstacle sharing the same covariance and severity.

Dispatches on `AxisAlignedBox{N}` and `Ball{N}` for N ∈ {2, 3}.
"""
function decompose_shape(
	shape::AxisAlignedBox{N,T}, ball_radius::T,
	covariance::SMatrix{N,N,T}, severity::T;
	dist_type::Symbol = :gaussian
) where {N,T}
	spacing = 2 * ball_radius
	obstacles = UncertainObstacle{N,T}[]

	# Build grid ranges along each axis
	ranges = [range(shape.lo[d] + ball_radius, shape.hi[d] - ball_radius; step=spacing) for d in 1:N]
	# If the range is empty (box too small), place at least one ball at the center
	if any(isempty, ranges)
		center = (shape.lo + shape.hi) / 2
		push!(obstacles, UncertainObstacle(center, covariance, ball_radius, severity; dist_type=dist_type))
		return obstacles
	end

	for coords in Iterators.product(ranges...)
		center = SVector{N,T}(coords...)
		push!(obstacles, UncertainObstacle(center, covariance, ball_radius, severity; dist_type=dist_type))
	end
	return obstacles
end

function decompose_shape(
	shape::Ball{N,T}, ball_radius::T,
	covariance::SMatrix{N,N,T}, severity::T;
	dist_type::Symbol = :gaussian
) where {N,T}
	spacing = 2 * ball_radius
	obstacles = UncertainObstacle{N,T}[]

	# Grid over the bounding box, keep only points inside the ball
	lo = shape.c .- shape.r
	hi = shape.c .+ shape.r
	ranges = [range(lo[d] + ball_radius, hi[d] - ball_radius; step=spacing) for d in 1:N]

	if any(isempty, ranges)
		push!(obstacles, UncertainObstacle(shape.c, covariance, ball_radius, severity; dist_type=dist_type))
		return obstacles
	end

	for coords in Iterators.product(ranges...)
		center = SVector{N,T}(coords...)
		# Keep balls whose center falls inside the big ball (allowing them to
		# protrude slightly ensures full volume coverage)
		if norm(center - shape.c) <= shape.r + 1e-10
			push!(obstacles, UncertainObstacle(center, covariance, ball_radius, severity; dist_type=dist_type))
		end
	end

	# If nothing fit (ball too small for grid), place one at center
	if isempty(obstacles)
		push!(obstacles, UncertainObstacle(shape.c, covariance, ball_radius, severity; dist_type=dist_type))
	end
	return obstacles
end

"""
	decompose_composite(shapes, ball_radius, covariance, severity; dist_type=:gaussian, dedup_tol=1e-6)

Decomposes a composite shape (a vector of `SimpleConvexSet`s that form a single rigid body)
into uncertain obstacles by volume-filling each constituent shape and deduplicating
overlapping centers (e.g. at the corner where two arms of an L-shape meet).
"""
function decompose_composite(
	shapes::Vector{<:SimpleConvexSet}, ball_radius::T,
	covariance::SMatrix{N,N,T}, severity::T;
	dist_type::Symbol = :gaussian, dedup_tol::T = T(1e-6)
) where {N,T}
	all_obs = UncertainObstacle{N,T}[]
	for shape in shapes
		append!(all_obs, decompose_shape(shape, ball_radius, covariance, severity; dist_type=dist_type))
	end

	# Deduplicate centers that are within dedup_tol of each other
	if length(all_obs) <= 1
		return all_obs
	end

	unique_obs = UncertainObstacle{N,T}[all_obs[1]]
	for i in 2:length(all_obs)
		is_dup = false
		for j in eachindex(unique_obs)
			if norm(all_obs[i].mean - unique_obs[j].mean) < dedup_tol
				is_dup = true
				break
			end
		end
		if !is_dup
			push!(unique_obs, all_obs[i])
		end
	end
	return unique_obs
end


"""
	build_lshape_boxes(center, arm_length, arm_width, orientation) -> Vector{AxisAlignedBox{2,T}}

Builds two `AxisAlignedBox`es forming an L-shape centered around `center`.

- `:right` orientation produces a `]` shape (vertical bar on the right, horizontal arms going left)
- `:left` orientation produces a `[` shape (vertical bar on the left, horizontal arms going right)

The L-shape is oriented so that the vertical bar spans `arm_length` vertically,
and the horizontal arms extend `arm_length` from the bar, each with thickness `arm_width`.
"""
function build_lshape_boxes(
	center::SVector{2,T}, arm_length::T, arm_width::T,
	orientation::Symbol
) where {T}
	half_v = arm_length / 2  # half the vertical span
	half_w = arm_width / 2   # half the arm thickness

	if orientation == :right  # ] shape
		# Vertical bar on the right side
		vbar = AxisAlignedBox(
			SVector{2,T}(center[1] + arm_length - arm_width, center[2] - half_v),
			SVector{2,T}(center[1] + arm_length, center[2] + half_v)
		)
		# Top horizontal arm going left (stops where vbar starts)
		top_arm = AxisAlignedBox(
			SVector{2,T}(center[1], center[2] + half_v - arm_width),
			SVector{2,T}(center[1] + arm_length - arm_width, center[2] + half_v)
		)
		# Bottom horizontal arm going left (stops where vbar starts)
		bot_arm = AxisAlignedBox(
			SVector{2,T}(center[1], center[2] - half_v),
			SVector{2,T}(center[1] + arm_length - arm_width, center[2] - half_v + arm_width)
		)
		return AxisAlignedBox{2,T}[vbar, top_arm, bot_arm]
        
	elseif orientation == :left  # [ shape
		# Vertical bar on the left side
		vbar = AxisAlignedBox(
			SVector{2,T}(center[1] - arm_length, center[2] - half_v),
			SVector{2,T}(center[1] - arm_length + arm_width, center[2] + half_v)
		)
		# Top horizontal arm going right (starts where vbar ends)
		top_arm = AxisAlignedBox(
			SVector{2,T}(center[1] - arm_length + arm_width, center[2] + half_v - arm_width),
			SVector{2,T}(center[1], center[2] + half_v)
		)
		# Bottom horizontal arm going right (starts where vbar ends)
		bot_arm = AxisAlignedBox(
			SVector{2,T}(center[1] - arm_length + arm_width, center[2] - half_v),
			SVector{2,T}(center[1], center[2] - half_v + arm_width)
		)
		return AxisAlignedBox{2,T}[vbar, top_arm, bot_arm]
	else
		error("Unknown L-shape orientation: $orientation. Use :right or :left.")
	end
end


"""
	get_lshape_decomposition_scenario(; kwargs...) -> Tuple{PlanningProblem, Tuple{Vector{Vector{SimpleConvexSet}}, Vector{SMatrix{2,2,Float64}}}}

Creates a scenario with two mirror-image L-shaped uncertain obstacles facing each other:

```
     ┐         ┌
     │   gap   │
  s> ┘         └  <g
```

The L-shapes are decomposed into balls of radius `ball_radius`, each becoming an
`UncertainObstacle` with the specified covariance. The scenario also includes:

- two deterministic blockers around the middle x-position, leaving a central
  "window" passage,
- a few extra uncertain balls placed near likely crossing regions.

Returns `(problem, composite_data)` where `composite_data` is
`(composites, covariances)` for use with `mc_simulation_composite_h2/h3`.
"""
function get_lshape_decomposition_scenario(;
	ball_radius::Float64 = 0.15,
	covariance::SMatrix{2,2,Float64} = SMatrix{2,2,Float64}(0.02, 0.0, 0.0, 0.02),
	severity::Float64 = 3.0,
	cost_type::Symbol = :RDProb,
	max_step::Float64 = 0.3,
	arm_length::Float64 = 3.5,
	arm_width::Float64 = 0.8,
	gap::Float64 = 3.0,
	lambda::Float64 = 0.01,
	dist_type::Symbol = :gaussian
)
	dim = 2
	T = Float64
	N2 = 4
	C = (dist_type == :gaussian) ? GaussianContext{dim,T,N2} : CauchyContext{dim,T,N2}

	# Workspace sized to fit the L-shapes with margin
	ws_width = 2 * arm_length + gap + 4.0  # margin on each side
	ws_height = arm_length + 4.0
	workspace = AxisAlignedBox(SVector{2,T}(0.0, 0.0), SVector{2,T}(ws_width, ws_height))

	center_y = ws_height / 2
	center_x = ws_width / 2

	# The gap is between the *inner edges* (vbar backs) of the two L-shapes.
	# For :right (]):  center is the LEFT edge (opening), L extends RIGHT by arm_length.
	#                  The vbar (inner back) is at center[1] + arm_length.
	# For :left  ([):  center is the RIGHT edge (opening), L extends LEFT by arm_length.
	#                  The vbar (inner back) is at center[1] - arm_length.
	# We want: vbar_right_of_left_L + gap = vbar_left_of_right_L
	#          left_center + arm_length + gap = right_center - arm_length
	#          right_center - left_center = gap + 2 * arm_length
	left_center_x = center_x - gap / 2 - arm_length
	right_center_x = center_x + gap / 2 + arm_length

	# Left L-shape: ] -- opening faces left, L body extends right from center
	left_center = SVector{2,T}(left_center_x, center_y)
	left_boxes = build_lshape_boxes(left_center, arm_length, arm_width, :right)

	# Right L-shape: [ -- opening faces right, L body extends left from center
	right_center = SVector{2,T}(right_center_x, center_y)
	right_boxes = build_lshape_boxes(right_center, arm_length, arm_width, :left)

	# Deterministic blockers at middle x, leaving a central "window" to pass through
	window_half_height = 0.85
	window_half_width = 0.35
	wall_margin = 0.0
	mid_x0 = center_x - window_half_width
	mid_x1 = center_x + window_half_width
	det_obstacles = SimpleConvexSet[
		AxisAlignedBox(
			SVector{2,T}(mid_x0, wall_margin),
			SVector{2,T}(mid_x1, center_y - window_half_height)
		),
		AxisAlignedBox(
			SVector{2,T}(mid_x0, center_y + window_half_height),
			SVector{2,T}(mid_x1, ws_height - wall_margin)
		),
	]

	# Additional uncertain balls around interesting crossing regions
	extra_ball_specs = [
		(
			SVector{2,T}(1.0, 6.5),
			SMatrix{2,2,T}(0.5, -0.2, -0.2, 0.1),
			0.22,
			severity
		),(
			SVector{2,T}(2.7, 0.4),
			SMatrix{2,2,T}(0.8, 0., 0., 0.05),
			0.3,
			severity
		),(
			SVector{2,T}(8.3, 6.5),
			SMatrix{2,2,T}(0.8, -0.2, -0.2, 0.8),
			0.5,
			severity
		),(
			SVector{2,T}(13.0, 0.5),
			SMatrix{2,2,T}(0.15, 0., 0., 0.4),
			0.22,
			severity
		)
	]
	extra_unc = UncertainObstacle{dim,T,C}[
		UncertainObstacle(spec[1], spec[2], spec[3], spec[4]; dist_type=dist_type)
		for spec in extra_ball_specs
	]
	extra_composites = Vector{SimpleConvexSet}[
		SimpleConvexSet[Ball(spec[1], spec[3])] for spec in extra_ball_specs
	]
	extra_covariances = [spec[2] for spec in extra_ball_specs]

	composites = Vector{SimpleConvexSet}[
		SimpleConvexSet[left_boxes...],
		SimpleConvexSet[right_boxes...],
	]
	append!(composites, extra_composites)

	# Decompose both L-shapes into uncertain obstacles
	left_unc = decompose_composite(left_boxes, ball_radius, covariance, severity; dist_type=dist_type)
	right_unc = decompose_composite(right_boxes, ball_radius, covariance, severity; dist_type=dist_type)
	all_unc = vcat(left_unc, right_unc, extra_unc)

	# Start and goal
	start_state = SVector{2,T}(2.5, center_y)
	goal_state = SVector{2,T}(ws_width - 2.5, center_y)
	goal = GoalState(goal_state, 0.3)

	checker = CollisionChecker(det_obstacles)

	is_euclidean = cost_type != :RDProb && cost_type != :RDRisk && cost_type != :RDProbHybrid

	local static_obst, bvp
	if is_euclidean
		# Convert uncertains to deterministic balls
		det_balls = SimpleConvexSet[Ball(o.mean, o.radius) for o in all_unc]
		checker = CollisionChecker(vcat(det_obstacles, det_balls))
		static_obst = SVector{0, UncertainObstacle{dim,T,C}}()
		bvp = SteeringBVP(SingleIntegratorDynamics{dim}(), EuclideanLength(), BoundedControlNorm(max_step))
	else
		n_obs = length(all_unc)
		static_obst = SVector{n_obs, UncertainObstacle{dim,T,C}}(all_unc)
		bvp = if cost_type == :RDProb
			RDProbSteering(static_obst, T(max_step))
		elseif cost_type == :RDRisk
			RDRiskSteering(static_obst, T(max_step))
		elseif cost_type == :RDProbHybrid
			HybridSteering(static_obst, T(lambda), T(max_step))
		end
	end

	problem = PlanningProblem(start_state, goal, workspace, checker, bvp)
	covariances = [covariance, covariance]
	append!(covariances, extra_covariances)
	return (problem, (composites, covariances))
end


"""
	get_simple_3d_scenario(; cost_type=:RDProb, max_step=1.0, lambda=1.0e-6, dist_type=:gaussian)

3D "Flappy Birds" scenario with two barrier walls perpendicular to the travel axis (x),
each having two passage holes at different heights. Every passage is guarded by an
uncertain obstacle with a different risk profile:

- **Perpendicular covariance** (in front of passage): blocks the opening → high risk
- **Parallel covariance** (inside passage): spreads along travel → low risk
- **Slanted covariance** (after passage): forces steering → medium risk
- **Small perpendicular** (moderate cov): partially blocks → medium-low risk

Additional deterministic and uncertain obstacles add clutter.
"""
function get_simple_3d_scenario(; cost_type=:RDProb, max_step=1.0, lambda = 1.0e-6, dist_type=:gaussian)
	N = 3
	N2 = 9
	T = Float64

	workspace = AxisAlignedBox(SVector{N,T}(0.0, 0.0, 0.0), SVector{N,T}(10.0, 10.0, 10.0))
	C = (dist_type == :gaussian) ? GaussianContext{N,T,N2} : CauchyContext{N,T,N2}

	start_state = SVector{N,T}(1.0, 5.0, 5.0)
	goal_state  = SVector{N,T}(9.0, 5.0, 5.0)
	goal = GoalState(goal_state, 0.5)

	# =============================================
	# Wall 1 at x ∈ [3.5, 4.5]
	# Holes: low (y∈[2,4], z∈[1,3]) and high (y∈[6,8], z∈[7,9])
	# Build as 5 AABBs: top, bottom, middle-left, middle-right, center-fill
	# =============================================
	w1x0, w1x1 = 3.5, 4.5

	wall1 = AxisAlignedBox{N,T}[
		# Bottom slab: z ∈ [0, 1] (below both holes)
		AxisAlignedBox(SVector{N,T}(w1x0, 0.0, 0.0), SVector{N,T}(w1x1, 10.0, 1.0)),
		# Top slab: z ∈ [9, 10] (above both holes)
		AxisAlignedBox(SVector{N,T}(w1x0, 0.0, 9.0), SVector{N,T}(w1x1, 10.0, 10.0)),
		# Middle slab: z ∈ [3, 7] (between the two holes vertically)
		AxisAlignedBox(SVector{N,T}(w1x0, 0.0, 3.0), SVector{N,T}(w1x1, 10.0, 7.0)),
		# Left column for low hole: y ∈ [0, 2], z ∈ [1, 3]
		AxisAlignedBox(SVector{N,T}(w1x0, 0.0, 1.0), SVector{N,T}(w1x1, 2.0, 3.0)),
		# Right column for low hole: y ∈ [4, 10], z ∈ [1, 3]
		AxisAlignedBox(SVector{N,T}(w1x0, 4.0, 1.0), SVector{N,T}(w1x1, 10.0, 3.0)),
		# Left column for high hole: y ∈ [0, 6], z ∈ [7, 9]
		AxisAlignedBox(SVector{N,T}(w1x0, 0.0, 7.0), SVector{N,T}(w1x1, 6.0, 9.0)),
		# Right column for high hole: y ∈ [8, 10], z ∈ [7, 9]
		AxisAlignedBox(SVector{N,T}(w1x0, 8.0, 7.0), SVector{N,T}(w1x1, 10.0, 9.0)),
	]

	# =============================================
	# Wall 2 at x ∈ [6.5, 7.5]
	# Holes: mid-low (y∈[5,7], z∈[2,4]) and mid-high (y∈[1,3], z∈[6,8])
	# =============================================
	w2x0, w2x1 = 6.5, 7.5

	wall2 = AxisAlignedBox{N,T}[
		# Bottom slab: z ∈ [0, 2]
		AxisAlignedBox(SVector{N,T}(w2x0, 0.0, 0.0), SVector{N,T}(w2x1, 10.0, 2.0)),
		# Top slab: z ∈ [8, 10]
		AxisAlignedBox(SVector{N,T}(w2x0, 0.0, 8.0), SVector{N,T}(w2x1, 10.0, 10.0)),
		# Middle slab: z ∈ [4, 6] (between the two holes)
		AxisAlignedBox(SVector{N,T}(w2x0, 0.0, 4.0), SVector{N,T}(w2x1, 10.0, 6.0)),
		# Left column for mid-low hole: y ∈ [0, 5], z ∈ [2, 4]
		AxisAlignedBox(SVector{N,T}(w2x0, 0.0, 2.0), SVector{N,T}(w2x1, 5.0, 4.0)),
		# Right column for mid-low hole: y ∈ [7, 10], z ∈ [2, 4]
		AxisAlignedBox(SVector{N,T}(w2x0, 7.0, 2.0), SVector{N,T}(w2x1, 10.0, 4.0)),
		# Left column for mid-high hole: y ∈ [0, 1], z ∈ [6, 8]
		AxisAlignedBox(SVector{N,T}(w2x0, 0.0, 6.0), SVector{N,T}(w2x1, 1.0, 8.0)),
		# Right column for mid-high hole: y ∈ [3, 10], z ∈ [6, 8]
		AxisAlignedBox(SVector{N,T}(w2x0, 3.0, 6.0), SVector{N,T}(w2x1, 10.0, 8.0)),
	]

	# =============================================
	# Extra deterministic clutter
	# =============================================
	det_clutter = SimpleConvexSet[
		AxisAlignedBox(SVector{N,T}(1.5, 7.5, 0.0), SVector{N,T}(2.5, 9.5, 2.0)),
		Ball(SVector{N,T}(5.5, 2.0, 8.0), 0.8),
		AxisAlignedBox(SVector{N,T}(8.0, 0.0, 0.0), SVector{N,T}(9.5, 2.0, 2.0)),
	]

	det_obstacles = vcat(wall1, wall2, det_clutter)

	# =============================================
	# Uncertain obstacles at passages
	# =============================================

	# Wall 1, low passage (y∈[2,4], z∈[1,3]): PERPENDICULAR in front → high risk
	# Large covariance in y-z (blocks opening), small in x
	unc1 = UncertainObstacle(
		SVector{N,T}(3.0, 3.0, 2.0),
		SMatrix{3,3,T}(
			0.05, 0.0, 0.0,
			0.0,  0.6, 0.0,
			0.0,  0.0, 0.6
		),
		0.4, 3.0; dist_type=dist_type
	)

	# Wall 1, high passage (y∈[6,8], z∈[7,9]): PARALLEL inside → low risk
	# Large covariance along x (travel), small in y-z
	unc2 = UncertainObstacle(
		SVector{N,T}(4.0, 7.0, 8.0),
		SMatrix{3,3,T}(
			0.8, 0.0, 0.0,
			0.0, 0.08, 0.0,
			0.0, 0.0, 0.08
		),
		0.35, 2.0; dist_type=dist_type
	)

	# Wall 2, mid-low passage (y∈[5,7], z∈[2,4]): SLANTED just after → medium risk
	# Covariance rotated ~45° in x-z plane
	unc3 = UncertainObstacle(
		SVector{N,T}(8.0, 6.0, 3.0),
		SMatrix{3,3,T}(
			0.4, 0.0, 0.3,
			0.0, 0.1, 0.0,
			0.3, 0.0, 0.4
		),
		0.35, 2.5; dist_type=dist_type
	)

	# Wall 2, mid-high passage (y∈[1,3], z∈[6,8]): SMALL PERPENDICULAR → medium-low risk
	unc4 = UncertainObstacle(
		SVector{N,T}(7.0, 2.0, 7.0),
		SMatrix{3,3,T}(
			0.08, 0.0,  0.0,
			0.0,  0.25, 0.0,
			0.0,  0.0,  0.25
		),
		0.3, 1.5; dist_type=dist_type
	)

	# =============================================
	# Extra uncertain obstacles (clutter)
	# =============================================

	# Between walls, medium covariance
	unc5 = UncertainObstacle(
		SVector{N,T}(5.5, 5.0, 5.0),
		SMatrix{3,3,T}(
			0.3, 0.0, 0.0,
			0.0, 0.3, 0.0,
			0.0, 0.0, 0.3
		),
		0.4, 2.0; dist_type=dist_type
	)

	# Near start, low severity
	unc6 = UncertainObstacle(
		SVector{N,T}(2.0, 3.0, 7.0),
		SMatrix{3,3,T}(
			0.15, 0.0, 0.0,
			0.0,  0.4, 0.0,
			0.0,  0.0, 0.15
		),
		0.3, 1.0; dist_type=dist_type
	)

	# Near goal, moderate
	unc7 = UncertainObstacle(
		SVector{N,T}(8.5, 8.0, 4.0),
		SMatrix{3,3,T}(
			0.2,  0.05, 0.0,
			0.05, 0.2,  0.0,
			0.0,  0.0,  0.3
		),
		0.35, 2.0; dist_type=dist_type
	)

	# Above wall 1
	unc8 = UncertainObstacle(
		SVector{N,T}(4.0, 5.0, 9.5),
		SMatrix{3,3,T}(
			0.2, 0.0, 0.0,
			0.0, 0.5, 0.0,
			0.0, 0.0, 0.1
		),
		0.3, 1.5; dist_type=dist_type
	)

	unc_obstacles = [unc1, unc2, unc3, unc4, unc5, unc6, unc7, unc8]
	l = length(unc_obstacles)

	is_euclidean = cost_type != :RDProb && cost_type != :RDRisk && cost_type != :RDProbHybrid

	local checker, bvp
	if is_euclidean
		extra_balls = [Ball(o.mean, o.radius) for o in unc_obstacles]
		checker = CollisionChecker(vcat(det_obstacles, extra_balls))
		bvp = SteeringBVP(
			SingleIntegratorDynamics{N}(),
			EuclideanLength(),
			BoundedControlNorm(T(max_step))
		)
	else
		checker = CollisionChecker(det_obstacles)
		static_obst = SVector{l, UncertainObstacle{N,T,C}}(unc_obstacles)
		bvp = if cost_type == :RDProb
			RDProbSteering(static_obst, T(max_step))
		elseif cost_type == :RDRisk
			RDRiskSteering(static_obst, T(max_step))
		elseif cost_type == :RDProbHybrid
			HybridSteering(static_obst, T(lambda), T(max_step))
		end
	end

	return PlanningProblem(start_state, goal, workspace, checker, bvp)
end


"""
	decorate_borders(problem; kwargs...) -> PlanningProblem

Takes a scenario with deterministic obstacles and places small uncertain obstacles
along their exposed borders, creating a probabilistic safety margin.

Only implemented for 2D scenarios. Exposed faces are those not occluded by another
deterministic obstacle or the workspace boundary.

# Keywords
- `spacing::Real = 0.3`: distance between decoration obstacle centers along each edge
- `ball_radius::Real = 0.1`: radius of each decorating uncertain obstacle
- `covariance_scale::Real = 0.05`: the isotropic covariance is `covariance_scale * I`
- `severity::Real = 1.0`: severity of decorating obstacles
- `dist_type::Symbol = :gaussian`: distribution type
"""
function decorate_borders(
	problem::PlanningProblem{N,T};
	spacing::Real = 0.2,
	ball_radius::Real = 0.01,
	covariance_scale::Real = 0.001,
	severity::Real = 1.0,
	dist_type::Symbol = :gaussian
) where {N,T}
	N > 2 && error("Border decoration is only implemented for 2D scenarios.")

	N2 = N^2
	C = (dist_type == :gaussian) ? GaussianContext{N,T,N2} : CauchyContext{N,T,N2}
	cov = SMatrix{N,N,T}(covariance_scale * I)
	r = T(ball_radius)
	sev = T(severity)
	sp = T(spacing)

	boxes = problem.checker.boxes
	balls = problem.checker.balls
	ws = problem.workspace

	decoration = UncertainObstacle{N,T}[]

	# Helper: check if a point is inside workspace and not inside any deterministic obstacle
	function is_exposed(pt::SVector{N,T})
		pt ∉ ws && return false
		for b in boxes
			pt ∈ b && return false
		end
		for b in balls
			pt ∈ b && return false
		end
		return true
	end

	# Decorate AxisAlignedBox edges
	for box in boxes
		# 4 edges in 2D, defined by (axis, side)
		for axis in 1:2
			for side in (:lo, :hi)
				# The coordinate of this face along the normal axis
				face_val = (side == :lo) ? box.lo[axis] : box.hi[axis]
				# Outward normal direction
				normal = zeros(SVector{N,T})
				offset = (side == :lo) ? -r : r
				normal = setindex(normal, offset, axis)

				# The tangent axis
				tang = (axis == 1) ? 2 : 1
				t_lo = box.lo[tang]
				t_hi = box.hi[tang]

				n_pts = max(1, round(Int, (t_hi - t_lo) / sp))
				for k in 0:n_pts
					t_val = t_lo + k * (t_hi - t_lo) / n_pts
					# Build the point on the face
					pt = if axis == 1
						SVector{N,T}(face_val, t_val)
					else
						SVector{N,T}(t_val, face_val)
					end
					# Test exposure: slightly outside the face
					test_pt = pt + normal
					if is_exposed(test_pt)
						push!(decoration, UncertainObstacle(pt, cov, r, sev; dist_type=dist_type))
					end
				end
			end
		end
	end

	# Decorate workspace walls (inward-facing)
	for axis in 1:2
		for side in (:lo, :hi)
			face_val = (side == :lo) ? ws.lo[axis] : ws.hi[axis]
			# Inward normal (opposite to outward)
			normal = zeros(SVector{N,T})
			offset = (side == :lo) ? r : -r
			normal = setindex(normal, offset, axis)

			tang = (axis == 1) ? 2 : 1
			t_lo = ws.lo[tang]
			t_hi = ws.hi[tang]

			n_pts = max(1, round(Int, (t_hi - t_lo) / sp))
			for k in 0:n_pts
				t_val = t_lo + k * (t_hi - t_lo) / n_pts
				pt = if axis == 1
					SVector{N,T}(face_val, t_val)
				else
					SVector{N,T}(t_val, face_val)
				end
				# Test point slightly inside the workspace
				test_pt = pt + normal
				if is_exposed(test_pt)
					push!(decoration, UncertainObstacle(pt, cov, r, sev; dist_type=dist_type))
				end
			end
		end
	end

	# Decorate Ball borders (circle in 2D)
	for ball in balls
		circumference = 2π * ball.r
		n_pts = max(4, round(Int, circumference / sp))
		for k in 0:(n_pts - 1)
			θ = 2π * k / n_pts
			dir = SVector{N,T}(cos(θ), sin(θ))
			pt = ball.c + ball.r * dir
			test_pt = ball.c + (ball.r + r) * dir
			if is_exposed(test_pt)
				push!(decoration, UncertainObstacle(pt, cov, r, sev; dist_type=dist_type))
			end
		end
	end

	# Merge with existing uncertain obstacles (if any)
	existing_unc = UncertainObstacle{N,T}[]
	if problem.bvp.cost isa RiskCosts
		for obs in problem.bvp.cost.obstacles
			push!(existing_unc, obs)
		end
	end

	all_unc = vcat(existing_unc, decoration)
	n_total = length(all_unc)

	# Rebuild the problem with augmented uncertain obstacles
	if n_total == 0
		return problem  # nothing to decorate
	end

	static_obst = SVector{n_total, UncertainObstacle{N,T,C}}(all_unc)

	# Determine cost type from original problem
	orig_cost = problem.bvp.cost
	max_step = T(problem.bvp.constraints.b)
	bvp = if orig_cost isa RDProb || !(orig_cost isa RiskCosts)
		RDProbSteering(static_obst, max_step)
	elseif orig_cost isa RDRisk
		RDRiskSteering(static_obst, max_step)
	elseif orig_cost isa RDProbHybrid
		HybridSteering(static_obst, orig_cost.λ, max_step)
	else
		RDProbSteering(static_obst, max_step)
	end

	return PlanningProblem(problem.start, problem.goal, ws, problem.checker, bvp)
end


end
