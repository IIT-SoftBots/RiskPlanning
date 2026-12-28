"""
Validation of planned paths under the hypotheses H2 and H3 of the first Risk Density paper. Both are the Monte Carlo of a
scene whose errors do not move: under H3 the error is drawn once, under H2 again at every small step of the path.

The truth to validate against is anything that `Scene` accepts: a `ScenarioSpec` with the true shapes, or a Risk Density
cost with its balls.
"""
module Simulation

using ..RiskCostsDefinitions
using ..Geometry
using ..Dynamics
using ..PlanningCore
using ..SolutionUtils
using ..ErrorModels
using ..Scenes
using ..MonteCarlo
using ..Scenarios: ScenarioSpec
using StaticArrays

export mc_simulation_h2, mc_simulation_h3, run_monte_carlo_validation
export mc_simulation_composite_h2, mc_simulation_composite_h3, run_composite_mc_validation

"Length of the steps between two draws under H2. Shorter steps give the same probability, longer ones miss returns."
const H2_STEP = 0.05

"Collision probability of a path through points, for a scene whose errors do not depend on the time."
_collision_probability(scene, path, n_samples; step = Inf) =
	length(path) < 2 ? 0.0 : simulate(scene, unit_speed_path(path); runs = n_samples, dt = step, stop = true, seed = rand(1:typemax(Int))).collision

"""
	mc_simulation_h2(path, truth, n_samples) -> Float64

Collision probability if every small step of the path meets a new draw of each obstacle, conditioned on no collision
during the step before. It does not depend on how the path is cut into segments, and tends to `1 - (1 - P₀) exp(-Λ)`
with the entry count `Λ`.
"""
mc_simulation_h2(path::AbstractVector{<:SVector}, truth, n_samples::Int) =
	_collision_probability(Scene(truth; error = RedrawnError), path, n_samples; step = H2_STEP)

"""
	mc_simulation_h3(path, truth, n_samples) -> Float64

Collision probability if each obstacle is drawn once and stands still.
"""
mc_simulation_h3(path::AbstractVector{<:SVector}, truth, n_samples::Int) =
	_collision_probability(Scene(truth; error = FrozenError), path, n_samples)

"""
	run_monte_carlo_validation(solution, truth; n_samples = 10000) -> (h2, h3)

Validate a planned path against the uncertain obstacles of `truth`, a scenario or a cost, which need not be the cost that
the planner used. A failed plan counts as a certain collision.
"""
function run_monte_carlo_validation(solution::PlannerSolution, truth; n_samples::Int = 10000)
	is_successful(solution) || return (h2 = 1.0, h3 = 1.0)
	isempty(_uncertain(truth)) && return (h2 = 0.0, h3 = 0.0)
	return (h2 = mc_simulation_h2(solution.path, truth, n_samples), h3 = mc_simulation_h3(solution.path, truth, n_samples))
end
_uncertain(cost::RiskCosts) = cost.obstacles
_uncertain(spec::ScenarioSpec) = spec.uncertain_obstacles

# --- Composite obstacles ---

_shape_center(b::AxisAlignedBox) = (b.lo + b.hi) / 2
_shape_center(b::Ball) = b.c
_law(::Val{:gaussian}, covariance) = GaussianContext(covariance)
_law(::Val{:cauchy}, covariance) = CauchyContext(covariance)

"Scene of a point robot among rigid bodies, each a vector of shapes around their common centre."
function _composite_scene(composites, covariances, dist_type, error)
	length(covariances) == length(composites) || throw(ArgumentError("Each composite obstacle needs one covariance."))
	obstacles = map(composites, covariances) do shapes, covariance
		center = sum(_shape_center, shapes) / length(shapes)
		Obstacle(CompoundShape([translate(s, -center) for s in shapes]), center, error(_law(Val(dist_type), covariance)))
	end
	origin = zero(_shape_center(first(first(composites))))
	return Scene(Robot(Ball(origin, zero(eltype(origin)))), obstacles)
end

"""
	mc_simulation_composite_h3(path, composite_obstacles, covariances; n_samples = 10000, dist_type = :gaussian)

Like `mc_simulation_h3` for obstacles that are vectors of shapes which move together. `dist_type` is `:gaussian` or `:cauchy`.
"""
mc_simulation_composite_h3(path, composites, covariances; n_samples::Int = 10000, dist_type::Symbol = :gaussian) =
	_collision_probability(_composite_scene(composites, covariances, dist_type, FrozenError), path, n_samples)

"Like `mc_simulation_h2` for obstacles that are vectors of shapes which move together."
mc_simulation_composite_h2(path, composites, covariances; n_samples::Int = 10000, dist_type::Symbol = :gaussian) =
	_collision_probability(_composite_scene(composites, covariances, dist_type, RedrawnError), path, n_samples; step = H2_STEP)

"""
	run_composite_mc_validation(solution, (composites, covariances); n_samples = 10000, dist_type = :gaussian) -> (h2, h3)

`run_monte_carlo_validation` for the composite obstacles of `get_lshape_decomposition_scenario`.
"""
function run_composite_mc_validation(solution::PlannerSolution, composite_data::Tuple; n_samples::Int = 10000, dist_type::Symbol = :gaussian)
	is_successful(solution) || return (h2 = 1.0, h3 = 1.0)
	composites, covariances = composite_data
	isempty(composites) && return (h2 = 0.0, h3 = 0.0)
	return (
		h2 = mc_simulation_composite_h2(solution.path, composites, covariances; n_samples, dist_type),
		h3 = mc_simulation_composite_h3(solution.path, composites, covariances; n_samples, dist_type),
	)
end

end # module Simulation
