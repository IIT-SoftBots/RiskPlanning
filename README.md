# RiskPlanning.jl

## Overview
RiskPlanning.jl is a Julia framework for risk-aware motion planning. It implements Risk Density RRT* (RD-RRT*), an extension of RRT* for environments with deterministic and uncertain obstacles. The planner can optimize either collision probability or risk (probability x severity) over continuous paths, and it is designed to be modular: you can plug in different samplers, neighbor-finders, and cost models.

Short abstract (adapted from the paper):
We study planning under uncertainty by minimizing collision probability or risk (probability x severity) rather than only enforcing chance constraints. We introduce Risk Density RRT* (RD-RRT*), which builds on a continuous-path collision probability approximation, and show through benchmarks that it finds significantly safer paths than standard alternatives such as inflated-obstacle RRT* and Chance-Constrained RRT*. We also analyze practical aspects like cost regularization and discuss how the induced risk-aware topology can help represent risk structure in the environment.

## Quickstart (ramp)

### 0) Install Julia
Download Julia from https://julialang.org/downloads/.

Tested with Julia 1.12 and 1.11.

### 1) Instantiate the project
From the repository root:

```bash
julia --project -e 'using Pkg; Pkg.instantiate()'
```

This activates the project environment and installs dependencies.

### 2) Run the example script (recommended)
`prova.jl` is the standard sanity-check script.

```bash
julia --project scripts/prova.jl
```

You should see log output and a Makie plot window showing the planned path.

Note about DrWatson/@quickactivate:
`scripts/prova.jl` uses `@quickactivate` and `DrWatson`. That macro is resolved from your global Julia environment (not the project environment).
If you do not want DrWatson installed globally, you can remove `using DrWatson` and `@quickactivate` from `scripts/prova.jl`, and instead activate the project manually:

```julia
using Pkg
Pkg.activate(@__DIR__ * "/..")
```

(or use `]activate .` from the Julia REPL).

### 3) Minimal inline example (no DrWatson dependency)
This is the smallest in-README example:

```julia
using RiskPlanning
using GLMakie

problem = get_paper_scenario(cost_type = :RDProb)

planner = RRTStar(
    n_samples = 5000,
    sampler = FrontierSampler(goal_bias = 0.05)
)

solution = plan!(planner, problem, make_ntree_finder)

if is_successful(solution)
    summarize_solution(solution, problem, planner)
    fig = plot_solution(problem, solution)
    display(fig)
else
    @error "Planning failed to find a solution."
end
```

## Mix-and-match knobs (kwargs)
Most constructors expose keyword arguments so you can swap cost models, obstacle distributions, and planner behavior without changing the pipeline:

- Scenarios (e.g., `get_paper_scenario`, `generate_complex_scenario`):
  common kwargs include `cost_type` (`:RDProb`, `:RDRisk`, `:RDProbHybrid`), `max_step`, `lambda`, `inflation`, `dist_type` (`:gaussian` or `:cauchy`), plus scenario-specific geometry parameters.
- Planner (`RRTStar(...)`):
  typical knobs include `n_samples`, `sampler`, `search_radius_factor`, `cost_steer_threshold`, `propagate_cost`, `max_time`, `radius_computer`, and `max_neighbors`.
- Neighbor-finder:
  choose at call time with `plan!(planner, problem, make_ntree_finder)` (or `make_kdtree_finder`, `make_brute_tree_finder`).

## CC-RRT* (chance-constrained variant)
To run CC-RRT*, first create a scenario with uncertainty, then convert it:

```julia
problem = get_paper_scenario(cost_type = :RDProb)
cc_problem = make_cc_problem(problem, 0.95)  # safety threshold
solution = plan!(planner, cc_problem, make_ntree_finder)
```

`make_cc_problem` replaces the collision checker with a chance-constraint checker and swaps the cost to Euclidean length.

## Main Components
- Core planning types (`src/planning_core.jl`): `PlanningProblem`, `PlannerSolution`, `AbstractPlanner`, `plan!`.
- Risk costs (`src/risk_costs_definitions.jl`, `src/risk_computation.jl`): definitions and computation of risk density, risk probability, hybrid cost, and steering.
- Planners (`src/planners/RRT.jl`): RRT* scaffold (`RRTStar`) with risk-aware steering and cost evaluation.
- Samplers (`src/sampling_utils.jl`): `UniformSampler`, `FrontierSampler`, `MahalanobisFrontierSampler`, `HybridSampler`, etc.
- Neighbor finders (`src/neighbor_finders.jl`): KD-Tree, N-Tree, brute force.
- Scenarios and utilities (`src/scenarios.jl`, `src/plotting.jl`, `src/reporting_utils.jl`): predefined scenarios and plotting/benchmark reporting.

## Project Structure
```
src/
  RiskPlanning.jl
  planning_core.jl
  risk_costs_definitions.jl
  risk_computation.jl
  planners/
    RRT.jl
  sampling_utils.jl
  neighbor_finders.jl
  scenarios.jl
  plotting.jl
  reporting_utils.jl
scripts/
  prova.jl                  # quick sanity check
  analysis_*.jl             # analysis scripts
  reproducepaperplots.jl    # paper plots
  benchmarks/               # benchmark suites
data/
plots/
Project.toml
```

## Notes on Optimality vs Practicality
RD-RRT* uses heuristic choices (Euclidean neighbor filters, fixed or heuristic search radii, practical steering constraints). This trades formal asymptotic optimality guarantees for computational tractability.
