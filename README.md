# RiskPlanning.jl

RiskPlanning.jl is a Julia package for risk-aware motion planning with uncertain obstacles. It contains RRT*-style and informed sampling planners, risk-density cost models, collision checking utilities, plotting helpers, and scripts used to run benchmarks and reproduce paper figures.

`using RiskPlanning` loads the planners without initializing Makie or DataFrames. Load `CairoMakie` for headless plots or `GLMakie` for interactive plots. Benchmark plotting also uses `DataFrames`, and loading `DataFrames` enables the sampler report functions in `RiskPlanning.ReportingUtils`. The repository environment includes these packages for the existing research scripts.

## Requirements

- Julia 1.11.6 or newer 1.x release
- A local clone of this repository
- Optional: OpenGL/display support if running scripts that use `GLMakie`

## Setup

From the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Optional precompile step:

```bash
julia --project=. -e 'using Pkg; Pkg.precompile()'
```

## DrWatson

This project uses `DrWatson.jl` for project activation and reproducible paths in scripts. Most scripts start with `@quickactivate "RiskPlanning"`, and generated benchmark data or figures are typically written relative to the project with DrWatson helpers such as `datadir`, `plotsdir`, and `srcdir`.

Running scripts from the repository root with `--project=.` is still recommended so the local environment and manifest are used consistently.

## Quick Start

This example runs the paper scenario with `RRTStar` and saves a plot using the headless-safe Cairo backend.

```julia
using CairoMakie
using RiskPlanning

problem = get_paper_scenario()

planner = RRTStar(
	n_samples = 5000,
	sampler = FrontierSampler(goal_bias = 0.05),
)

solution = plan!(planner, problem)

if is_successful(solution)
	summarize_solution(solution, problem, planner)
	fig = plot_solution(problem, solution)
	mkpath("plots")
	save("plots/example_solution.png", fig)
else
	@error "Planning failed to find a solution."
end
```

For an interactive local window, load and activate `GLMakie` in your script before display:

```julia
using GLMakie

GLMakie.activate!()
display(GLMakie.Screen(), fig)
```

## Running Tests

Run the package test suite with:

```bash
julia --project=. test/runtests.jl
```

The current test entrypoint is `test/runtests.jl`. It includes regression tests for neighbor finding, informed search behavior, benchmark configuration, convergence history, scenario specs, and MuJoCo bundle serialization.

## Repository Layout

- `src/RiskPlanning.jl` defines the package entry point and public exports.
- `src/core/` contains shapes, dynamics, paths, error models, scenes, planning problems, trees, and solutions.
- `src/risk/heading/` contains one file per rule for robots with an uncertain heading.
- `src/risk/` contains risk objectives, edge costs, and entry-count models.
- `src/planning/` contains collision checks, steering, samplers, radius schedules, and spatial finders.
- `src/planners/` contains RRT*, BIT*, AIT*, and the space-time planner. `search_run.jl` holds what every run needs (time budget, solution records); BIT* and AIT* share the loop in `informed_search_utils/batch_search.jl` and differ in their `SearchGuide`.
- `src/scenarios/` contains scenario specs, builders, generators, and paper examples.
- `src/simulation/` contains the Monte Carlo of a scene, the H2/H3 validation built on it, and the MuJoCo export.
- `src/analysis/` and `ext/` contain timing, reporting, and optional plotting.
- `scripts/` contains benchmark, analysis, and reproduction commands.
- `test/` contains package and extension tests.

## Main Concepts

- `PlanningProblem`: start, goal, workspace, collision checker, and boundary-value problem.
- `PlannerSolution`: output tree, path, costs, status, timing, and convergence history.
- `RRTStar`, `BITStar`, `AITStar`: planner implementations exposed by the package.
- `NeighborFinder`: spatial data structure abstraction used by planners for nearest and range queries.
- `AbstractSampler`: sampler interface used to swap exploration strategies without changing planner logic.
- `RiskCosts`: cost models for risk-density planning under uncertainty.
- `Scene`: the simulated world, a `Robot` and `Obstacle`s. An obstacle has four independent parts: a shape, a nominal motion, an error model, and a severity. Costs approximate a scene (`EntryCountCost(scene)`), `simulate(scene, path)` runs it.
- `AbstractErrorModel`: an error as a random process. The same object gives the moments for the entry counts and the steps of the Monte Carlo. `FrozenError` is hypothesis H3, `RedrawnError` is H2; `TrackingLoop`, `ConstantVelocity` and `BicycleError` move.
- Shapes: `ConvexPolygon`, `RoundedPolygon` (disks, capsules, boxes with a margin) and `CompoundShape` (rigid unions).
- Heading rules for `pose_entry_count`: `ContactLines()` for search, `HeadingBound()` for an upper bound, `HeadingGrid()` as reference.

## Benchmarks and analysis

Run the scripts from the repository root with `--project=.`. Benchmark entry points write results under `data/benchmarks/`. Analysis entry points consume those results and write figures under `plots/`.

Benchmark scripts live under `scripts/benchmarks/`. Examples:

```bash
julia --project=. scripts/benchmarks/benchmark1_anytime_5000.jl
julia --project=. scripts/benchmarks/benchmark7_timing_breakdown.jl
julia --project=. scripts/benchmarks/benchmark9_mujoco_rd_probability.jl
```

Analysis scripts live under `scripts/analysis_*.jl`. For example:

```bash
julia --project=. scripts/analysis_b7_timing_breakdown.jl
```

Commands such as the timing benchmark and its analysis can also be included in a Julia session to call their functions with explicit settings. Inclusion defines functions without running the default benchmark or rendering figures.

For a small headless planning demo, run `julia --project=. scripts/test.jl`. The planners index their nodes with a KD-tree that grows with them. To try another index, pass its factory as the third argument to `plan!`, for instance `make_ntree_finder`, `make_bucket_ntree_finder` or `make_buffered_kdtree_finder`.

To see where the time of a run goes, call `plan!(planner, problem; instrument = true)` and `print_breakdown(solution)`. This times the phases and costs little. `instrument = :kernels` also times every edge cost and collision check. That slows the run down, more so with many Julia threads, so the breakdown estimates the cost of the timers and shows it on its own line. Leave `instrument` out when the planning time itself is measured.

The project uses the local RegionTrees copy in `dev/RegionTrees`. To try packed
cells in the Julia REPL, add `using RegionTrees: PackedCell` and pass this finder
as the third argument to `plan!`:

```julia
packed_ntree(states, workspace) = make_ntree_finder(states, workspace, PackedCell)
```

The bucketed finder accepts the same third argument. A fresh Julia session picks up the
local copy if RegionTrees was already loaded before the dependency change.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
