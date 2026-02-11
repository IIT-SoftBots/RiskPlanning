# AGENTS.md

This repository is a Julia package. Use `--project=.` to ensure the local
environment is active.

If Cursor rules (.cursor/rules/, .cursorrules) or Copilot rules
(.github/copilot-instructions.md) exist, follow them. None were found in this
repository at the time of writing.

## Build / Lint / Test Commands

Bootstrap dependencies (first run or after `Project.toml` changes):

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Precompile (optional but useful to warm caches):

```bash
julia --project=. -e 'using Pkg; Pkg.precompile()'
```

Run tests (standard Julia package flow):

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Run tests directly (useful for quick feedback):

```bash
julia --project=. test/runtests.jl
```

Run a single test:

- There is a single testset in `test/runtests.jl` and it does not currently
  parse `ARGS`, so there is no built-in test filtering yet.
- If you need filtering, add `ARGS` handling and invoke:

```bash
julia --project=. test/runtests.jl -- "<filter>"
```

Run the timing breakdown benchmark (new):

```bash
julia --project=. scripts/benchmarks/benchmark7_timing_breakdown.jl
```

Analyze timing breakdown results:

```bash
julia --project=. scripts/analysis_b7_timing_breakdown.jl
```

Lint/format:

- No linter/formatter is configured in the repo.
- If you add one (e.g., JuliaFormatter), document the command here.

## Repository Layout (high level)

- `src/RiskPlanning.jl`: module entry; includes all submodules.
- `src/planners/RRT.jl`: RRT* implementation and planner logic.
- `src/*`: geometry, dynamics, risk cost computation, helpers.
- `scripts/`: benchmarks, analyses, plotting, paper reproduction.
- `test/runtests.jl`: package test entrypoint.

## Code Style Guidelines

Follow Julia community conventions and mirror existing patterns in the codebase.

### Modules and Imports

- Prefer `using` for packages and submodules; use `import` only when extending
  specific methods or disambiguating names.
- Keep `using` grouped at the top of each module; order from stdlib to external
  to internal.
- Keep module boundaries explicit (e.g., `using ..PlanningCore`).

### File Organization

- Add new functionality in a focused file under `src/` and include it from
  `src/RiskPlanning.jl` in the appropriate section.
- Use `include("file.jl")` only from the module entrypoint, not from random
  submodules, unless there is a clear reason.

### Naming

- Types: `CamelCase` (e.g., `PlanningProblem`, `RRTStar`).
- Functions/variables: `snake_case` (e.g., `find_neighbors_in_range!`).
- Mutating functions must end with `!`.
- Constants: `ALL_CAPS` if truly constant and exported; otherwise `const name`.
- Type parameters typically use short uppercase names (`N`, `T`, `F`).

### Types and Dispatch

- Favor concrete, parametric types for performance (see `PlanningProblem` and
  `PlannerSolution`).
- Avoid `Any` and untyped containers; prefer `Vector{T}` or `AbstractVector{T}`.
- Keep function signatures specific enough to avoid dynamic dispatch in hot
  paths.

### Formatting

- Use tabs.
- Keep line length reasonable; break long argument lists across lines as already
  used in `src/planners/RRT.jl`.
- Use blank lines to separate logical sections, but avoid excessive vertical
  whitespace.

### Documentation

- Use docstrings (`""" ... """`) for public types and functions.
- Keep docstrings concise and focused on behavior and arguments.
- Avoid large blocks of commented-out code; remove or explain with context if
  required.

### Error Handling and Logging

- Prefer early returns / `continue` in loops for invalid states (as in RRT loop).
- Use `@error`, `@warn`, `@info` for user-facing runtime issues in scripts or
  high-level APIs; avoid noisy logging inside tight loops.
- For invariant violations in internal logic, use `error("message")` or
  `@assert` with a clear message.

### Performance Practices

- Avoid allocations in tight loops; reuse buffers (see `candidate_indices_buffer`).
- Prefer `SVector` for small fixed-size vectors and `Vector{T}` for dynamic data.
- Cache expensive computations where possible (see `EdgeCostCache`).
- Be mindful of `time()` calls inside hot loops; keep them minimal.

### Graph and Geometry Conventions

- Graphs use `Graphs.jl` and `SimpleDiGraph` with 1-based indexing.
- Path/state vectors are indexed by node ids; keep indices aligned.
- Geometry uses `StaticArrays` and typed structs; keep units consistent within a
  given function.

### Testing Expectations

- Tests should live under `test/` and be referenced from `test/runtests.jl`.
- Keep unit tests deterministic and reasonably fast.
- If you add test filtering via `ARGS`, document the expected pattern here.

## Agent Workflow Notes

- Always activate the local project with `--project=.` for Julia commands.
- Prefer editing minimal sections; match existing code style before refactoring.
- If you add new commands (formatters, linters), update this file.
