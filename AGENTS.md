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

Test the optional plotting and reporting extensions in a fresh Julia process:

```bash
julia --project=. test/analysis_extensions.jl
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
- `src/planners/`: planners; `search_run.jl` and `informed_search_utils/batch_search.jl` hold what they share.
- `src/core/`, `src/risk/`, and `src/planning/`: core types, risk models, and planner components.
- `src/scenarios/`, `src/simulation/`, and `src/analysis/`: scenario setup, simulation, and reporting.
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
- Say why an algorithm may do what it does, not only what it does: why a shortcut
  cannot change the result, why it pays, and when it stops being valid. Put the
  reason next to the code, or in `DESIGN.md` if it spans several files.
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

- Search trees use `PlanningTree` with 1-based node indices.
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

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:46cd31e7 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
