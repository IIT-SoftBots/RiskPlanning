# Performance decisions on the entry-count branch

What was tried to speed up entry-count planning, what was kept and why, and what was rejected with its numbers. It
complements [DESIGN.md](DESIGN.md), which explains why the algorithms work the way they do, and [PERFORMANCE.md](PERFORMANCE.md), which records the earlier work on the bicycle evaluator.

## Setup

Unless said otherwise the measurements use `pedestrian_scene(221)` with two pedestrians, three uncertain and one certain
obstacle and an extra box, `SceneProblem(scene; vmax = 1.5, horizon = 14.0, objective = SoftRiskLimit(0.01; steepness =
100.0))`, Julia 1.13.6 with 12 threads on an i7-9750H (AVX2, a laptop: single timings vary by 10%, so comparisons of
small effects interleave the variants and take the minimum of several rounds).

- Sliding robot: `SpaceTimeGraph(; seed, n_samples, reach = 3.0, reach_schedule = OptimalRadius(1000), goal_fraction =
  0.03)` with 5k, 10k and 20k samples (typical workloads: 10 to 30 uncertain obstacles, 5k to 20k samples).
- Bicycle: the 289 routes of `FixedRoutes()` scored serially with `pose_entry_count(ContactLines(), ...)`. Accuracy is
  the relative difference of the counts on routes whose count exceeds 1e-6 of the largest; the ranking is compared
  with the best route and Kendall's τ over all pairs.

## Kept

| Change | Where | Effect | Accuracy |
|---|---|---|---|
| ErrorFunctions.jl instead of SpecialFunctions | `GaussianIntegrals` | graph 3.25 → 2.31 s (10k), bicycle 0.79 → 0.75 s | identical plans; derivatives agree to 3e-13 |
| Side constants precomputed, distant obstacles skipped | `EntryCountCost` | 19.9 → 5.9 µs per edge; graph 2.31 → 1.14 s | 2e-15 |
| Lazy edge pricing | `SpaceTimeGraph(lazy = true)` | 2.7–3.2× on the graph | exact |
| Predicted heading mode + one Newton step | `ContactLines` | −7.5% bicycle time | 6e-5, ranking kept |
| Cheaper tangent point | `_tangent_integral` | −16% bicycle time | 6e-6 against the step before |

End to end, from the start of this work to now:

| Workload | Before | After | Result |
|---|---:|---:|---|
| `SpaceTimeGraph`, sliding robot, 10k samples, no refinement | 3.25 s | 0.40 s | identical value and entries |
| the same with path refinement | 3.54 s | 0.51 s | identical value and entries |
| `FixedRoutes`, bicycle, threaded | 0.79 s | 0.59 s | value and entries change by 1.5e-5, same route |

### ErrorFunctions.jl

SpecialFunctions computes `erf`, `erfc` and `erfcx` of a `Float64` by calling openlibm and openspecfun: no inlining, no
SIMD and no GPU. ErrorFunctions.jl is pure Julia and accurate to a few ulp in both tails. The erf family was 54% of the
graph build (openlibm `erfc` alone 31.5%). Speedups of the private integrals: `normal_mass` 2.7×, `normal_cdf` 1.6×, `mean_positive_part` 1.5×,
`scaled_normal_mass` 1.5×, `log_positive_part` 1.2×, `truncated_mean` 1.1×. It also works inside GPU kernels, should the cost move
there.

ErrorFunctions has rules for ChainRules only, and path refinement differentiates through these integrals with
ForwardDiff, so `gaussian_integrals.jl` wraps `erfc`, `erfcx` and `erf(x, y)` with methods for `Dual` numbers.

BigFloat accuracy, where SpecialFunctions differs, is irrelevant here.

### Precomputed sides and the distance cut in `EntryCountCost`

The flux through a side splits into what depends on the side alone (`SideGeometry`), on the side and the joint
covariance (`SideConstants`) and on the relative path. Geometry is built once per obstacle; the covariance constants
once as well when both errors have constant moments (`has_constant_moments`: still obstacles, settled tracking loops,
frozen errors), else once per time node as before. An obstacle is skipped at a node when its density is below e⁻⁴⁰ of
its peak everywhere within reach of the collision set, using the smallest eigenvalue of the position precision: 58% of
obstacle-node pairs on the test scene. JET's optimization analysis is clean and an edge allocates nothing.

### Lazy edge pricing in `SpaceTimeGraph`

Eager pricing computed the cost of every edge (858k at 10k samples, 2.37M at 20k) before the sweep. Lazy pricing first
finds the candidate parents without costs, drops those that cannot be reached from the start (23% of edges), then tries
the parents of a state from the least bound on the total, cost to come plus a lower bound on the edge (`λ dt` for the
entry count, plus the effort of `TieBreaker`), and stops when no parent can do better. Only 31% of edges are priced;
costs to come, path, value and entries are identical.

Parallelism: a first version priced layers of mutually independent states in parallel and gained only 1.1–1.3×. The
graph is deep (150 levels at 10k samples) because states at the goal position follow one another; a third of the layers
broke there. Now a pool of workers takes states from a channel as soon as their last parent is priced.

| Samples | Eager | Lazy |
|---|---:|---:|
| 5k | 0.45 s | 0.14 s |
| 10k | 1.19 s | 0.42 s |
| 20k | 3.40 s | 1.27 s |

### Newton searches in `ContactLines`

`ContactLines` integrates the bicycle's density along contact lines by Laplace's method: for each contact point it
needs the likeliest heading and the width around it, found by Newton's method on the exponent `E(θ)`. A bicycle route
makes about 48k searches; 28% stop at once, 59% after one step, 8.6% after two. The question was whether to keep
iterating. Variants, against the full search (exponent evaluations and time relative to it):

| Variant | Evaluations | Time | Worst relative error | Ranking |
|---|---:|---:|---:|---|
| stop at 0.05 widths instead of 0.01 | 0.86 | | 8e-5 | kept |
| stop at 0.1 widths | 0.79 | 0.95 | 3.5e-4 | kept |
| stop at 0.3 widths | 0.70 | | 1.6e-3 | τ 0.9999 |
| one evaluation at the Gauss points | 0.75 | | 2e-3 | τ 0.9993 |
| one evaluation everywhere | 0.51 | | 1.5e-2 | τ 0.993 |
| **predicted mode along the side, full search** | 0.80 | 0.925 | 6e-6 | kept |
| **predicted mode + one Newton step (kept)** | 0.75 | 0.90 | 6e-5 | kept |
| predicted + one step, stop at 0.1 widths | 0.68 | 0.90 | 3.3e-4 | kept |
| predicted + one step + warm start in time | 0.69 | 0.92 | 2e-4 | kept |
| warm start from the previous Gauss point | 0.98 | 0.98 | 3e-6 | kept |
| warm start from the previous time node (0.01) | 0.94 | | 2e-4 | kept |
| warm start from the previous time node (0.1) | 0.75 | 1.00 | 5e-4 | kept |

The prediction differentiates `E_θ(θ*(q), q) = 0` along the side: `dθ*/dq = −E_θq / E_θθ`, from quantities the search
at the middle of the side already has. Warm starts lose: the previous Gauss point is already where the search starts,
and the lookup of the previous time node (a dictionary per feature pair) costs what it saves. Fewer evaluations save
less time than their share, because the search is not most of the cost (see the profile below).

### Tangent point of the side integral

After the Newton changes, `side_integral` (`_tangent_integral` for `LogQuadratic`) was 49% of the bicycle time: per
contact point it searched a tangent point of `log ψ` by two fixed-point steps, each with `log_positive_part` and
`truncated_mean`, then `scaled_normal_mass`. Any tangent point gives a valid formula, so the search need not be exact. The
second step moves the point by a median of 9e-6 widths (90% below 3e-3, 99% below 0.08). Variants:

| Variant | Time | Worst relative change |
|---|---:|---:|
| one step only | 0.84 | 1.2e-3 |
| no step (tangent at the clamped origin) | 0.68 | 1.2e-2 |
| no truncated mean when both ends are beyond 4 widths | 0.98 | 7e-8 |
| stop if the second step moves less than 0.01 widths | 0.92 | 5.5e-6 |
| both | 0.90 | 5.5e-6 |
| **both, second step predicted with the first truncation shift (kept)** | 0.84 | 5.5e-6 |

The kept variant takes the second step only when its prediction, which reuses the truncation shift of the first, moves
the point by a hundredth of a width; it saves as much as dropping the step at a 200 times smaller error. The upper and
lower bound rules share this function; their bounds hold for any tangent point.

## Rejected or not pursued

- **LoopVectorization / explicit SIMD.** On main's RD kernel a structure-of-arrays loop went from 42 to 9–11 ns per
  obstacle-edge with `@simd` (7.5 ns with `@turbo`), after removing the domain branch of `sqrt`. The entry-count kernels
  have few obstacles per edge (10–30) after the distance cut and branch per side, and the bicycle is dominated by
  per-contact searches, so there is no long uniform loop to vectorize.
  Plausible later: SIMD across the sides of one obstacle for the sliding robot.
- **Polyester.** 1.5–2.6× over `tmap` for neighbourhoods of 10–100 parents on main, where tasks are tiny. Here the tasks
  (an edge of 6 µs, a route of 26 ms) are large enough that `tmap` and the worker pool scale (9.5× on 12 threads for
  routes) and Polyester gained nothing.
- **A&S fast erf (8e-4 relative).** 2–3 ns faster per obstacle-edge than ErrorFunctions, a few percent of the edge;
  not worth the loss of accuracy.
- **Analytic inverse steering.** `step_for_cost` already is a safeguarded Newton method with the analytic `cost_rate`.
  Only `RRTStar` uses it: 2 calls in 10,000 steps (2.4 µs in total), so nothing to gain.
- GC is under 1%, edge costs allocate nothing, and the time in libc of the profiles is idle threads waiting.
- **Predicted start for the second outer Newton search** (the two searches that place the window along a side): 1%
  faster, and the counts move by 7e-5 because the search stops at another point within its tolerance. Not worth it.

## Open decision: the cutoff of negligible contacts

`ContactLines` leaves out a contact point when the density at its likeliest allowed heading is below `exp(-35)` of its
peak (`_NEGLIGIBLE` in `contact_lines.jl`). 31.5% of the contact points already stop there; another 15% have an exponent
between 20 and 35 and carry 1.6e-9 of the total flux. Lowering the cutoff (interleaved A/B, 73 routes):

| Cutoff | Time | Worst relative change of a route |
|---:|---:|---:|
| 35 (current) | 1.00 | 0 |
| 25 | 0.93 | 3.5e-11 |
| 20 | 0.87 | 6e-9 |

It is not changed: the error is relative to the peak of the pose density, not to the count of the route, so a route that
passes all obstacles at a distance, whose count is made only of such tails, could lose most of it. On this scene the
smallest count is 0.48 and nothing changes visibly. It needs a test on scenes with nearly safe routes, or a cutoff relative
to the running count of the route.

## Where the bicycle time goes now

Profile of 73 routes after the changes above (share of samples):

| Part | Share |
|---|---:|
| `side_integral` (closing-speed integral over the heading) | 38% |
| Newton searches of the two points that place the window along a side | 16.5% |
| `_closing`, closing speed at two headings per contact point | 15% |
| one Newton step at each Gauss point | 11% |
| rest of `_line_flux` (density, exponentials) and of `_contact_rate` | ~20% |

## Reproducing

The experiments ran in a REPL with the variants swapped in by redefining the functions; the essential parts:

```julia
scene = pedestrian_scene(221; robot = bicycle_robot(), pedestrians = 2, uncertain = 3, certain = 1,
	extra_boxes = [((8.6, -1.9), (0.5, 0.5))])
problem = SceneProblem(scene; vmax = 1.5, horizon = 14.0, objective = SoftRiskLimit(0.01; steepness = 100.0))
routes = [r for (r, _) in plan!(FixedRoutes(), problem).graph]
counts = [first(pose_entry_count(ContactLines(), problem.scene, r, problem.first_error)) for r in routes]
```

and for the graph `plan!(SpaceTimeGraph(; seed = 221, n_samples, reach = 3.0, reach_schedule = OptimalRadius(1000),
goal_fraction = 0.03, lazy), problem; refine = false)` with the sliding robot.
