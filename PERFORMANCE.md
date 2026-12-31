# Performance of uncertain bicycle planning

Decisions and measurements of the later work on the entry-count branch (ErrorFunctions, lazy graph, Newton and tangent
searches in `ContactLines`) are in [PERFORMANCE_DECISIONS.md](PERFORMANCE_DECISIONS.md).

The highest measured payoff was in heading verification and fixed-heading evaluation. For search with `ContactLines()`, the next experiments should target the number of contact integrals evaluated and the cost of each Newton search. Moment propagation is a smaller part of the measured path cost.

## Follow-up against f34aeac

Run `julia --project=. -t4 scripts/benchmarks/bicycle_kernels.jl` for the additional experiments. In VS Code, run the cells in [test_scene.jl](scripts/test_scene.jl) with `bicycle_robot()` and `FixedRoutes()` for a two-row graph of biarc alternatives, footprints at matching times, 2σ halos and a plot of the uncertainty over time. The halos use a first-order rear-axle projection. Use `drawn_scene`, `pedestrian_scene` or `paper_scene` to choose a layout. The 100 paper layouts contain obstacle descriptions and historical scores. The bicycle routes, predictions and scores are computed at runtime.

Single-threaded ContactLines timings below use the same seven cases as the original benchmark. Every path allocated zero bytes. Counts of straight feature pairs include both contact directions.

| Case | Before → after (ms) | Nodes skipped | Pairs after distance → angular sweep → exact clipping |
|---|---:|---:|---:|
| 1 | 3.12 → 2.92 | 21/84 | 4032 → 2800 → 2044 |
| 2 | 2.46 → 2.20 | 20/84 | 4096 → 2432 → 1664 |
| 3 | 3.16 → 2.82 | 6/84 | 4992 → 3328 → 2392 |
| 4 | 3.31 → 3.05 | 21/72 | 3264 → 2064 → 1452 |
| 5 | 5.29 → 5.13 | 24/96 | 4608 → 4384 → 3712 |
| 6 | 1.28 → 1.05 | 29/84 | 3520 → 1760 → 1100 |
| 7 | 2.70 → 2.43 | 23/72 | 3136 → 1928 → 1340 |
| 16 walkers | 20.60 → 10.59 | 922/1152 | 14720 → 8968 → 6208 |

- ContactLines skips encounters beyond a twelve-sigma position envelope. This approximate search cutoff is independent of HeadingBound. Across 1,250 seeded comparisons with polygons, disks and capsules, the largest absolute rate difference was 1.67e-15. No positive reference rate became zero. A separate arc sweep added 52 KB per path with inconsistent timing gains.
- Cached geometry and reusable hull buffers reduced case 6 allocations from 129,024 to 8,832 bytes for HeadingBound and from 440,016 to 77,456 for FixedHeading. Bound timing varied around 14 ms. FixedHeading fell from 0.55 to 0.38 ms.
- The new `pose_entry_counts` batch API shares prepared geometry. Scoring 24 mixed-scene paths took 79.0 ms serially and 22.6 ms on four threads, with identical outputs. Batch allocations rose from 6 to 43 KB.
- For 4,096 Float64 inputs, four-lane SLEEFPirates reduced Gaussian density time from 14.8 to 6.0 μs, positive-part time from 44.8 to 38.9 μs and half-cotangent value time from 60.4 to 21.1 μs. Maximum relative error on the grids was 6.1e-15. Packing heading intervals lost to cyclic lookup (27.9 versus 19.2 μs per 1,024 angles). The explicit SIMD variants live in the benchmark. The evaluator uses cyclic filtering and scalar Gaussian tails.

## Reproducing the original measurements

From the repository root, run

```sh
julia --project=. -t1 scripts/benchmarks/bicycle.jl
```

The benchmark uses the seven scenarios from [the bicycle experiment](scripts/entry_count/bicycle.jl). It warms each specialization, then reports median elapsed time and minimum allocated bytes and allocation count per call across 11 batches. The printed results help detect numerical drift. Each batch consumes the results with `Base.donotdelete`. Scenario creation, Julia startup and compilation are outside the timed region. Simulation includes setup, sampling and reduction. To reproduce the baseline, run the same harness against revision `a36e767`.

Measurements used Julia 1.13.5, CPU target `alderlake`, one Julia thread and Float64. These are local path and kernel timings. Planner throughput also depends on the number of edges evaluated, the incoming uncertainty and the obstacle distribution.

### Measured time and heap allocations

Case 6 has feedback, a seven-second straight path, a rectangular bicycle and one stationary octagonal obstacle. The default time rule visits 84 nodes. Simulation uses 64 runs at a 5 ms step. Times are milliseconds per call. Bytes and allocation counts are per call.

| Workload | Before, ms | After, ms | Bytes before → after | Allocations before → after |
|---|---:|---:|---:|---:|
| HeadingBound | 81.252 | 14.432 | 65,482,384 → 129,024 | 1,927,147 → 1,512 |
| FixedHeading | 4.284 | 0.493 | 2,294,736 → 440,016 | 60,231 → 3,783 |
| HeadingGrid(81) | 13.911 | 11.647 | 0 → 0 | 0 → 0 |
| ContactLines, 3 points | 1.076 | 0.963 | 0 → 0 | 0 → 0 |
| Time walk with covariance readout | 0.0508 | 0.0528 | 0 → 0 | 0 → 0 |
| Moment propagation, 0.5 s at curvature 0.25 | 0.00144 | 0.00156 | 0 → 0 | 0 → 0 |
| Dead reckoning simulation, case 1 | 11.027 | 4.424 | 92,272 → 137,144 | 628 → 631 |
| Feedback simulation, case 6 | 11.225 | 10.860 | 92,272 → 137,144 | 628 → 631 |

The time walk reads one covariance element and omits the encounter calculation. It approximates the cost of walking the path and propagating uncertainty. Its baseline time was about 3.5% of the case 6 search evaluator. The moment implementation was identical in both runs. Its timing variation illustrates the uncertainty in small differences.

### Search evaluator across scenarios

Default five-point `ContactLines()` allocated zero bytes on all seven paths before and after the changes.

| Case | Before, ms | After, ms |
|---|---:|---:|
| 1. Dead reckoning, straight | 3.222 | 3.017 |
| 2. Straight, closer obstacle | 2.663 | 2.426 |
| 3. Left turn | 3.223 | 2.965 |
| 4. S-curve, walker | 3.390 | 3.296 |
| 5. Large error | 5.507 | 5.385 |
| 6. Feedback, straight | 1.443 | 1.483 |
| 7. Feedback, S-curve, walker | 2.852 | 2.749 |

Case 6 single-encounter timings went from 7.76 to 6.12 μs at 0.1 s and from 22.52 to 21.24 μs at 4.2 s. The full path varied between runs. Treat the small changes as tentative. The five-point results differed from baseline by at most 6e-17 in absolute entry count. The other measured rules reproduced their case 6 results. Seed 13 with 2,048 trajectories gave identical collision, entry and initial-contact statistics on cases 4, 6 and 7.

In a second fresh process, HeadingBound took 14.17 ms, FixedHeading 0.510 ms, HeadingGrid 11.87 ms and dead reckoning 4.42 ms. Feedback simulation varied from 9.24 to 10.86 ms and case 6 ContactLines from 1.25 to 1.48 ms. Allocation counts repeated exactly. The suite passed 8,705 assertions before grouping. It now reports 728 passing checks across four groups, including the same randomized insertion and query workloads.

### Changes and evidence

- Allocation sampling with `Profile.Allocs` concentrated in [triangle flux](src/risk/heading/heading_bound.jl). Assigning the oriented unit normal once lets the speed closure capture a concrete value. This eliminated nearly all heap traffic. The outer polygon still gets constructed at each encounter.
- In [convex hull construction](src/core/polygons.jl), sorting by an explicit pair of coordinates and traversing the reverse iterator reduced allocations. [FixedHeading](src/risk/heading/one_heading.jl) also rotates vertices in static storage. Hull construction still uses dynamic buffers.
- Each heading now shares the rotation, conditional distribution, density and velocity regression across its faces. Contact lines and the heading bound reuse side data across opposing vertices.
- [Simulation](src/simulation/monte_carlo.jl) and [rare contacts](src/simulation/rare_contacts.jl) share steering commands and nominal midpoint poses across trajectories. Zero feedback gains skip the simulated half step. Compound overlap tests short-circuit. The controls buffer costs about 32 bytes per time step once per simulation call. This tradeoff favors many trajectories.
- A CPU profile of 1,500 case 6 evaluations after geometry reuse recorded 1,920 snapshots. About 1,228 included the contact-point integration call to `_line_flux`, 642 included the Newton loop's exponent evaluation, and 539 included the side integral call. These are overlapping inclusive samples. The profile points to [contact lines](src/risk/heading/contact_lines.jl) and [Gaussian integrals](src/risk/gaussian_integrals.jl).

## Optimization phases

The Beads epic `RiskPlanning-ugp` ranks work by priority, then by ascending numeric child ID within a priority. The phases identify the technique. Work can proceed across phases when dependencies allow. For example, the measured cost of contact integration puts angular filtering ahead of further steering optimizations.

| Phase | Scope | Children of `RiskPlanning-ugp` |
|---|---|---|
| 1. Remove repeated work | Newton intermediates, geometry across nodes, steering storage | .2, .4, .12 |
| 2. Improve algorithms | Angular filtering, obstacle rejection, cost budgets, quadrature, moment transitions, rewiring, lazy graph scoring | .1, .3, .5, .6, .10, .11, .13 |
| 3. Increase CPU throughput | SIMD and thread batches, vector math, simulation | .7, .8, .14 |
| 4. Differentiate and accelerate | Enzyme refinement, GPU simulation, batched scoring and trajectory adjoints | .9, .15, .16 |

## Further experiments, ordered by evidence

### Reduce work per candidate

1. **Prepare geometry across encounters.** Store local side lengths, angles, tangents, normals, corner cones, radii, rounded offsets and fixed angular events once per shape or shape pair. Transform only the frame-dependent data at a node. Prepare the enlarged polygon once per shape pair and heading-bound configuration. For fixed heading, try reusable hull buffers or a cyclic Minkowski edge merge.
2. **Enumerate admissible features.** Intersect the periodic heading range with sorted angular support events using a cyclic sweep or bit masks. A rectangle and octagon have 64 directed side–corner candidates and typically 12 active at one fixed angle. The active set grows with uncertainty. Include wrapped intervals, ties, points, segments and rounded corners. Compare against exhaustive pairs.
3. **Cull obstacles earlier.** Use swept bounds per arc, then nominal separation, bounding radii and a relative uncertainty envelope at each time node. Index moving bounds in space-time for larger scenes. Quantify the omitted tail for approximate search. For a bound, account conservatively for all discarded probability or flux.
4. **Stop losing candidates early.** Accumulate nonnegative weighted contributions in descending expected importance. Stop once the partial objective exceeds the incumbent minus parent cost and an admissible cost-to-go. Only apply this shortcut when weights and contributions are nonnegative and the caller can discard the unfinished result.
5. **Adapt time integration.** Compare embedded Gauss–Kronrod rules and subdivision near predicted closest approach against the fixed six-node rule. Reuse moments at subdivision boundaries. Include narrow peaks between nodes, turning paths and moving obstacles in validation.
6. **Use multiple fidelities.** Compare FixedHeading, FlatFaces, PeakHeading and three-point ContactLines for ordering. Rescore candidates with five-point ContactLines and selected paths with a dense HeadingGrid. Use HeadingBound with the initial-contact term under its model assumptions when an upper estimate is needed. Pruning requires an admissible lower bound. Keep numerical time integration error separate.

### Contact and Gaussian kernels

- For the symmetric 2×2 covariance shifted by λI, reuse det(C) + λ tr(C) + λ², its reciprocal and its square root. Apply the inverse directly to vectors. Specialize zero obstacle variance. Compare with StaticArrays and test near-singular inputs.
- Factor β − a and J(β + a)/2 out of Newton iterations. Derive full-angle rotation from half-angle sine and cosine where both are needed. Compare a bounded polynomial for the half-cotangent and both derivatives against the current branch near zero.
- Warm-start the optimal side location and heading from adjacent times, contact points or a shared path prefix. Fall back to the original search when the dominant feature changes. Measure Newton iteration counts and tail errors.
- Evaluate joint approximations to ψ, its log slope and curvature. Compare piecewise minimax rational functions, Chebyshev polynomials and tail expansions with shared intermediates, Horner evaluation and fused multiply-add. Preserve cancellation-resistant interval masses and scaled erfcx formulas. Test relative errors far into both tails and upper-bound direction before replacing any reference computation.
- Batch independent contacts, headings, edges, obstacles of like type or Monte Carlo trajectories in structure-of-arrays storage. Compare explicit SIMD.jl or VectorizationBase masks with LoopVectorization on regular loops. Try SLEEFPirates for vector exp and sincos. Compare masked fixed Newton iterations with a short vector pass and scalar fallback. Sequential time steps carry dependencies. Keep a strict floating-point reference and inspect generated code for spills and scalar calls.

### Bicycle moments and belief-aware planning

[Moment propagation](src/core/bicycle_error.jl) is affine on a constant-speed, constant-curvature arc. The covariance obeys P′ = AP + PAᵀ + Q, and the second-order mean drift is linear in P. Pack five means and fifteen independent covariance entries into z. Then z′ = Fz + q, so every fixed interval has a map z ↦ Φz + d.

- Compare a sparse RK4 kernel on the independent entries, a precomputed affine RK4 map and exact discretization via an augmented matrix exponential. For symmetric P, compute AP once and add its transpose. Check symmetry, positive semidefiniteness and endpoint error. Include construction cost for arbitrary biarcs.
- The [time walk](src/risk/heading/count.jl) performs 14 RK4 substeps through six nodes and another ten for a full 0.5 s endpoint. Continuing from the last node takes 15 total. This changes discretization and makes endpoints depend on quadrature order. Preserve independent endpoints if consistency across rules matters.
- Cache transitions by model, speed, curvature and duration. For repeated primitives precompute relative poses, rotations, swept bounds and transitions at nodes and endpoints. Include gentle turns and allow arbitrary biarcs for final connection. Compare cache hit rate and memory against direct integration.
- Separate reusable steering geometry, shape data, obstacle predictions and transitions from final edge scores. A score depends on the incoming mean, covariance and arrival time. Rewiring requires updating descendant beliefs and affected costs. Evaluate whether multiple arrivals at one pose need separate labels.

### Refinement, simulation and accelerators

- [Path refinement](src/planning/path_refinement.jl) uses 10E − 8 local evaluations per central-difference gradient for E edges, or 192 at E = 20. Compare ForwardDiff, Enzyme forward and reverse modes, and analytic Gaussian derivatives on a single smooth edge. Accumulate shared waypoint derivatives. For bicycle trajectories, propagate a discrete adjoint through the affine belief maps and analytic pose dynamics. Check gradients against differences away from contact switches, clamps and adaptive decisions.
- For simulation, measure precomputed midpoint rotations, scaled noise, feedback coefficients and nominal obstacle positions. Try a box-specific overlap test, SIMD blocks of independent trajectories within each task and reusable control storage. Preserve deterministic random streams and compare statistics for rare events.
- Compare OhMyThreads and Polyester for CPU batches. Group obstacles by concrete type in homogeneous vectors as scenes grow. Measure compilation time and code size against static tuples. StructArrays is one option for separate coordinate arrays.
- Start accelerator experiments with independent Monte Carlo trajectories. Compare CUDA.jl, KernelAbstractions and Reactant on the same fixed grids. Then batch edge scores and terminal moments by segment count, time nodes, shape and rule. Keep graph and queue operations on the CPU. Measure end-to-end transfer, compilation, precision and the batch size at which throughput pays off. Batched trajectory optimization is a further candidate for differentiation.

### Other planner costs and validation

- Split [Dubins steering](src/core/dubins.jl) into candidate selection, a length-only query and materialization. Try fixed capacity for three arcs or two biarc segments internally, retaining the public vector API.
- [SpaceTimeGraph](src/planners/SpaceTime.jl) prices edges before reachability is known. Compare lazy pricing, lower-bound parent ordering, early exit, reusable neighbor buffers and parallel batches within time layers with the current parallel construction.
- Extend measurements to many obstacles, rounded and compound shapes, low noise and long paths. Record rejected pairs, Newton iterations, evaluations per accepted edge, time to first solution and objective at equal wall time. Compare path ordering and absolute and relative tail errors against dense quadrature and simulation.
- For deeper profiling, use BenchmarkTools or Chairmarks for isolated kernels, Julia Profile and Profile.Allocs for call sites, JET, Cthulhu and AllocCheck for inference and allocations, and generated LLVM or native code plus perf or LIKWID counters for branches, cache misses and SIMD utilization.
