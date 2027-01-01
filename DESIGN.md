# Why the planner works the way it does

The reasons behind choices that span several files. Each section says what we do, why it is allowed, why it pays, and when
it stops being valid. Numbers and rejected variants are in [PERFORMANCE_DECISIONS.md](PERFORMANCE_DECISIONS.md); the proofs
are in the paper and its ideas note.

## Risk is the expected number of entries

A run that collides either starts in collision or enters an obstacle at least once. So the collision probability is at most
the probability of starting in collision plus the expected number of entries, whatever the correlation in time. That number
is an integral over the time, so it adds up over the edges of a path. That is what makes it an edge cost.

- **Stops being tight** when a robot stays close to an obstacle: one bad run then enters many times.
- **Code:** `risk/entry_count_cost.jl`, `risk/pose_entry_count.jl`.

## A graph in space and time, and one sweep

States are `(x, y, t)` and every edge goes forward in time, so the graph has no cycles. One sweep in order of time gives each
state its best parent. Nothing is rewired, because all parents of a state are final when it is reached.

All paths to a state arrive at the same time. Among them the one with the least risk is the best for every objective that
does not fall with the risk. So the sweep carries the risk alone, and the objective (`SoftRiskLimit`, `WeightedTime`) only
chooses among the arrivals at the goal. Another limit or steepness needs no other search.

- **Needs** edge costs that do not depend on the path before the edge.
- **Needs enough parents per state.** With fewer than about ten the plans zigzag: on one scene, an edge length of 0.63 s left
  4 possible parents, and the plan had 120 % expected entries instead of 0.3 %. The planner warns.
- **Ties.** Where there is no risk, every path to a state costs the same. `TieBreaker` adds a tiny price on effort, so that
  the straight one wins.
- **Code:** `planners/SpaceTime.jl`, `planners/spacetime/sweeps.jl`.

## Lazy pricing (`lazy = true`)

Almost all the time goes into the prices of the edges. Parents are tried from the least cost to come, and the search for a
parent stops when no other can win. Costs are never negative, so the result is that of pricing every edge. About a third of
the edges is priced.

- **Needs** costs that are not negative, and an `edge_lower_bound` that is really below the cost.

## Pruning by time (`prune = true`)

A state has a fixed time, so the earliest arrival at the goal from it is known: a straight drive at the speed limit. Two
kinds of states are dropped before their edges are priced.

1. *Too late for the horizon.* A state at 10 s that is 9 m from the goal arrives at 16 s at best, at 1.5 m/s. With a horizon
   of 14 s no plan passes through it.
2. *Too late to be better.* If a plan worth 9 s is known, a state that cannot arrive before 9 s is in no better plan, even if
   the rest of its way were free of risk. The known plan comes from a first search on a quarter of the states, which has a
   sixteenth of the edges.

The best plan passes both tests itself, so it is never lost. On 11 pedestrian scenes with 10 000 samples the plans were
identical and the lazy search took 0.06 s instead of 0.10 s (median). The second kind prunes little when the best plan
arrives close to the horizon.

- **Needs** an objective that falls neither with the time nor with the risk, and a true speed limit.
- **Code:** `planners/spacetime/pruning.jl`.

## Points in time: few in the search, more for the answer

The integral over the time is the one part that is always a quadrature, so a bound on the rate is not a bound on the path if
the points are too few. An optimiser also prefers paths whose risk is counted too low. So the chosen path is always counted
again with more points (`careful_entries`).

- Sliding robot: 4 points per edge in the search, 12 for the answer. On edges of 2 s, 4 points gave 1.9 % for a true 2.3 %.
- Bicycle: 8 points per second in the search (nine counts in ten within 1.4 %), 12 per second for the answer.

## Uncertain heading: contact lines to search, a bound to conclude

`ContactLines` is the cheapest rule that agrees with the full integral (within 0.5 %), but it can be slightly low.
`HeadingBound` can only be high for its own model, and costs 15 to 20 times more. So the first ranks the paths and the second
is for the chosen one. Ignoring the heading error (`FixedHeading`) is four times cheaper than contact lines, but its counts
were between 38 % too low and 7 % too high for nine routes in ten: good enough to sort candidates, not to choose.

- **Both** rest on a Gaussian law of the pose error. In tight turns with strong noise the real vehicle can be riskier.

## Settled uncertainty for the bicycle (planned, `RiskPlanning-0gy`)

The uncertainty of a bicycle depends on the path behind it, which breaks the condition of the sweep. With feedback it forgets
that path: on all 289 test routes the position error was 10.2 to 11.2 cm and the heading error 5.4 to 6.4 degrees from 2 s on.
Counts with one settled law for every edge were within about 3 % of the real ones for nine routes in ten. So the search may
give every edge the settled law, which brings back fixed costs, lazy pricing and pruning. The chosen path is then counted
with its real uncertainty.

- **Not valid** without feedback, where the error keeps growing. Checked at 1.4 m/s and for one set of gains only.

## Refinement

The graph finds the way around the obstacles; L-BFGS-B then moves the points of the path. It uses exact gradients, because
each edge depends on five numbers only. Room and horizon are bounds of the variables, so they hold exactly; the speed limit
joins two points and is a penalty. Constrained Newton methods land on the risk limit itself, but the risk is not convex and
they ended worse than the path of the graph in 4 to 12 of 41 scenes.

- **Cannot** move a path to the other side of an obstacle.
- **Code:** `planning/path_refinement.jl`, `planning/path_objectives.jl`.

## The room

The workspace is the room for the whole planned body. For one heading the reference point has a box of its own, the room
shrunk by how far the body reaches towards each wall. For a robot that turns it is another box at every pose, so paths are
tested pose by pose. Nothing outside the room is modelled, so a path that left it would look safe.

- **Code:** `reference_region` and `body_fits` in `planning/scene_problem.jl`.

## Biarcs, not Dubins paths

Dubins paths always turn at full steering. A chain of them converges to a gentle turn in length but not in risk, which came
out about 60 % too high. See `core/biarcs.jl`.
