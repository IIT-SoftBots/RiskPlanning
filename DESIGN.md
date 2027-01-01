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

## The integral over the time

In the search it is a quadrature: Gauss points on pieces of fixed length, never a fixed number per edge. With 4 points on
edges of any length, edges of 3 s came out at 0.62 and 0.87 of the true count: the robot passes the obstacle between two
points, and an optimiser prefers exactly such edges.

- Sliding robot: 4 points per second. Bicycle: 8 per second (nine counts in ten within 1.4 %), and 12 for the answer.

For the answer of a sliding robot there is a bound without any quadrature, `collision_bound`. While robot and obstacle move at
constant velocities, the flux through a side is log-concave in time, so it lies below its exponential tangent, whose integral
is known. A covariance that grows is first replaced by a slightly larger one that is linear in time. On the plans of the 100
scenes it is 0.2 % above the count in the median and 1 % at most, for about 1 ms.

- **Not valid** for a robot that turns: its frame turns, and positions are not linear in time.
- **Code:** `risk/time_bound.jl`; proof in the ideas note.

## Uncertain heading: contact lines to search, a bound to conclude

`ContactLines` is the cheapest rule that agrees with the full integral (on 71 random routes within 2.5 %), but it can be
slightly low. `HeadingBound` can only be high for its own model (median 4 %, at most 20 % on the same routes), and costs about
20 times more. So the first ranks the paths and the second is for the chosen one. Five points per side are enough for the
search. Close to a whole side of a well-known obstacle they can be 11 % high, so the chosen path is counted with nine.

Ignoring the heading error (`FixedHeading`) is four times cheaper than contact lines, and up to six times too low. It can sort
candidates, not choose: in 12 scenes the best route was always among its first five.

- **Both** rest on a Gaussian law of the pose error. In tight turns with strong noise the real vehicle can be riskier.

## The bicycle in the graph

States are `(x, y, θ, t)`, edges are biarcs at the constant speed that arrives on time. The sweep, lazy pricing and pruning are
those of the sliding robot: they only need states in order of time and a price per edge.

**Settled uncertainty** (`uncertainty = :settled`). The uncertainty of a bicycle depends on the path behind it, which breaks the
condition of the sweep. With feedback it forgets that path within 1 to 3.5 s, at a level that depends on speed and curvature.
Counts with one settled law for every edge were within about 3 % of the real ones for nine routes in ten. So every edge gets
the settled law of its speed and curvature, which brings back fixed prices. The chosen path is counted with its real
uncertainty.

- **Not valid** without feedback, where the error keeps growing. Use `:carried`: every state keeps the real uncertainty of its
  best path. It may miss the best path, because one with more risk and less uncertainty is dropped, and it cannot be eager.
  For the same reason the whole graph can miss the plan found on a quarter of the states, against which it is pruned. That
  first plan is then returned.

**Few pairs of poses connect.** Within 3 m and with any heading it is one in ten. So edges may be long (3 s), biarcs may split
in any way (`any_split`), and headings are drawn mostly towards the goal. Ten parents per state need about 5000 states.

**Straight pieces come first** (`straight = true`). A path of biarcs is never straight, because a biarc spreads its turn over its
whole length. So an edge is first tried as arc, straight, arc with gentle turns, and is a biarc only where that does not fit.
A share of the states also lies exactly in line with others. On ten scenes a third of the path became straight in place of 2 %,
for the same value and time. Arcs without a straight piece would have less `∫ κ² ds`, so a price on the curvature (`turning`)
makes paths gentler and not straighter. With dense states the curvature no longer converges to that of a gentle turn; the
steering noise then counts at most 2 % too much, where it is 10 % with Dubins paths.

**Searching again around the path** (`refine = true`) takes the place of gradients. Moving a state can make a biarc impossible,
so the cost is not smooth. Four small graphs in a narrowing band around the plan, which contain the plan itself, are never
worse, and do more than many more samples in the first graph.

- **Not modelled:** the jump of speed and steering between arcs. The error model takes commands as followed at once.
- **Code:** `planning/bicycle_edges.jl`, `planners/spacetime/bicycle.jl`.

## An obstacle with an uncertain heading (planned, `RiskPlanning-udy`)

A collision depends on the relative pose only. If both pose errors are written as twists, the relative error is the error of
the obstacle minus that of the robot, moved into the same frame. The two are independent Gaussians, so their sum is a
Gaussian, and the same rules apply to it. The next term of the expansion has mean zero, because the errors are independent.

- **Less accurate with distance.** A heading error turns the whole offset between the two bodies, so the neglected terms grow
  with the distance times the heading errors. Contacts happen close by, where they are small. The law should not be trusted
  for bodies that are far apart, and counts have to be compared with simulated pairs before it is used.

## Refinement

The graph finds the way around the obstacles; L-BFGS-B then moves the points of the path. It uses exact gradients, because
each edge depends on five numbers only. Room and horizon are bounds of the variables, so they hold exactly; the speed limit
joins two points and is a penalty. Constrained Newton methods land on the risk limit itself, but the risk is not convex and
they ended worse than the path of the graph in 4 to 12 of 41 scenes.

- **Cannot** move a path to the other side of an obstacle. That is what the next section is for.
- **Code:** `planning/path_refinement.jl`, `planning/path_objectives.jl`.

## Several ways around the obstacles (`ways = 6`)

The refinement ends on the sides that the graph chose, and a rough path says little about the refined one. So every state keeps
its best path for up to `ways` ways around the obstacles, and the best ways at the goal are all refined.

A way is how often a path crosses a ray below each predicted obstacle, to the right minus to the left. These numbers add up
over the edges like costs, so the sweep stays right: the best path for a way is made of best paths for its parts. With
`:carried` uncertainty every label brings its own, so paths on different sides do not compete.

- **Sliding robot:** each refinement runs on a core of its own. On the 100 scenes refining the first way alone gave the best
  plan in 81 of them, the first four in 99, and the first six in all.
- **Bicycle:** the small graphs share the cores. All ways get a short first round, two go on, and one gets the last. On nine
  scenes the way that won in the end was among the best two after the first round in all of them, but the best of the graph in
  only four.
- **Misses** ways that are poor at some state on the way, if more than `ways` others are better there.
- **Costs** more prices, because a state only stops when all its labels are taken. Values cannot be used to drop a way early:
  with a steep limit on the risk, winners looked up to 1700 s worse than the best way of the graph.
- **Code:** `planners/spacetime/ways.jl`.

## What belongs to the robot, the problem and the planner

Size, steering, speed limits, delay, noise and feedback belong to the `Robot`: the law of its error depends on them, and they
stay the same in another room. Start, goal, room, horizon and objective belong to the `SceneProblem`. How states are drawn
(`SpaceTimeSampler`), how many, and how far edges reach belong to the planner: they change how good a plan is found, and not
which plans are allowed.

## Obstacles whose place is certain

An edge on which the planned body touches an obstacle with `NoError` is rejected before it is priced, for both robots. The count
alone does not forbid it: it charges about one entry for going in and nothing for staying inside. Such a plan collides with a
probability of tens of per cent, so nothing useful is lost. It made the search of the bicycle a fifth to a quarter faster, and
keeps paths through obstacles from taking the places of real ways around them. Uncertain obstacles are left to the count.

- **Strict** at corners: a path whose planned body only grazes one is rejected too.
- **Code:** `Wall` in `planning/scene_problem.jl`.

## The room

The workspace is the room for the whole planned body. For one heading the reference point has a box of its own, the room
shrunk by how far the body reaches towards each wall. For a robot that turns it is another box at every pose, so paths are
tested pose by pose. Nothing outside the room is modelled, so a path that left it would look safe.

- **Code:** `reference_region` and `body_fits` in `planning/scene_problem.jl`.

## Biarcs, not Dubins paths

Dubins paths always turn at full steering. A chain of them converges to a gentle turn in length but not in risk, which came
out about 60 % too high. See `core/biarcs.jl`.
