"""
Allocation investigation for the RRT* planner.

Compares instrumented (TimerOutput active) vs non-instrumented runs to isolate:
1. TimerOutput overhead in `choose_best_parent` and `rewire_neighbors!`
2. Where the remaining allocations come from (tree ops, finder updates, etc.)

Usage:
    julia --project=. test/allocation_investigation.jl
"""

using DrWatson
@quickactivate "RiskPlanning"

using RiskPlanning
using TimerOutputs
using StaticArrays
using Printf
using Random

# ─── Configuration ──────────────────────────────────────────────────────────
const N_SAMPLES = 5000
const SEED = 42

function run_planner(; instrument::Union{Bool, Symbol}, seed::Int=SEED)
	Random.seed!(seed)
	problem = get_paper_scenario(mode=HybridMode(0.3, 1e-8))
	planner = RRTStar(
		n_samples = N_SAMPLES,
		search_radius_factor = 0.3,
		cost_steer_threshold = 0.1,
		sampler = UniformSampler(goal_bias=0.05),
		max_time = 30.0
	)
	sol = plan!(planner, problem, make_ntree_finder; instrument=instrument)
	return sol
end

# ─── Part 1: Instrumented vs Non-Instrumented ───────────────────────────────
println("="^80)
println("PART 1: TimerOutput overhead (instrumented vs non-instrumented)")
println("="^80)

# Warm up both paths (JIT compilation)
println("\nWarming up (JIT)...")
_ = run_planner(instrument=:kernels, seed=1)
_ = run_planner(instrument=false, seed=1)
GC.gc()

println("\nRunning instrumented (instrument=:kernels)...")
GC.gc()
alloc_instrumented = @allocated sol_instr = run_planner(instrument=:kernels)
time_instr = sol_instr.planning_time

println("Running non-instrumented (instrument=false)...")
GC.gc()
alloc_non_instr = @allocated sol_noinstr = run_planner(instrument=false)
time_noinstr = sol_noinstr.planning_time

node_count_instr = length(sol_instr.states)
node_count_noinstr = length(sol_noinstr.states)

println("\n--- Results ---")
@printf("%-30s %12s %12s %12s\n", "", "Instrumented", "Non-Instr", "Overhead")
@printf("%-30s %12.3f %12.3f %12.3f\n", "Planning time (s)", time_instr, time_noinstr, time_instr - time_noinstr)
@printf("%-30s %12.3f %12.3f %12.3f\n", "Total alloc (MiB)", alloc_instrumented / 1024^2, alloc_non_instr / 1024^2, (alloc_instrumented - alloc_non_instr) / 1024^2)
@printf("%-30s %12d %12d\n", "Node count", node_count_instr, node_count_noinstr)

if sol_instr.time_sections !== nothing
	println("\n--- TimerOutput Breakdown (instrumented run) ---")
	show(sol_instr.time_sections)
	println()
end

# ─── Part 2: Micro-allocation profiling of individual operations ─────────
println("\n\n")
println("="^80)
println("PART 2: Per-operation allocation profiling (no TimerOutput)")
println("="^80)

# We'll run the planner manually, measuring allocations per phase.
# This requires access to internal types, so we use the module directly.

import RiskPlanning: RRTPlanner, SolutionUtils, NeighborFinders, SamplingUtils
import RiskPlanning: RRTStarState, PlanningTree, PlanningProblem
import RiskPlanning: tree_add_node!, tree_rewire!, tree_get_parent, tree_get_children, tree_is_leaf
import RiskPlanning: find_neighbors_in_range!, find_nearest_neighbor, update_finder!
import RiskPlanning: is_free_motion, is_free_state
import RiskPlanning: EdgeCostCache, reset!, hascost, cost, setcost!, ensure_capacity!
import RiskPlanning: sample, on_planner_init!, on_node_added!
const _steer_towards = RiskPlanning.Steering.steer_towards

Random.seed!(SEED)
problem = get_paper_scenario(mode=HybridMode(0.3, 1e-8))

# Set up state manually (mirrors plan! initialization)
max_nodes = N_SAMPLES + 1
states_vec = Vector{SVector{2, Float64}}(undef, max_nodes)
states_vec[1] = problem.start
costs_vec = Vector{Float64}(undef, max_nodes)
costs_vec[1] = 0.0

initial_states_view = view(states_vec, 1:1)
initial_finder = make_ntree_finder(initial_states_view, problem.workspace)
tree = PlanningTree(max_nodes)

state = RRTStarState(
	tree,
	states_vec,
	costs_vec,
	initial_finder,
	1
)

sampler = UniformSampler(goal_bias=0.05)
on_planner_init!(sampler, state, problem)

bvp = problem.bvp
steering_dist = bvp.constraints.b
risk_radius = 0.1  # cost_steer_threshold
search_radius_factor = 0.3

candidate_indices_buffer = Int[]
sizehint!(candidate_indices_buffer, 100)
edge_cost_cache = EdgeCostCache{Float64}(max_nodes)
qbuf = Int[]
sizehint!(qbuf, 256)

println("\nSetting up planner state...")

function run_allocation_profiling!(
	state, sampler, problem, bvp, steering_dist, risk_radius,
	search_radius_factor, candidate_indices_buffer, edge_cost_cache, qbuf,
	n_samples
)
	alloc_sample = 0
	alloc_find_nearest = 0
	alloc_steer = 0
	alloc_collision = 0
	alloc_find_neighbors = 0
	alloc_bp_cost_eval = 0
	alloc_bp_collision = 0
	alloc_bp_cache = 0
	alloc_an_tree = 0
	alloc_an_finder = 0
	alloc_sampler_hook = 0
	alloc_rewire = 0
	n_successful_adds = 0
	n_iterations = 0

	for i in 1:n_samples
		n_iterations += 1

		# 1. Sample
		alloc_sample += @allocated x_rand = sample(sampler, state, problem)

		# 2. Find nearest
		alloc_find_nearest += @allocated (nearest_idx, nearest_dist) = find_nearest_neighbor(
			state.finder, x_rand, view(state.states, 1:state.node_count)
		)
		nearest_idx == -1 && continue
		x_nearest = state.states[nearest_idx]

		# 3. Steer
		alloc_steer += @allocated (x_new, _) = _steer_towards(bvp, x_nearest, x_rand, steering_dist, risk_radius)
		sum(abs2, x_new - x_nearest) < 1.0e-12 && continue

		# 4. Collision check
		alloc_collision += @allocated free = is_free_motion(problem.checker, x_nearest, x_new)
		!free && continue

		n_successful_adds += 1
		alloc_sample += @allocated reset!(edge_cost_cache)

		# 5. Find neighbors
		alloc_find_neighbors += @allocated find_neighbors_in_range!(
			candidate_indices_buffer,
			state.finder,
			x_new,
			search_radius_factor,
			view(state.states, 1:state.node_count)
		)

		# 6. Choose best parent (inline to measure sub-components)
		parent_idx = nearest_idx

		alloc_bp_cost_eval += @allocated cost_nearest_edge = bvp(state.states[nearest_idx], x_new)
		min_cost_to_new = state.costs[nearest_idx] + cost_nearest_edge
		alloc_bp_cache += @allocated setcost!(edge_cost_cache, nearest_idx, cost_nearest_edge)

		for idx in candidate_indices_buffer
			state.costs[idx] >= min_cost_to_new && continue

			alloc_bp_collision += @allocated free_bp = is_free_motion(problem.checker, state.states[idx], x_new)
			!free_bp && continue

			alloc_bp_cost_eval += @allocated cost_from_neighbor = bvp(state.states[idx], x_new)
			alloc_bp_cache += @allocated setcost!(edge_cost_cache, idx, cost_from_neighbor)

			if state.costs[idx] + cost_from_neighbor < min_cost_to_new
				min_cost_to_new = state.costs[idx] + cost_from_neighbor
				parent_idx = idx
			end
		end

		# 7. Add node
		alloc_an_tree += @allocated new_idx = tree_add_node!(state.tree, parent_idx)
		state.node_count = state.tree.node_count
		state.states[new_idx] = x_new
		state.costs[new_idx] = min_cost_to_new
		alloc_an_finder += @allocated state.finder = update_finder!(state.finder, x_new, new_idx, state.states)

		# 8. Sampler hook
		alloc_sampler_hook += @allocated on_node_added!(sampler, new_idx, parent_idx, state, problem)

		# 9. Rewire (inline to measure sub-components)
		for idx in candidate_indices_buffer
			idx == parent_idx && continue
			state.costs[new_idx] >= state.costs[idx] && continue

			if hascost(edge_cost_cache, idx)
				cost_through_new = cost(edge_cost_cache, idx)
			else
				alloc_rewire += @allocated free_rw = is_free_motion(problem.checker, x_new, state.states[idx])
				!free_rw && continue
				alloc_rewire += @allocated cost_through_new = bvp(x_new, state.states[idx])
				setcost!(edge_cost_cache, idx, cost_through_new)
			end

			if state.costs[new_idx] + cost_through_new < state.costs[idx]
				alloc_rewire += @allocated tree_rewire!(state.tree, idx, new_idx)

				new_cost_for_idx = state.costs[new_idx] + cost_through_new
				cost_difference = state.costs[idx] - new_cost_for_idx
				state.costs[idx] = new_cost_for_idx

				empty!(qbuf)
				push!(qbuf, idx)
				front = 1
				while front <= length(qbuf)
					curr_node = qbuf[front]; front += 1
					@inbounds for child in tree_get_children(state.tree, curr_node)
						state.costs[child] -= cost_difference
						push!(qbuf, child)
					end
				end
			end
		end
	end

	return (;
		alloc_sample, alloc_find_nearest, alloc_steer, alloc_collision,
		alloc_find_neighbors, alloc_bp_cost_eval, alloc_bp_collision,
		alloc_bp_cache, alloc_an_tree, alloc_an_finder, alloc_sampler_hook,
		alloc_rewire, n_successful_adds, n_iterations
	)
end

println("\nRunning $N_SAMPLES iterations with per-operation @allocated tracking...")

results = run_allocation_profiling!(
	state, sampler, problem, bvp, steering_dist, risk_radius,
	search_radius_factor, candidate_indices_buffer, edge_cost_cache, qbuf,
	N_SAMPLES
)

# ─── Report ─────────────────────────────────────────────────────────────────
r = results
total_alloc = r.alloc_sample + r.alloc_find_nearest + r.alloc_steer + r.alloc_collision +
	r.alloc_find_neighbors + r.alloc_bp_cost_eval + r.alloc_bp_collision + r.alloc_bp_cache +
	r.alloc_an_tree + r.alloc_an_finder + r.alloc_sampler_hook + r.alloc_rewire

println("\n--- Per-Operation Allocations (no TimerOutput) ---")
@printf("%-35s %12s %10s\n", "Operation", "Bytes", "% of Total")
@printf("%s\n", "-"^60)

function print_alloc_row(label, bytes, total)
	pct = total > 0 ? 100.0 * bytes / total : 0.0
	if bytes >= 1024^2
		@printf("%-35s %8.2f MiB %9.1f%%\n", label, bytes / 1024^2, pct)
	elseif bytes >= 1024
		@printf("%-35s %8.2f KiB %9.1f%%\n", label, bytes / 1024, pct)
	else
		@printf("%-35s %8d B   %9.1f%%\n", label, bytes, pct)
	end
end

print_alloc_row("Sample", r.alloc_sample, total_alloc)
print_alloc_row("Find Nearest", r.alloc_find_nearest, total_alloc)
print_alloc_row("Steer", r.alloc_steer, total_alloc)
print_alloc_row("Collision Check (main)", r.alloc_collision, total_alloc)
print_alloc_row("Find Neighbors in Range", r.alloc_find_neighbors, total_alloc)
println("  -- Best Parent breakdown --")
print_alloc_row("  BP: Cost Eval (bvp)", r.alloc_bp_cost_eval, total_alloc)
print_alloc_row("  BP: Collision Check", r.alloc_bp_collision, total_alloc)
print_alloc_row("  BP: Cache (setcost!)", r.alloc_bp_cache, total_alloc)
println("  -- Add Node breakdown --")
print_alloc_row("  AddNode: tree_add_node!", r.alloc_an_tree, total_alloc)
print_alloc_row("  AddNode: update_finder!", r.alloc_an_finder, total_alloc)
print_alloc_row("Sampler Hook", r.alloc_sampler_hook, total_alloc)
print_alloc_row("Rewire (collision+cost+tree)", r.alloc_rewire, total_alloc)
println("-"^60)
print_alloc_row("TOTAL MEASURED", total_alloc, total_alloc)

println("\n--- Summary ---")
@printf("Iterations:       %d\n", r.n_iterations)
@printf("Nodes added:      %d\n", r.n_successful_adds)
@printf("Total alloc:      %.2f MiB\n", total_alloc / 1024^2)

# ─── Part 3: TimerOutput per-call cost estimate ─────────────────────────────
println("\n\n")
println("="^80)
println("PART 3: TimerOutput per-call allocation cost")
println("="^80)

function measure_timeit_overhead()
	to = TimerOutput()
	dummy = Ref(0.0)

	# Warm up
	for _ in 1:100
		@timeit to "test" dummy[] += 1.0
	end
	TimerOutputs.reset_timer!(to)
	GC.gc()

	n_calls = 100_000
	alloc_timer = @allocated begin
		for _ in 1:n_calls
			@timeit to "Steer: Cost Eval" dummy[] += 1.0
		end
	end

	println("\n@timeit overhead for $n_calls calls:")
	@printf("  Total:    %8.2f KiB\n", alloc_timer / 1024)
	@printf("  Per call: %8.1f B\n", alloc_timer / n_calls)

	# Nested timeit
	TimerOutputs.reset_timer!(to)
	GC.gc()
	alloc_nested = @allocated begin
		for _ in 1:n_calls
			@timeit to "Best Parent" begin
				@timeit to "Steer: Cost Eval" dummy[] += 1.0
				@timeit to "Collision Check" dummy[] += 1.0
			end
		end
	end

	println("\nNested @timeit (parent + 2 children) for $n_calls calls:")
	@printf("  Total:    %8.2f KiB\n", alloc_nested / 1024)
	@printf("  Per call: %8.1f B (for 3 @timeit sections)\n", alloc_nested / n_calls)
end

measure_timeit_overhead()

println("\n--- Conclusion ---")
println("If per-call overhead is ~0 B, then the allocations come from")
println("the actual operations (bvp calls, collision checks, etc.).")
println("If per-call overhead is >0 B, multiply by ~300k calls to estimate")
println("total TimerOutput overhead.")
println()
