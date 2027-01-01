# Best cost to come and parent of every state, in one sweep in order of time.
#
# Why one sweep is enough. Every edge goes forward in time. When a state is reached in order of time, all its parents are
# final, and the best of them is chosen once and for all. This is what rewiring in RRT* converges to.
# Why the cost to come can be the risk alone. All paths to a state arrive at the same time, so for every objective that does
# not fall with the risk, the path with the least risk is the best of them, whatever comes after. This needs edge costs that
# do not depend on the path before the edge.
#
# Both versions give the same costs; they differ
# in how many edges they price. `parents` holds the candidate parents of each state, all of them earlier.
# `pruning` leaves out states that cannot be part of the best plan: their cost is infinite. It is `nothing` to keep all.

# A cost whose edges depend on the path before them (`:carried` uncertainty of a bicycle) keeps what it needs for each state:
# `start_sweep!` clears it, `price` may read what the parent left, and `settle!` stores it once the best parent is known.
start_sweep!(cost, n) = nothing
price(cost, states, i, j) = cost(states[i], states[j])
settle!(cost, states, i, j) = nothing
"Can the edges be priced in any order?"
independent_edges(cost) = true

"Price every edge first, in parallel, then sweep."
function _eager_sweep(states::Vector{SVector{N, T}}, parents::Vector{Vector{Int}}, cost, pruning = nothing) where {N, T}
	independent_edges(cost) || throw(ArgumentError("these edges depend on the path before them: use lazy = true"))
	useful = [_useful(pruning, x, zero(T)) for x in states]
	prices = tmap(j -> useful[j] ? T[price(cost, states, i, j) for i in parents[j]] : T[], eachindex(states))
	costs, best = fill(T(Inf), length(states)), zeros(Int, length(states))
	costs[1] = zero(T)
	for j in 2:length(states)
		for (i, price) in zip(parents[j], prices[j])
			if costs[i] + price < costs[j]
				costs[j], best[j] = costs[i] + price, i
			end
		end
		_useful(pruning, states[j], costs[j]) || (costs[j] = T(Inf))
	end
	return costs, best
end

"""
Price only edges that can still improve their state. Costs are not negative, so `cost to come of the parent + lower bound of
the edge` is a lower bound on the total. Parents are tried from the least bound, and when a bound exceeds the best total so
far no later parent can win: the result is that of pricing every edge. A state is priced as
soon as all its parents are, by whichever thread is free: the graph is deep (states at the goal position follow one
another), so layers of independent states would be thin and leave threads waiting.
"""
function _lazy_sweep(states::Vector{SVector{N, T}}, parents::Vector{Vector{Int}}, cost, pruning = nothing) where {N, T}
	n = length(states)
	parents, reached = _reached_parents(states, parents, pruning)
	costs, best = fill(T(Inf), n), zeros(Int, n)
	costs[1] = zero(T)
	_in_time_order(parents, reached) do j
		_best_parent!(costs, best, states, parents[j], j, cost)
		_useful(pruning, states[j], costs[j]) || (costs[j] = T(Inf))
	end
	return costs, best
end

"The parents of each state that can be reached from the start themselves, and which states can. The others are never priced."
function _reached_parents(states, parents, pruning)
	n = length(states)
	reached = falses(n)
	reached[1] = true
	for j in 2:n
		_useful(pruning, states[j], zero(states[j][end])) || continue
		reached[j] = any(i -> reached[i], parents[j])
	end
	return [reached[j] ? filter(i -> reached[i], parents[j]) : Int[] for j in 1:n], reached
end
"Run `work(j)` for every reached state after the first, in parallel, and only when it is done for all `parents[j]`."
function _in_time_order(work, parents, reached)
	n = length(parents)
	jobs = count(reached) - 1
	jobs == 0 && return nothing
	children = [Int[] for _ in 1:n]
	for j in 2:n, i in parents[j]
		push!(children[i], j)
	end
	waiting = [Threads.Atomic{Int}(length(parents[j])) for j in 1:n]
	ready = Channel{Int}(n)
	release(i) = foreach(j -> Threads.atomic_sub!(waiting[j], 1) == 1 && put!(ready, j), children[i])
	release(1)
	done = Threads.Atomic{Int}(0)
	workers = min(Threads.nthreads(), jobs)
	@sync for _ in 1:workers
		Threads.@spawn try
			while true
				j = take!(ready)
				j == 0 && break
				work(j)
				release(j)
				if Threads.atomic_add!(done, 1) == jobs - 1 # the last state: stop every worker
					foreach(_ -> put!(ready, 0), 1:workers)
				end
			end
		catch err
			close(ready, err) # the other workers stop too, instead of waiting forever
			rethrow()
		end
	end
	return nothing
end

"Try the parents of state `j` from the least bound on the total, and stop when no other can do better."
function _best_parent!(costs::Vector{T}, best, states, parents, j, cost) where {T}
	isempty(parents) && return nothing
	x = states[j]
	order = sort!([(costs[i] + edge_lower_bound(cost, states[i], x), i) for i in parents])
	total, parent = T(Inf), 0
	for (bound, i) in order
		bound >= total && break
		c = costs[i] + price(cost, states, i, j)
		if c < total
			total, parent = c, i
		end
	end
	costs[j], best[j] = total, parent
	parent > 0 && settle!(cost, states, parent, j)
	return nothing
end
