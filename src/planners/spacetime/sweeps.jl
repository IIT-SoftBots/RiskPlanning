# Best cost to come and parent of every state, in one sweep in order of time. Both versions give the same costs; they differ
# in how many edges they price. `parents` holds the candidate parents of each state, all of them earlier.

"Price every edge first, in parallel, then sweep."
function _eager_sweep(states::Vector{SVector{3, T}}, parents::Vector{Vector{Int}}, cost) where {T}
	prices = tmap(j -> T[cost(states[i], states[j]) for i in parents[j]], eachindex(states))
	costs, best = fill(T(Inf), length(states)), zeros(Int, length(states))
	costs[1] = zero(T)
	for j in 2:length(states), (i, price) in zip(parents[j], prices[j])
		if costs[i] + price < costs[j]
			costs[j], best[j] = costs[i] + price, i
		end
	end
	return costs, best
end

"""
Price only edges that can still improve their state. A state is priced as
soon as all its parents are, by whichever thread is free: the graph is deep (states at the goal position follow one
another), so layers of independent states would be thin and leave threads waiting.
"""
function _lazy_sweep(states::Vector{SVector{3, T}}, parents::Vector{Vector{Int}}, cost) where {T}
	n = length(states)
	reached = falses(n)
	reached[1] = true
	for j in 2:n # parents that cannot be reached from the start are never priced
		filter!(i -> reached[i], parents[j])
		reached[j] = !isempty(parents[j])
	end
	costs, best = fill(T(Inf), n), zeros(Int, n)
	costs[1] = zero(T)
	jobs = count(reached) - 1
	jobs == 0 && return costs, best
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
				_best_parent!(costs, best, states, parents[j], j, cost)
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
	return costs, best
end

"Try the parents of state `j` from the least bound on the total, and stop when no other can do better."
function _best_parent!(costs::Vector{T}, best, states, parents, j, cost) where {T}
	isempty(parents) && return nothing
	x = states[j]
	order = sort!([(costs[i] + edge_lower_bound(cost, states[i], x), i) for i in parents])
	total, parent = T(Inf), 0
	for (bound, i) in order
		bound >= total && break
		c = costs[i] + cost(states[i], x)
		if c < total
			total, parent = c, i
		end
	end
	costs[j], best[j] = total, parent
	return nothing
end
