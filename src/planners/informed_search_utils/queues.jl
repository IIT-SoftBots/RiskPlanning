@inline function best_queue_priority(pq::PriorityQueue{K,T}) where {K,T}
	isempty(pq) && return T(Inf)
	return first(pq).second
end

@inline function enqueue_best!(pq::PriorityQueue{K,T}, key::K, priority::T) where {K,T}
	if haskey(pq, key)
		priority < pq[key] && (pq[key] = priority)
	else
		push!(pq, key => priority)
	end
	return nothing
end
