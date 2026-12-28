"Costs of the edges around one new node, reused when its neighbours are rewired."
module EdgeCaches

export EdgeCostCache, reset!, hascost, cost, setcost!, ensure_capacity!

# Dense (array-backed) cache for edge costs keyed by node index (Int)
mutable struct EdgeCostCache{T}
    vals::Vector{T}         # cached values
    stamp::Vector{UInt32}   # stamp per index
    epoch::UInt32           # current epoch
end

function EdgeCostCache{T}(n::Int) where {T}
    EdgeCostCache{T}(fill(zero(T), n), fill(UInt32(0), n), UInt32(1))
end

@inline function reset!(c::EdgeCostCache)
    c.epoch += UInt32(1)
    if c.epoch == UInt32(0)           # overflow safety: very rare
        fill!(c.stamp, UInt32(0))
        c.epoch = UInt32(1)
    end
    return nothing
end

@inline hascost(c::EdgeCostCache, i::Int) = (@inbounds c.stamp[i] == c.epoch)

@inline cost(c::EdgeCostCache{T}, i::Int) where {T} = (@inbounds c.vals[i])

@inline function setcost!(c::EdgeCostCache{T}, i::Int, v::T) where {T}
    @inbounds begin
        c.vals[i]  = v
        c.stamp[i] = c.epoch
    end
    return nothing
end

# Grow if needed (when node_count increases)
function ensure_capacity!(c::EdgeCostCache{T}, n::Int) where {T}
    if length(c.vals) < n
        old = length(c.vals)
        resize!(c.vals, n)
        resize!(c.stamp, n)
        fill!(view(c.vals, old+1:n), zero(T))
        fill!(view(c.stamp, old+1:n), UInt32(0))
    end
    return nothing
end

end # module EdgeCaches
