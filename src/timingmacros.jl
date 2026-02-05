module TimingMacros
using TimerOutputs: @timeit

export @maybe_timeit

"""
    @maybe_timeit timer "Label" expression

If `timer` is not nothing, records time/allocations. Otherwise just runs the expression.
"""
macro maybe_timeit(timer, label, expr)
    return esc(quote
        if $timer !== nothing
            @timeit $timer $label $expr
        else
            $expr
        end
    end)
end
end