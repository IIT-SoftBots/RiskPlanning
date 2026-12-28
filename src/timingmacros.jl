module TimingMacros
using TimerOutputs: @timeit, TimerOutput

export @maybe_timeit, planner_timer

planner_timer(enabled::Bool) = enabled ? TimerOutput() : nothing
planner_timer(timer::TimerOutput) = timer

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