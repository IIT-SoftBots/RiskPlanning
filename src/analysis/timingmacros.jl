module TimingMacros
using TimerOutputs: @timeit, TimerOutput

export @maybe_timeit, Instrument, PlannerTimers, planner_timers

"What the `instrument` keyword of `plan!` accepts, see `planner_timers`."
const Instrument = Union{Bool, Symbol, TimerOutput}

"""
Timers of a run, `nothing` where nothing is timed. `phases` times the steps of the main loop. `kernels` times the edge
costs and collision checks inside them, which are so many that their timers slow the planner down.
"""
struct PlannerTimers{P <: Union{Nothing, TimerOutput}, K <: Union{Nothing, TimerOutput}}
	phases::P
	kernels::K
end

"""
	planner_timers(instrument) -> PlannerTimers

`false` times nothing, `true` times the phases, `:kernels` times the phases and the kernels. A `TimerOutput` of the caller
collects the phases.
"""
planner_timers(enabled::Bool) = enabled ? PlannerTimers(TimerOutput(), nothing) : PlannerTimers(nothing, nothing)
planner_timers(timer::TimerOutput) = PlannerTimers(timer, nothing)
function planner_timers(level::Symbol)
	level === :kernels || throw(ArgumentError("instrument must be a Bool, :kernels or a TimerOutput, got :$level"))
	timer = TimerOutput()
	return PlannerTimers(timer, timer)
end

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