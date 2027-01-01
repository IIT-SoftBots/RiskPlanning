# Run with julia --project=. -t1 scripts/benchmarks/bicycle.jl
include("../entry_count/bicycle.jl")
using Statistics

function measure(f::F, name, repetitions) where {F}
	value = f()
	function batch()
		for _ in 1:repetitions
			Base.donotdelete(f())
		end
	end
	batch()
	trials = [@timed batch() for _ in 1:11]
	@printf("%-20s %10.3f μs %10.0f bytes %6.0f allocations  %s\n", name,
		median(t.time for t in trials) * 1e6 / repetitions,
		minimum(t.bytes for t in trials) / repetitions,
		minimum(Base.gc_alloc_count(t.gcstats) for t in trials) / repetitions, value)
end

function benchmark_case(i)
	scene, path, start = problem(cases()[i])
	e = scene.robot.error
	measure("contact $i", 30) do
		first(pose_entry_count(ContactLines(), scene, path, start))
	end
	if i in (1, 6)
		measure("simulate $i", 1) do
			simulate(scene, path, start; runs = 64)
		end
	end
	i == 6 || return
	measure("moments", 2000) do
		propagate_moments(e, start, 1.0, 0.25, 0.5).cov[1, 1]
	end
	measure("walk", 100) do
		RiskPlanning.PoseEntryCount.walk_path((p, k, m, t) -> m.cov[1, 1], e, path, start, Val(6), 0.5)[1]
	end
	for rule in (HeadingGrid(81), HeadingBound(), FixedHeading(), ContactLines{3}())
		measure(string(typeof(rule)), 3) do
			first(pose_entry_count(rule, scene, path, start))
		end
	end
	for t in (0.1, 4.2)
		m = propagate_moments(e, start, 1.0, 0.0, t)
		c = RiskPlanning.PoseEntryCount.Encounter(e, SVector(t, 0.0, 0.0), 1.0, 0.0, m, scene.obstacles[1], t)
		measure("rate $t", 1000) do
			pose_entry_rate(ContactLines(), c, BODY, PERSON)
		end
	end
end

println(VERSION, " ", Sys.CPU_NAME, " ", Threads.nthreads())
if abspath(PROGRAM_FILE) == @__FILE__
	foreach(benchmark_case, 1:7)
end
