"What the model predicts along a plan, time by time: where the robot may be, and how fast the expected entries grow."
module SceneTimelines

using ..Geometry
using ..Dynamics
using ..ErrorModels
using ..Scenes
using ..EntryCount
using ..PoseEntryCount
using ..PoseEntryCount: Encounter, contact_geometry
using ..MonteCarlo: sample_path
using LinearAlgebra
using StaticArrays

export SceneTimeline, scene_timeline, expected_entries

"""
	SceneTimeline

At each of the `times`:
- `nominal`: planned pose `(x, y, θ)` of the robot;
- `mean`, `cov`: law of its error, as a twist `ξ` in the frame of the body. The true pose is `pose_compose(nominal, ξ)`;
- `rates[time, obstacle]`: expected entries per second into each obstacle, without the severity.
"""
struct SceneTimeline
	times::Vector{Float64}
	nominal::Vector{SVector{3, Float64}}
	mean::Vector{SVector{3, Float64}}
	cov::Vector{SMatrix{3, 3, Float64, 9}}
	rates::Matrix{Float64}
end

"""
	scene_timeline(scene, path::TimedPath; dt = 0.02, rule = UpperBound()) -> SceneTimeline
	scene_timeline(scene, path::ArcPath, start::PoseMoments; dt = 0.02, rule = ContactLines()) -> SceneTimeline

Predicted law of the robot and rates of entry along a plan, for plots. For the count itself use `entry_count` or
`pose_entry_count`, which place their points in time better.
"""
function scene_timeline(scene::Scene, path::TimedPath{2}; dt = 0.02, rule = UpperBound())
	times, points = sample_path(path, dt)
	n = length(times)
	boundaries = map(o -> Boundary(minkowski_difference(scene.robot.shape, o.shape)), scene.obstacles)
	rates = zeros(n, length(scene.obstacles))
	for i in 1:n
		k = min(i, n - 1) # at a corner, the velocity after it
		v = (points[k + 1] - points[k]) / (times[k + 1] - times[k])
		for (j, (o, S)) in enumerate(zip(scene.obstacles, boundaries))
			moments = error_moments(scene.robot.error, times[i]) + error_moments(o.error, times[i])
			det(moments.ww) > 0 || continue # nothing is uncertain
			rates[i, j] = entry_rate(rule, JointCovariance(moments), S, points[i] - nominal_position(o.motion, times[i]), v - o.motion.velocity)
		end
	end
	cov = map(times) do t
		P = error_moments(scene.robot.error, t).ww
		SMatrix{3, 3, Float64, 9}(P[1, 1], P[2, 1], 0, P[1, 2], P[2, 2], 0, 0, 0, 0)
	end
	return SceneTimeline(times, [SVector(p[1], p[2], 0.0) for p in points], fill(zero(SVector{3, Float64}), n), cov, rates)
end

function scene_timeline(scene::Scene{<:Robot{<:Any, <:BicycleError}}, path::ArcPath, start::PoseMoments; dt = 0.02, rule = ContactLines())
	error = scene.robot.error
	times, nominal = sample_path(path, dt)
	laws = [start]
	for i in 2:length(times)
		push!(laws, propagate_moments(error, laws[end], nominal[i - 1][2], nominal[i - 1][3], times[i] - times[i - 1]))
	end
	rates = zeros(length(times), length(scene.obstacles))
	for (j, o) in enumerate(scene.obstacles)
		geometry = contact_geometry(rule, scene.robot.shape, o.shape)
		for (i, (t, (pose, v, κ), law)) in enumerate(zip(times, nominal, laws))
			rates[i, j] = pose_entry_rate(rule, Encounter(error, pose, v, κ, law, o, t), geometry)
		end
	end
	pose = SVector(1, 2, 3)
	return SceneTimeline(times, first.(nominal), [l.mean[pose] for l in laws], [l.cov[pose, pose] for l in laws], rates)
end

"Expected entries from the start to each time, one column per obstacle."
function expected_entries(line::SceneTimeline)
	total = zero(line.rates)
	for i in 2:length(line.times)
		total[i, :] = total[i - 1, :] + (line.times[i] - line.times[i - 1]) * (line.rates[i - 1, :] + line.rates[i, :]) / 2
	end
	return total
end

end # module SceneTimelines
