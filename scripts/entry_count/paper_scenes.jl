# The random scenes of the paper: a rectangular robot of 1.2 m x 0.5 m, pedestrians and boxes, read from JSON.
using RiskPlanning, StaticArrays

const PAPER_ROBOT = Robot(box_polygon(1.2, 0.5), TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2))

function read_obstacle(o)
	motion = LinearMotion(SVector{2, Float64}(o["p0"]), SVector{2, Float64}(o["v"]))
	o["half"] === nothing && return Obstacle(regular_polygon(Val(8), 0.25), motion, ConstantVelocity(position_std = o["s0"], velocity_std = 0.05, noise = 0.08))
	a, b = Float64.(o["half"])
	return Obstacle(box_polygon(2a, 2b), motion, ConstantVelocity(position_std = o["s0"]))
end
read_scene(D) = Scene(PAPER_ROBOT, Tuple(read_obstacle.(sort(D["obs"]; by = o -> o["half"] === nothing))))
read_path(r) = (n = length(r["Q"]) - 1; [SVector(Float64(q[1]), Float64(q[2]), r["T"] * (k - 1) / n) for (k, q) in enumerate(r["Q"])])
