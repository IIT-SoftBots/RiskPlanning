# Scenes with furniture and pedestrians: random ones, the 100 of the paper, and the one drawn in the paper.
#
# Four boxes stand between (0, 0) and (10, 0), and two pedestrians cross at about the time when a direct robot is there.
# All errors have a velocity. Boxes stand still at a place that is known more or less well.

"Rectangle of 1.2 m x 0.5 m that moves in any direction and never turns, with a tracking error of 20 cm."
sliding_robot() = Robot(box_polygon(1.2, 0.5), TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2))
"The same rectangle as a bicycle that drives forward, drawn around its rear axle, with feedback and noise on speed and steering."
bicycle_robot() = Robot(translate(box_polygon(1.2, 0.5), SVector(0.3, 0.0)),
	BicycleError(BicycleDynamics(0.7, 0.6); speed_std = 0.15, steer_std = 0.12, along = 0.8, lateral = 0.6, heading = 1.2))

_point(p) = SVector{2, Float64}(p[1], p[2])
"Box with half sides `half` at `p`, known within `std` metres. With `std = 0` its place is certain."
furniture(p, half, std) = Obstacle(box_polygon(2half[1], 2half[2]), _point(p), iszero(std) ? NoError() : ConstantVelocity(position_std = std))
pedestrian(p, v) = Obstacle(regular_polygon(Val(8), 0.25), LinearMotion(_point(p), _point(v)), ConstantVelocity(position_std = 0.05, velocity_std = 0.05, noise = 0.08))
_with_boxes(robot, obstacles, boxes) = Scene(robot, (obstacles..., (furniture(p, half, 0.0) for (p, half) in boxes)...))

"""
	pedestrian_scene(seed; robot = sliding_robot(), pedestrians = 2, uncertain = 4, certain = 0, extra_boxes = [])

Random scene with the given numbers of pedestrians, of boxes known within 2 to 30 cm, and of boxes whose place is certain.
`extra_boxes` are more certain boxes at places of your choice, as `(centre, half sides)`.
"""
function pedestrian_scene(seed; robot = sliding_robot(), pedestrians = 2, uncertain = 4, certain = 0, extra_boxes = [])
	pedestrians + uncertain + certain + length(extra_boxes) > 0 || throw(ArgumentError("a scene needs at least one obstacle"))
	rng = Xoshiro(seed)
	between(a, b) = a + (b - a) * rand(rng)
	boxes = Tuple{SVector{2, Float64}, SVector{2, Float64}, Float64}[]
	function add_boxes!(n)
		attempts = 0
		while n > 0
			(attempts += 1) > 10_000 && error("No room for so many boxes; ask for fewer or try another seed.")
			half, p = SVector(between(0.2, 0.6), between(0.2, 0.6)), SVector(between(2, 8), between(-2.2, 2.2))
			all(b -> hypot((b[1] - p)...) > 1.2, boxes) || continue
			push!(boxes, (p, half, rand(rng, (0.02, 0.1, 0.2, 0.3))))
			n -= 1
		end
	end
	add_boxes!(uncertain)
	people = map(1:pedestrians) do _
		x, side, speed, tilt = between(2.5, 8.5), rand(rng, (-1, 1)), between(0.6, 1.2), between(-0.4, 0.4)
		v = speed * SVector(sin(tilt), side * cos(tilt))
		pedestrian(SVector(x, 0.0) - v * (x / 1.4 + between(-1.2, 1.2)), v)
	end
	add_boxes!(certain)
	uncertain_boxes = [furniture(b...) for b in boxes[1:uncertain]]
	certain_boxes = [furniture(p, half, 0.0) for (p, half, _) in boxes[(uncertain + 1):end]]
	return _with_boxes(robot, (people..., uncertain_boxes..., certain_boxes...), extra_boxes)
end

"The scene drawn in the paper: two boxes known within 3 cm, one within 25 cm, two pedestrians."
drawn_scene(; robot = sliding_robot(), extra_boxes = []) = _with_boxes(robot,
	(pedestrian((5.0, -4.6), (0.0, 1.0)), pedestrian((8.6, 3.9), (0.0, -0.75)),
		furniture((3.2, 0.9), (0.5, 0.5), 0.03), furniture((3.4, -1.6), (0.5, 0.4), 0.25), furniture((6.9, 0.2), (0.4, 0.6), 0.03)), extra_boxes)

"The 100 scenes of the paper as `(scene, best)`, where `best` is the cost of the best plan of its grid search."
function paper_scenes(; robot = sliding_robot(), extra_boxes = [])
	return map(JSON.parsefile(joinpath(pkgdir(@__MODULE__), "data", "scenes", "paper_scenes.json"))) do D
		people = [pedestrian(o["p0"], o["v"]) for o in D["obstacles"] if o["half"] === nothing]
		boxes = [furniture(o["p0"], o["half"], o["s0"]) for o in D["obstacles"] if o["half"] !== nothing]
		(_with_boxes(robot, (people..., boxes...), extra_boxes), Float64(D["grid_best"]))
	end
end
"Scene `k` of the 100 of the paper."
paper_scene(k; kw...) = first(paper_scenes(; kw...)[k])
