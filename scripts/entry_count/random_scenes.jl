# Scenes with furniture and pedestrians: the 100 random ones of the paper, new ones, and the one drawn in the paper.
#
# The robot is a rectangle of 1.2 m x 0.5 m that moves in any direction without turning, from (0, 0) to (10, 0). Four
# boxes stand between them and two pedestrians cross at about the time when a direct robot is there. All errors have a
# velocity: tracking error of the robot, prediction error of the pedestrians. Boxes stand still at a place that is known
# more or less well.
using JSON, Random, RiskPlanning, StaticArrays

const ROBOT = Robot(box_polygon(1.2, 0.5), TrackingLoop(Kp = 4.0, Kd = 4.0, position_std = 0.2))
const GOAL = SVector(10.0, 0.0)

furniture(p, half, std) = Obstacle(box_polygon(2half[1], 2half[2]), LinearMotion(SVector{2, Float64}(p), SVector(0.0, 0.0)), ConstantVelocity(position_std = std))
pedestrian(p, v) = Obstacle(regular_polygon(Val(8), 0.25), LinearMotion(SVector{2, Float64}(p), SVector{2, Float64}(v)), ConstantVelocity(position_std = 0.05, velocity_std = 0.05, noise = 0.08))

"The 100 scenes of the paper as `(scene, best)`, where `best` is the cost of the best plan of its grid search."
function paper_scenes(file = joinpath(@__DIR__, "paper_scenes.json"))
	return map(JSON.parsefile(file)) do D
		people = [pedestrian(o["p0"], o["v"]) for o in D["obstacles"] if o["half"] === nothing]
		boxes = [furniture(o["p0"], o["half"], o["s0"]) for o in D["obstacles"] if o["half"] !== nothing]
		(Scene(ROBOT, (people..., boxes...)), Float64(D["grid_best"]))
	end
end

"""
	random_scene(seed; pedestrians = 2, uncertain = 4, certain = 0)

A new scene, drawn like those of the paper (which come from another random number generator), with the given numbers of
pedestrians, of boxes known within 2 to 30 cm, and of boxes whose place is certain. More certain boxes leave the rest as it is.
"""
function random_scene(seed; pedestrians = 2, uncertain = 4, certain = 0)
	pedestrians + uncertain + certain > 0 || throw(ArgumentError("a scene needs at least one obstacle"))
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
	known = [Obstacle(box_polygon(2half[1], 2half[2]), p, NoError()) for (p, half, _) in boxes[(uncertain + 1):end]]
	return Scene(ROBOT, (people..., (furniture(b...) for b in boxes[1:uncertain])..., known...))
end

"The scene drawn in the paper: two boxes known within 3 cm, one within 25 cm, two pedestrians."
drawn_scene() = Scene(ROBOT, (pedestrian((5.0, -4.6), (0.0, 1.0)), pedestrian((8.6, 3.9), (0.0, -0.75)),
	furniture((3.2, 0.9), (0.5, 0.5), 0.03), furniture((3.4, -1.6), (0.5, 0.4), 0.25), furniture((6.9, 0.2), (0.4, 0.6), 0.03)))
