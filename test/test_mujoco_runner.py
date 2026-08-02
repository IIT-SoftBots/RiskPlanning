import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


RUNNER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "mujoco" / "mujoco_runner.py"
sys.path.insert(0, str(RUNNER_PATH.parent))
spec = importlib.util.spec_from_file_location("mujoco_runner", RUNNER_PATH)
assert spec is not None
mujoco_runner = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = mujoco_runner
spec.loader.exec_module(mujoco_runner)


def minimal_bundle():
    return {
        "schema_version": 3,
        "name": "unit_test_scene",
        "dimension": 2,
        "workspace": {"lo": [0.0, 0.0], "hi": [4.0, 3.0], "physical_walls": False},
        "robot": {"radius": 0.1, "center_offset": [0.0, 0.0]},
        "start": [0.5, 0.5],
        "goal": {"center": [3.5, 2.5], "radius": 0.1},
        "deterministic_obstacles": [
            {"shape": "box", "lo": [1.0, 1.0], "hi": [1.5, 2.0]},
        ],
        "uncertain_obstacles": [
            {
                "shape": "disk",
                "mean": [2.5, 1.5],
                "radius": 0.2,
                "covariance": [[0.1, 0.0], [0.0, 0.1]],
                "severity": 1.0,
            },
        ],
        "uncertainty_dist_type": "gaussian",
        "robot_centerline_frame": "physical_robot_center",
        "robot_centerline": [[0.5, 0.5], [3.5, 2.5]],
        "rollout": {
            "count": 1,
            "physics_timestep": 0.002,
            "control_timestep": 0.008,
            "max_speed": 0.35,
            "max_acceleration": 0.35,
            "goal_tolerance": 0.1,
            "max_tracking_error": 0.5,
            "max_simulation_time": 10.0,
            "initial_yaw": 0.0,
            "robot_model": "stanford_tidybot_base",
            "obstacle_asset_mode": "primitive",
            "seed": None,
        },
        "h3": {"sampling_owner": "julia", "realizations": []},
    }


def short_goal_bundle():
    bundle = minimal_bundle()
    bundle["workspace"] = {"lo": [-1.0, -1.0], "hi": [2.0, 1.0]}
    bundle["start"] = [0.0, 0.0]
    bundle["goal"] = {"center": [0.3, 0.0], "radius": 0.1}
    bundle["deterministic_obstacles"] = []
    bundle["uncertain_obstacles"] = []
    bundle["robot_centerline"] = [[0.0, 0.0], [0.3, 0.0]]
    bundle["rollout"]["max_simulation_time"] = 3.0
    return bundle


def deterministic_collision_bundle():
    bundle = short_goal_bundle()
    bundle["goal"] = {"center": [1.0, 0.0], "radius": 0.1}
    bundle["robot_centerline"] = [[0.0, 0.0], [1.0, 0.0]]
    bundle["deterministic_obstacles"] = [
        {"shape": "box", "lo": [0.2, -0.2], "hi": [0.4, 0.2]},
    ]
    bundle["rollout"]["max_simulation_time"] = 3.0
    return bundle


def parallel_short_goal_bundle():
    bundle = short_goal_bundle()
    bundle["rollout"]["count"] = 3
    bundle["h3"]["realizations"] = [
        {"index": index, "uncertain_centers": []}
        for index in range(3)
    ]
    return bundle


class MujocoRunnerTests(unittest.TestCase):
    def test_build_mjcf_contains_expected_named_geoms(self):
        xml = mujoco_runner.build_mjcf(minimal_bundle())

        self.assertIn('name="base_link"', xml)
        self.assertIn('name="deterministic_0"', xml)
        self.assertIn('name="uncertain_0_body"', xml)
        self.assertIn('name="joint_x"', xml)
        self.assertIn('name="workspace_wall_left"', xml)
        self.assertIn('name="workspace_wall_top"', xml)

    def test_physical_workspace_walls_enable_contacts(self):
        bundle = minimal_bundle()
        bundle["workspace"]["physical_walls"] = True

        root = mujoco_runner.ET.fromstring(mujoco_runner.build_mjcf(bundle))
        wall = root.find(".//geom[@name='workspace_wall_left']")

        self.assertIsNotNone(wall)
        self.assertNotEqual(wall.attrib.get("contype", "1"), "0")
        self.assertNotEqual(wall.attrib.get("conaffinity", "1"), "0")

    def test_seeded_bundle_requires_one_realization_per_rollout(self):
        bundle = minimal_bundle()
        bundle["rollout"]["seed"] = 123

        with self.assertRaisesRegex(ValueError, "one H3 realization"):
            mujoco_runner.build_mjcf(bundle)

    def test_realistic_mode_uses_bounded_visual_and_collision_geometry(self):
        bundle = minimal_bundle()
        bundle["rollout"]["obstacle_asset_mode"] = "realistic"

        root = mujoco_runner.ET.fromstring(mujoco_runner.build_mjcf(bundle))
        body = root.find(".//body[@name='uncertain_0_body']")
        visual = root.find(".//geom[@name='uncertain_0_visual']")
        collision = root.find(".//geom[@name='uncertain_0_collision_0']")
        deterministic_box = root.find(".//geom[@name='deterministic_0']")
        mesh = root.find(".//mesh[@name='uncertain_0_visual_mesh']")

        self.assertIsNotNone(body)
        self.assertEqual(body.attrib["pos"].split()[2], "0")
        self.assertIsNotNone(visual)
        self.assertEqual(visual.attrib["contype"], "0")
        self.assertIsNotNone(collision)
        self.assertEqual(collision.attrib["type"], "mesh")
        self.assertEqual(collision.attrib["mesh"], "uncertain_0_visual_mesh")
        self.assertIsNotNone(deterministic_box)
        self.assertIsNotNone(mesh)
        self.assertIn("obstacles/backpack.stl", mesh.attrib["file"])

    def test_realistic_asset_categories_remain_inside_planner_bounds(self):
        expected = (
            (0.20, 0, "backpack"),
            (0.30, 0, "cardboard_box"),
            (0.30, 1, "office_chair"),
            (0.50, 0, "office_chair"),
            (0.80, 0, "table"),
        )
        for radius, variant_index, expected_name in expected:
            with self.subTest(radius=radius, variant_index=variant_index):
                assignment = mujoco_runner._realistic_asset_assignment({"shape": "disk", "radius": radius}, variant_index)
                scaled_radius = assignment["scale"] * assignment["asset"]["bound_radius"]
                self.assertEqual(assignment["name"], expected_name)
                self.assertLessEqual(scaled_radius, radius)

    def test_realistic_yaw_is_seeded_by_obstacle_and_realization(self):
        bundle = minimal_bundle()
        bundle["rollout"]["seed"] = 91

        yaw = mujoco_runner._obstacle_yaw(bundle, "uncertain", 2, 3)

        self.assertEqual(yaw, mujoco_runner._obstacle_yaw(bundle, "uncertain", 2, 3))
        self.assertNotEqual(yaw, mujoco_runner._obstacle_yaw(bundle, "uncertain", 2, 4))
        self.assertNotEqual(yaw, mujoco_runner._obstacle_yaw(bundle, "deterministic", 2, 3))

    def test_rejects_unknown_obstacle_asset_mode(self):
        bundle = minimal_bundle()
        bundle["rollout"]["obstacle_asset_mode"] = "fuel"

        with self.assertRaisesRegex(ValueError, "obstacle_asset_mode"):
            mujoco_runner.build_mjcf(bundle)

    def test_rejects_unknown_heading_mode(self):
        bundle = minimal_bundle()
        bundle["rollout"]["heading_mode"] = "face_goal"

        with self.assertRaisesRegex(ValueError, "heading_mode"):
            mujoco_runner.build_mjcf(bundle)

    def test_polyline_distance_and_arclength_profile_helpers(self):
        path = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]

        self.assertAlmostEqual(mujoco_runner._distance_to_polyline((0.5, 0.2), path), 0.2)
        cumulative = mujoco_runner._cumulative_path_lengths(path)
        self.assertEqual(cumulative, [0.0, 1.0, 2.0])
        self.assertEqual(mujoco_runner._interpolate_path_at_length(path, cumulative, 1.5), (1.5, 0.0))

    def test_path_tangent_heading_averages_lookahead_samples(self):
        profile = mujoco_runner.ArcLengthProfile(
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)],
            max_speed=1.0,
            max_acceleration=1.0,
        )

        heading = profile.mean_heading_at_distance(0.9, 0.2, 0.0)

        self.assertAlmostEqual(heading, math.atan2(3.0, 2.0))

    def test_view_realization_selection_and_overlay_downsampling(self):
        self.assertLessEqual(mujoco_runner.DEFAULT_VIEW_SPEED, 2.0)

        bundle = minimal_bundle()
        self.assertIsNone(mujoco_runner._view_realization_index(bundle, 0))
        with self.assertRaisesRegex(IndexError, "only --view-realization 0"):
            mujoco_runner._view_realization_index(bundle, 1)

        bundle["h3"]["realizations"] = [{"index": 1, "uncertain_centers": [[2.5, 1.5]]}]
        self.assertEqual(mujoco_runner._view_realization_index(bundle, 0), 0)
        with self.assertRaisesRegex(IndexError, "out of range"):
            mujoco_runner._view_realization_index(bundle, 1)
        self.assertEqual(mujoco_runner._downsample_points([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)], 2), [(0.0, 0.0), (2.0, 0.0)])

        with self.assertRaisesRegex(ValueError, "overlay_update_stride"):
            mujoco_runner._view_bundle(bundle, overlay_update_stride=0)

    def test_native_tidybot_model_compiles_and_has_expected_actuators(self):
        model = mujoco_runner.build_model(minimal_bundle())

        self.assertEqual(model.nu, 3)
        self.assertGreater(mujoco_runner.measure_tidybot_bound_radius(model)["planner_bound_radius"], 0.0)

    def test_native_realistic_model_compiles_and_resets_seeded_pose(self):
        bundle = minimal_bundle()
        bundle["rollout"]["obstacle_asset_mode"] = "realistic"
        bundle["rollout"]["seed"] = 91
        bundle["h3"]["realizations"] = [{"index": 1, "uncertain_centers": [[2.6, 1.4]]}]
        bundle["deterministic_obstacles"].extend(
            {"shape": "disk", "center": [center, 0.3], "radius": radius}
            for center, radius in ((0.3, 0.3), (1.5, 0.5), (3.4, 0.8))
        )

        mujoco = mujoco_runner._native_mujoco()
        model = mujoco_runner.build_model(bundle)
        data = mujoco.MjData(model)
        mujoco_runner.reset_h3_environment(model, data, bundle, 0)
        body_id = mujoco_runner._body_id(mujoco, model, "uncertain_0_body")
        mocap_id = int(model.body_mocapid[body_id])
        expected_quaternion = mujoco_runner._yaw_quaternion(
            mujoco_runner._obstacle_yaw(bundle, "uncertain", 0, 0)
        )

        self.assertGreaterEqual(model.geom("deterministic_1_visual").id, 0)
        self.assertGreaterEqual(model.geom("deterministic_2_visual").id, 0)
        self.assertGreaterEqual(model.geom("deterministic_3_collision_0").id, 0)
        self.assertEqual(tuple(data.mocap_pos[mocap_id]), (2.6, 1.4, 0.0))
        for actual, expected in zip(data.mocap_quat[mocap_id], expected_quaternion):
            self.assertAlmostEqual(actual, expected)

    def test_connected_tracking_overlay_compiles(self):
        mujoco = mujoco_runner._native_mujoco()
        model = mujoco_runner.build_model(minimal_bundle())
        scene = mujoco.MjvScene(model, maxgeom=64)
        viewer = SimpleNamespace(user_scn=scene)

        mujoco_runner._draw_tracking_overlay(
            mujoco,
            viewer,
            [(0.0, 0.0), (1.0, 0.5), (2.0, 0.5)],
            [(0.0, 0.0), (0.5, 0.25)],
            minimal_bundle()["workspace"],
        )

        self.assertGreater(scene.ngeom, 3)

    def test_tracking_overlay_respects_custom_geom_budget(self):
        mujoco = mujoco_runner._native_mujoco()
        model = mujoco_runner.build_model(minimal_bundle())
        scene = mujoco.MjvScene(model, maxgeom=64)
        viewer = SimpleNamespace(user_scn=scene)
        planned_path = [(float(index), 0.0) for index in range(100)]
        executed_path = [(0.05 * index, 0.1) for index in range(100)]

        mujoco_runner._draw_tracking_overlay(
            mujoco,
            viewer,
            planned_path,
            executed_path,
            minimal_bundle()["workspace"],
            max_overlay_geoms=12,
        )

        self.assertLessEqual(scene.ngeom, 12)

    def test_tidybot_rollout_reaches_short_goal(self):
        summary = mujoco_runner.evaluate_bundle(short_goal_bundle())

        self.assertEqual(summary["reached_goal_count"], 1)
        self.assertEqual(summary["timeout_count"], 0)
        self.assertEqual(summary["obstacle_asset_mode"], "primitive")
        self.assertEqual(summary["heading_mode"], "fixed")
        self.assertLess(summary["max_tracking_error"], 0.05)
        self.assertLess(summary["max_path_deviation_error"], 0.05)
        self.assertGreater(summary["wall_time_seconds"], 0.0)
        self.assertGreater(summary["realtime_factor"], 0.0)
        self.assertIn("path_deviation_error", summary["rollouts"][0]["samples"][0])
        self.assertIn("reference_yaw", summary["rollouts"][0]["samples"][0])

    def test_parallel_rollouts_match_serial_results(self):
        bundle = parallel_short_goal_bundle()

        serial = mujoco_runner.evaluate_bundle(bundle, workers=1)
        parallel = mujoco_runner.evaluate_bundle(bundle, workers=2)

        self.assertEqual(parallel["parallel_backend"], "process")
        self.assertEqual(parallel["worker_count"], 2)
        self.assertEqual(
            [rollout["realization_index"] for rollout in serial["rollouts"]],
            [rollout["realization_index"] for rollout in parallel["rollouts"]],
        )
        self.assertEqual(
            [rollout["status"] for rollout in serial["rollouts"]],
            [rollout["status"] for rollout in parallel["rollouts"]],
        )
        for field in (
            "reached_goal_count",
            "uncertain_collision_count",
            "deterministic_collision_count",
            "boundary_collision_count",
            "timeout_count",
            "tracking_failure_count",
        ):
            self.assertEqual(serial[field], parallel[field])

    def test_worker_count_validation_and_auto_resolution(self):
        self.assertEqual(mujoco_runner._resolve_worker_count(1, 4), 1)
        self.assertEqual(mujoco_runner._resolve_worker_count(8, 2), 2)
        self.assertGreaterEqual(mujoco_runner._resolve_worker_count(0, 2), 1)
        with self.assertRaisesRegex(ValueError, "greater than or equal to zero"):
            mujoco_runner._resolve_worker_count(-1, 2)
        with self.assertRaisesRegex(ValueError, "integer"):
            mujoco_runner._resolve_worker_count(True, 2)

    def test_tidybot_rollout_stops_at_deterministic_collision(self):
        bundle = deterministic_collision_bundle()
        summary = mujoco_runner.evaluate_bundle(bundle)
        rollout = summary["rollouts"][0]
        max_steps = int(bundle["rollout"]["max_simulation_time"] / bundle["rollout"]["physics_timestep"])

        self.assertEqual(rollout["status"], "collided_deterministic")
        self.assertTrue(rollout["collided_deterministic"])
        self.assertEqual(summary["deterministic_collision_count"], 1)
        self.assertIsNotNone(rollout["first_contact"])
        self.assertLess(rollout["simulation_time"], bundle["rollout"]["max_simulation_time"])
        self.assertLess(rollout["physics_steps"], max_steps)

    def test_realistic_collision_geometry_stops_tidybot(self):
        bundle = deterministic_collision_bundle()
        bundle["deterministic_obstacles"] = [
            {"shape": "disk", "center": [0.3, 0.0], "radius": 0.2},
        ]
        bundle["rollout"]["obstacle_asset_mode"] = "realistic"

        summary = mujoco_runner.evaluate_bundle(bundle)
        rollout = summary["rollouts"][0]

        self.assertEqual(summary["obstacle_asset_mode"], "realistic")
        self.assertEqual(rollout["status"], "collided_deterministic")
        self.assertTrue(rollout["collided_deterministic"])
        self.assertTrue(rollout["first_contact"]["deterministic"])
        self.assertIn("robot_geom", rollout["first_contact"])
        self.assertIn("other_geom", rollout["first_contact"])
        self.assertIn("position", rollout["first_contact"])
        self.assertIn("distance", rollout["first_contact"])


if __name__ == "__main__":
    unittest.main()
