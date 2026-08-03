"""Build and evaluate planar H3 MuJoCo environments from a RiskPlanning JSON bundle.

The runner uses the Stanford TidyBot base model vendored from MuJoCo Menagerie.
The planner supplies a geometric robot-center path; this script time-parameterizes
that path into planar position references for TidyBot's native MuJoCo position
actuators and advances execution with ``mj_step``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import json
import math
import multiprocessing
import os
import random
import struct
import time
import zlib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET


SCHEMA_VERSION = 3
OBSTACLE_HEIGHT = 0.6
GOAL_MARKER_HEIGHT = 0.002
MINIMUM_GEOM_RADIUS = 1e-6
DEFAULT_PHYSICS_TIMESTEP = 0.002
DEFAULT_CONTROL_TIMESTEP = 0.008
DEFAULT_MAX_SPEED = 0.35
DEFAULT_MAX_ACCELERATION = 0.35
DEFAULT_GOAL_TOLERANCE = 0.10
DEFAULT_MAX_TRACKING_ERROR = 0.50
DEFAULT_INITIAL_YAW = 0.0
DEFAULT_HEADING_MODE = "fixed"
DEFAULT_HEADING_LOOKAHEAD = 0.2
DEFAULT_HEADING_SAMPLE_COUNT = 10
DEFAULT_VIEW_FPS = 50.0
DEFAULT_VIEW_SPEED = 2.0
DEFAULT_OVERLAY_UPDATE_STRIDE = 5
DEFAULT_MAX_OVERLAY_GEOMS = 512
DEFAULT_SCREENSHOT_WIDTH = 1600
DEFAULT_SCREENSHOT_HEIGHT = 1000
SUMMARY_SAMPLE_HZ = 20.0
ROOM_WALL_HEIGHT = 0.8
ROOM_WALL_THICKNESS = 0.05
POINT_OBSTACLE_VISUAL_RADIUS = 0.08
TIDYBOT_MODEL_DIR = Path(__file__).resolve().parent / "models" / "stanford_tidybot"
TIDYBOT_BASE_XML = TIDYBOT_MODEL_DIR / "base.xml"
TIDYBOT_ASSET_DIR = TIDYBOT_MODEL_DIR / "assets"
OBSTACLE_MODEL_DIR = Path(__file__).resolve().parent / "models" / "obstacles"
OBSTACLE_ASSET_DIR = OBSTACLE_MODEL_DIR / "assets"
TIDYBOT_SOURCE_REVISION = "e83361b9c15a790e2e7eff761fa5f22b7f579e3b"
TIDYBOT_BOUND_MARGIN = 0.0
OBSTACLE_FOOTPRINT_MARGIN = 0.98
OBSTACLE_ASSET_CATALOG = {
    "backpack": {
        "mesh": "backpack.stl",
        "bound_radius": math.hypot(0.164223, 0.143265),
        "material": "backpack_red",
    },
    "cardboard_box": {
        "mesh": "cardboard_box.stl",
        "bound_radius": math.hypot(0.25, 0.20),
        "material": "cardboard",
    },
    "office_chair": {
        "mesh": "office_chair.stl",
        "bound_radius": 0.50,
        "material": "chair_black",
    },
    "table": {
        "mesh": None,
        "bound_radius": math.hypot(0.75, 0.40),
        "material": "table_wood",
    },
}


def load_bundle(path: str | Path) -> dict[str, Any]:
    """Load and validate a JSON experiment bundle exported by RiskPlanning."""
    with Path(path).open(encoding="utf-8") as handle:
        bundle = json.load(handle)
    _validate_bundle(bundle)
    return bundle


def build_mjcf(
    bundle: Mapping[str, Any],
    *,
    offscreen_width: int | None = None,
    offscreen_height: int | None = None,
    screenshot_camera_mode: str | None = None,
    screenshot_camera_height_scale: float = 1.8,
    screenshot_camera_x_offset_scale: float = 0.0,
    screenshot_camera_y_offset_scale: float = 0.0,
) -> str:
    """Build MJCF with TidyBot, fixed geometry, and resettable uncertain bodies."""
    _validate_bundle(bundle)
    rollout = _rollout_config(bundle)

    root = ET.Element("mujoco", model=_model_name(bundle["name"]))
    ET.SubElement(root, "compiler", angle="radian", coordinate="local", meshdir="assets")
    ET.SubElement(
        root,
        "option",
        timestep=_number(rollout["physics_timestep"]),
        gravity="0 0 0",
        integrator="implicitfast",
    )
    ET.SubElement(root, "size", nconmax="400", njmax="200")
    _add_offscreen_visual(root, offscreen_width, offscreen_height)
    _add_defaults(root)
    _add_mujoco_assets(root, bundle)

    worldbody = ET.SubElement(root, "worldbody")
    _add_workspace_visual(worldbody, bundle["workspace"])
    _add_workspace_walls(worldbody, bundle["workspace"])
    _add_overview_camera(worldbody, bundle["workspace"])
    if screenshot_camera_mode is not None:
        _add_screenshot_camera(
            worldbody,
            bundle["workspace"],
            screenshot_camera_mode,
            screenshot_camera_height_scale,
            screenshot_camera_x_offset_scale,
            screenshot_camera_y_offset_scale,
        )
    _add_goal_marker(worldbody, bundle["goal"])

    for index, obstacle in enumerate(bundle["deterministic_obstacles"]):
        if _uses_realistic_asset(bundle, "deterministic", obstacle):
            _add_realistic_obstacle_body(worldbody, "deterministic", index, obstacle, bundle)
        else:
            _add_static_obstacle_geom(worldbody, f"deterministic_{index}", obstacle)

    for index, obstacle in enumerate(bundle["uncertain_obstacles"]):
        if _uses_realistic_asset(bundle, "uncertain", obstacle):
            _add_realistic_obstacle_body(worldbody, "uncertain", index, obstacle, bundle, mocap=True)
        else:
            _add_uncertain_obstacle_body(worldbody, index, obstacle)

    _add_tidybot_base(worldbody, bundle["start"], rollout["initial_yaw"])
    _add_tidybot_actuators(root)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def build_model(
    bundle: Mapping[str, Any],
    *,
    offscreen_width: int | None = None,
    offscreen_height: int | None = None,
    screenshot_camera_mode: str | None = None,
    screenshot_camera_height_scale: float = 1.8,
    screenshot_camera_x_offset_scale: float = 0.0,
    screenshot_camera_y_offset_scale: float = 0.0,
) -> Any:
    """Compile the generated model with the native ``mujoco`` Python bindings."""
    mujoco = _native_mujoco()
    return getattr(mujoco, "MjModel").from_xml_string(
        build_mjcf(
            bundle,
            offscreen_width=offscreen_width,
            offscreen_height=offscreen_height,
            screenshot_camera_mode=screenshot_camera_mode,
            screenshot_camera_height_scale=screenshot_camera_height_scale,
            screenshot_camera_x_offset_scale=screenshot_camera_x_offset_scale,
            screenshot_camera_y_offset_scale=screenshot_camera_y_offset_scale,
        ),
        _mujoco_assets(),
    )


def reset_h3_environment(model: Any, data: Any, bundle: Mapping[str, Any], realization_index: int) -> Any:
    """Reset one ``MjData`` to a Julia-sampled, static H3 obstacle realization."""
    _validate_bundle(bundle)
    realizations = bundle["h3"]["realizations"]
    if not 0 <= realization_index < len(realizations):
        raise IndexError(f"H3 realization index {realization_index} is out of range.")

    mujoco = _native_mujoco()
    realization = realizations[realization_index]
    centers = realization["uncertain_centers"]
    if len(centers) != len(bundle["uncertain_obstacles"]):
        raise ValueError("H3 realization does not provide one center per uncertain obstacle.")

    _reset_tidybot_pose(mujoco, model, data, bundle)
    for index, center in enumerate(centers):
        center_x, center_y = _xy(center, f"h3.realizations[{realization_index}].uncertain_centers[{index}]")
        body_id = _body_id(mujoco, model, f"uncertain_{index}_body")
        mocap_id = model.body_mocapid[body_id]
        if mocap_id < 0:
            raise RuntimeError(f"uncertain_{index}_body is not a MuJoCo mocap body.")
        obstacle = bundle["uncertain_obstacles"][index]
        if _uses_realistic_asset(bundle, "uncertain", obstacle):
            yaw = _obstacle_yaw(bundle, "uncertain", index, realization_index)
            data.mocap_pos[mocap_id] = (center_x, center_y, 0.0)
            data.mocap_quat[mocap_id] = _yaw_quaternion(yaw)
        else:
            data.mocap_pos[mocap_id] = (center_x, center_y, OBSTACLE_HEIGHT / 2)
            data.mocap_quat[mocap_id] = (1.0, 0.0, 0.0, 0.0)

    getattr(mujoco, "mj_forward")(model, data)
    return data


def instantiate_h3_environments(model: Any, bundle: Mapping[str, Any]) -> list[Any]:
    """Create one independent ``MjData`` state per Julia-sampled H3 world."""
    _validate_bundle(bundle)
    mujoco = _native_mujoco()
    data_type = getattr(mujoco, "MjData")
    return [reset_h3_environment(model, data_type(model), bundle, index) for index in range(len(bundle["h3"]["realizations"]))]


def evaluate_bundle(bundle: Mapping[str, Any], *, workers: int = 1) -> dict[str, Any]:
    """Execute every H3 realization and summarize the rollout results.

    ``workers=1`` keeps the direct Python API serial.  A value of ``0`` selects
    an automatic process count, while values greater than one use independent
    worker processes with one MuJoCo model and ``MjData`` state per worker.
    """
    wall_start = time.perf_counter()
    _validate_bundle(bundle)
    effective_workers = _resolve_worker_count(workers, max(1, len(bundle["h3"]["realizations"])))
    model = build_model(bundle)
    _validate_tidybot_model(model)
    mujoco = _native_mujoco()
    data_type = getattr(mujoco, "MjData")
    realizations = bundle["h3"]["realizations"]
    footprint = measure_tidybot_bound_radius(model)

    if realizations:
        realization_indices: Sequence[int] = range(len(realizations))
        if effective_workers > 1:
            context = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=effective_workers,
                mp_context=context,
                initializer=_initialize_rollout_worker,
                initargs=(bundle,),
            ) as executor:
                rollout_summaries = list(executor.map(_run_rollout_worker, realization_indices))
        else:
            rollout_summaries = [
                _run_rollout_for_index(mujoco, model, data_type, bundle, realization_index)
                for realization_index in realization_indices
            ]
    else:
        rollout_summaries = [_run_rollout_for_index(mujoco, model, data_type, bundle, None)]

    summary = _summarize_rollouts(bundle, rollout_summaries, footprint)
    wall_time = time.perf_counter() - wall_start
    simulated_time = sum(float(rollout["simulation_time"]) for rollout in rollout_summaries)
    physics_steps = sum(int(rollout["physics_steps"]) for rollout in rollout_summaries)
    summary.update(
        wall_time_seconds=wall_time,
        simulated_time_seconds=simulated_time,
        realtime_factor=simulated_time / wall_time if wall_time else math.inf,
        physics_steps_per_second=physics_steps / wall_time if wall_time else math.inf,
        worker_count=effective_workers,
        parallel_backend="process" if effective_workers > 1 else "serial",
    )
    return summary


def _resolve_worker_count(requested_workers: int, rollout_count: int) -> int:
    """Resolve and validate the requested process count for one bundle."""
    if isinstance(requested_workers, bool) or not isinstance(requested_workers, int):
        raise ValueError("workers must be an integer greater than or equal to zero.")
    if requested_workers < 0:
        raise ValueError("workers must be an integer greater than or equal to zero.")
    if rollout_count <= 0:
        return 1
    available = os.cpu_count() or 1
    requested = available if requested_workers == 0 else requested_workers
    return max(1, min(requested, rollout_count))


def _run_rollout_for_index(
    mujoco: Any,
    model: Any,
    data_type: Any,
    bundle: Mapping[str, Any],
    realization_index: int | None,
) -> dict[str, Any]:
    """Create isolated state and execute one rollout in the current process."""
    data = data_type(model)
    if realization_index is None:
        _reset_tidybot_pose(mujoco, model, data, bundle)
    else:
        reset_h3_environment(model, data, bundle, realization_index)
    return _run_tidybot_rollout(mujoco, model, data, bundle, realization_index)


_WORKER_MUJOCO: Any | None = None
_WORKER_MODEL: Any | None = None
_WORKER_BUNDLE: Mapping[str, Any] | None = None


def _initialize_rollout_worker(bundle: Mapping[str, Any]) -> None:
    """Compile one independent MuJoCo model for a process-pool worker."""
    global _WORKER_MUJOCO, _WORKER_MODEL, _WORKER_BUNDLE
    _WORKER_BUNDLE = bundle
    _WORKER_MUJOCO = _native_mujoco()
    _WORKER_MODEL = build_model(bundle)
    _validate_tidybot_model(_WORKER_MODEL)


def _run_rollout_worker(realization_index: int) -> dict[str, Any]:
    """Process-pool entrypoint for one indexed H3 realization."""
    if _WORKER_MUJOCO is None or _WORKER_MODEL is None or _WORKER_BUNDLE is None:
        raise RuntimeError("MuJoCo rollout worker was not initialized.")
    data_type = getattr(_WORKER_MUJOCO, "MjData")
    return _run_rollout_for_index(
        _WORKER_MUJOCO,
        _WORKER_MODEL,
        data_type,
        _WORKER_BUNDLE,
        realization_index,
    )


def measure_tidybot_bound_radius(model: Any | None = None) -> dict[str, float]:
    """Return the conservative planar collision-mesh radius of the TidyBot base."""
    mujoco = _native_mujoco()
    if model is None:
        bundle = _minimal_tidybot_bundle()
        model = getattr(mujoco, "MjModel").from_xml_string(build_mjcf(bundle), _mujoco_assets())
    compiled_model = model
    assert compiled_model is not None

    base_body_id = _body_id(mujoco, compiled_model, "base_link")
    max_radius = 0.0
    for geom_id in range(compiled_model.ngeom):
        if int(compiled_model.geom_bodyid[geom_id]) != base_body_id:
            continue
        if int(compiled_model.geom_contype[geom_id]) == 0 and int(compiled_model.geom_conaffinity[geom_id]) == 0:
            continue
        geom_type = int(compiled_model.geom_type[geom_id])
        if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh_id = int(compiled_model.geom_dataid[geom_id])
            vertex_start = int(compiled_model.mesh_vertadr[mesh_id])
            vertex_count = int(compiled_model.mesh_vertnum[mesh_id])
            for vertex in compiled_model.mesh_vert[vertex_start : vertex_start + vertex_count]:
                max_radius = max(max_radius, math.hypot(float(vertex[0]), float(vertex[1])))
        else:
            size = compiled_model.geom_size[geom_id]
            max_radius = max(max_radius, float(max(size[0], size[1])))
    return {
        "collision_radius": max_radius,
        "planner_bound_radius": max_radius + TIDYBOT_BOUND_MARGIN,
        "margin": TIDYBOT_BOUND_MARGIN,
    }


def _run_tidybot_rollout(
    mujoco: Any,
    model: Any,
    data: Any,
    bundle: Mapping[str, Any],
    realization_index: int | None,
) -> dict[str, Any]:
    rollout = _rollout_config(bundle)
    path = [_xy(point, f"robot_centerline[{index}]") for index, point in enumerate(bundle["robot_centerline"])]
    if not path:
        raise ValueError("robot_centerline must contain at least one waypoint.")

    physics_dt = rollout["physics_timestep"]
    control_dt = rollout["control_timestep"]
    steps_per_control = max(1, int(round(control_dt / physics_dt)))
    max_time = rollout["max_simulation_time"]
    max_steps = max(1, int(math.ceil(max_time / physics_dt)))
    goal_x, goal_y = _xy(bundle["goal"]["center"], "goal.center")
    goal_tolerance = max(_positive(bundle["goal"]["radius"], "goal.radius"), rollout["goal_tolerance"])

    x_actuator = _actuator_id(model, "joint_x")
    y_actuator = _actuator_id(model, "joint_y")
    yaw_actuator = _actuator_id(model, "joint_th")
    x_joint = _joint_qposadr(mujoco, model, "joint_x")
    y_joint = _joint_qposadr(mujoco, model, "joint_y")
    yaw_joint = _joint_qposadr(mujoco, model, "joint_th")
    x_dof = _joint_dofadr(mujoco, model, "joint_x")
    y_dof = _joint_dofadr(mujoco, model, "joint_y")
    yaw_dof = _joint_dofadr(mujoco, model, "joint_th")

    profile = ArcLengthProfile(path, rollout["max_speed"], rollout["max_acceleration"])
    tracking_errors = []
    path_deviation_errors = []
    executed_path_length = 0.0
    previous_position = (float(data.qpos[x_joint]), float(data.qpos[y_joint]))
    first_contact: dict[str, Any] | None = None
    status = "timeout"
    last_reference = path[0]
    last_yaw_reference = rollout["initial_yaw"]
    max_tracking_error = 0.0
    simulation_time = 0.0
    samples = []
    control_updates = 0
    sample_steps = max(1, int(round((1.0 / SUMMARY_SAMPLE_HZ) / physics_dt)))
    rollout_wall_start = time.perf_counter()
    step = -1

    for step in range(max_steps + 1):
        if step % steps_per_control == 0:
            reference = profile.reference_at(step * physics_dt)
            last_reference = reference
            data.ctrl[x_actuator] = reference[0]
            data.ctrl[y_actuator] = reference[1]
            if rollout["heading_mode"] == "path_tangent":
                last_yaw_reference = profile.heading_at(step * physics_dt, rollout["heading_lookahead"], last_yaw_reference)
            else:
                last_yaw_reference = rollout["initial_yaw"]
            data.ctrl[yaw_actuator] = last_yaw_reference
            control_updates += 1

        mujoco.mj_step(model, data)
        actual_position = (float(data.qpos[x_joint]), float(data.qpos[y_joint]))
        actual_yaw = float(data.qpos[yaw_joint])
        executed_path_length += math.hypot(actual_position[0] - previous_position[0], actual_position[1] - previous_position[1])
        previous_position = actual_position

        contacts = _classify_robot_contacts(mujoco, model, data)
        tracking_error = math.hypot(actual_position[0] - last_reference[0], actual_position[1] - last_reference[1])
        tracking_errors.append(tracking_error)
        max_tracking_error = max(max_tracking_error, tracking_error)
        simulation_time = float(data.time)

        if step % sample_steps == 0:
            path_deviation_error = _distance_to_polyline(actual_position, path)
            path_deviation_errors.append(path_deviation_error)
            samples.append(
                {
                    "time": simulation_time,
                    "reference": [last_reference[0], last_reference[1]],
                    "reference_yaw": last_yaw_reference,
                    "position": [actual_position[0], actual_position[1]],
                    "yaw": actual_yaw,
                    "velocity": [float(data.qvel[x_dof]), float(data.qvel[y_dof]), float(data.qvel[yaw_dof])],
                    "tracking_error": tracking_error,
                    "path_deviation_error": path_deviation_error,
                }
            )

        if contacts["uncertain"] or contacts["deterministic"] or contacts["boundary"]:
            if contacts["uncertain"]:
                status = "collided_uncertain"
            elif contacts["boundary"]:
                status = "collided_boundary"
            else:
                status = "collided_deterministic"
            first_contact = {
                "time": simulation_time,
                "step": step,
                "uncertain": contacts["uncertain"],
                "deterministic": contacts["deterministic"],
                "boundary": contacts["boundary"],
                "details": contacts["details"],
            }
            if contacts["details"]:
                first_contact.update(contacts["details"][0])
            break

        final_goal_error = math.hypot(actual_position[0] - goal_x, actual_position[1] - goal_y)
        if profile.is_finished(simulation_time) and final_goal_error <= goal_tolerance:
            status = "reached_goal"
            break

        if max_tracking_error > rollout["max_tracking_error"]:
            status = "tracking_failed"
            break

    final_position = (float(data.qpos[x_joint]), float(data.qpos[y_joint]))
    final_goal_error = math.hypot(final_position[0] - goal_x, final_position[1] - goal_y)
    rollout_wall_time = time.perf_counter() - rollout_wall_start
    return {
        "realization_index": realization_index,
        "status": status,
        "collided_uncertain": status == "collided_uncertain",
        "collided_deterministic": status == "collided_deterministic",
        "collided_boundary": status == "collided_boundary",
        "timeout": status == "timeout",
        "tracking_failed": status == "tracking_failed",
        "simulation_time": simulation_time,
        "wall_time_seconds": rollout_wall_time,
        "realtime_factor": simulation_time / rollout_wall_time if rollout_wall_time else math.inf,
        "physics_steps": step + 1,
        "control_updates": control_updates,
        "final_position": [final_position[0], final_position[1]],
        "final_goal_error": final_goal_error,
        "mean_tracking_error": sum(tracking_errors) / len(tracking_errors),
        "max_tracking_error": max_tracking_error,
        "mean_path_deviation_error": sum(path_deviation_errors) / len(path_deviation_errors),
        "max_path_deviation_error": max(path_deviation_errors),
        "executed_path_length": executed_path_length,
        "reference_path_length": profile.total_length,
        "first_contact": first_contact,
        "samples": samples,
    }


def _summarize_rollouts(
    bundle: Mapping[str, Any],
    rollouts: Sequence[Mapping[str, Any]],
    footprint: Mapping[str, float],
) -> dict[str, Any]:
    count = len(rollouts)
    collided_uncertain = sum(1 for rollout in rollouts if rollout["collided_uncertain"])
    collided_deterministic = sum(1 for rollout in rollouts if rollout["collided_deterministic"])
    collided_boundary = sum(1 for rollout in rollouts if rollout["collided_boundary"])
    timeouts = sum(1 for rollout in rollouts if rollout["timeout"])
    tracking_failures = sum(1 for rollout in rollouts if rollout["tracking_failed"])
    reached_goal = sum(1 for rollout in rollouts if rollout["status"] == "reached_goal")
    return {
        "schema_version": bundle["schema_version"],
        "name": bundle["name"],
        "robot_model": _rollout_config(bundle)["robot_model"],
        "obstacle_asset_mode": _rollout_config(bundle)["obstacle_asset_mode"],
        "heading_mode": _rollout_config(bundle)["heading_mode"],
        "heading_lookahead": _rollout_config(bundle)["heading_lookahead"],
        "robot_footprint": dict(footprint),
        "rollout_count": count,
        "uncertain_collision_count": collided_uncertain,
        "uncertain_collision_rate": collided_uncertain / count if count else 0.0,
        "deterministic_collision_count": collided_deterministic,
        "deterministic_collision_rate": collided_deterministic / count if count else 0.0,
        "boundary_collision_count": collided_boundary,
        "boundary_collision_rate": collided_boundary / count if count else 0.0,
        "timeout_count": timeouts,
        "tracking_failure_count": tracking_failures,
        "reached_goal_count": reached_goal,
        "mean_tracking_error": _mean(rollout["mean_tracking_error"] for rollout in rollouts),
        "max_tracking_error": max((rollout["max_tracking_error"] for rollout in rollouts), default=0.0),
        "mean_path_deviation_error": _mean(rollout["mean_path_deviation_error"] for rollout in rollouts),
        "max_path_deviation_error": max((rollout["max_path_deviation_error"] for rollout in rollouts), default=0.0),
        "mean_executed_path_length": _mean(rollout["executed_path_length"] for rollout in rollouts),
        "rollouts": list(rollouts),
    }


class ArcLengthProfile:
    def __init__(self, path: Sequence[tuple[float, float]], max_speed: float, max_acceleration: float):
        self.path = list(path)
        self.max_speed = max_speed
        self.max_acceleration = max_acceleration
        self.cumulative_lengths = _cumulative_path_lengths(path)
        self.total_length = self.cumulative_lengths[-1]
        self.accel_time = max_speed / max_acceleration
        self.accel_distance = 0.5 * max_acceleration * self.accel_time * self.accel_time
        if self.total_length < 2.0 * self.accel_distance:
            self.peak_speed = math.sqrt(self.total_length * max_acceleration)
            self.accel_time = self.peak_speed / max_acceleration
            self.cruise_time = 0.0
        else:
            self.peak_speed = max_speed
            self.cruise_time = (self.total_length - 2.0 * self.accel_distance) / max_speed
        self.total_time = 2.0 * self.accel_time + self.cruise_time

    def reference_at(self, t: float) -> tuple[float, float]:
        return _interpolate_path_at_length(self.path, self.cumulative_lengths, self.distance_at(t))

    def heading_at(
        self,
        t: float,
        lookahead: float,
        previous_heading: float,
        sample_count: int = DEFAULT_HEADING_SAMPLE_COUNT,
    ) -> float:
        distance = self.distance_at(t)
        heading = self.mean_heading_at_distance(distance, lookahead, previous_heading, sample_count)
        return _unwrap_angle(heading, previous_heading)

    def mean_heading_at_distance(
        self,
        distance: float,
        lookahead: float,
        fallback_heading: float,
        sample_count: int = DEFAULT_HEADING_SAMPLE_COUNT,
    ) -> float:
        if self.total_length == 0.0:
            return fallback_heading
        sample_count = max(1, sample_count)
        tangent_window = lookahead / sample_count
        sin_sum = 0.0
        cos_sum = 0.0
        valid_count = 0
        for index in range(sample_count):
            uniform_alpha = 0.0 if sample_count == 1 else index / (sample_count - 1)
            alpha = uniform_alpha * uniform_alpha
            sample_distance = distance + alpha * lookahead
            heading = self.heading_at_distance(sample_distance, tangent_window, fallback_heading)
            if heading is None:
                continue
            sin_sum += math.sin(heading)
            cos_sum += math.cos(heading)
            valid_count += 1
        if valid_count == 0 or math.hypot(sin_sum, cos_sum) <= 1e-9:
            return fallback_heading
        return math.atan2(sin_sum, cos_sum)

    def heading_at_distance(self, distance: float, tangent_window: float, fallback_heading: float) -> float | None:
        if self.total_length == 0.0:
            return fallback_heading
        start_distance = _clamp(distance, 0.0, self.total_length)
        end_distance = _clamp(start_distance + tangent_window, 0.0, self.total_length)
        start = _interpolate_path_at_length(self.path, self.cumulative_lengths, start_distance)
        end = _interpolate_path_at_length(self.path, self.cumulative_lengths, end_distance)
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        if math.hypot(dx, dy) <= 1e-9:
            start_distance = _clamp(distance - tangent_window, 0.0, self.total_length)
            end_distance = _clamp(distance, 0.0, self.total_length)
            start = _interpolate_path_at_length(self.path, self.cumulative_lengths, start_distance)
            end = _interpolate_path_at_length(self.path, self.cumulative_lengths, end_distance)
            dx = end[0] - start[0]
            dy = end[1] - start[1]
        if math.hypot(dx, dy) <= 1e-9:
            return None
        return math.atan2(dy, dx)

    def distance_at(self, t: float) -> float:
        if self.total_length == 0.0:
            return 0.0
        if t <= self.accel_time:
            return min(self.total_length, 0.5 * self.max_acceleration * t * t)
        if t <= self.accel_time + self.cruise_time:
            return min(self.total_length, 0.5 * self.max_acceleration * self.accel_time**2 + self.peak_speed * (t - self.accel_time))
        t_decel = min(t - self.accel_time - self.cruise_time, self.accel_time)
        remaining = 0.5 * self.max_acceleration * max(self.accel_time - t_decel, 0.0) ** 2
        return min(self.total_length, max(0.0, self.total_length - remaining))

    def is_finished(self, t: float) -> bool:
        return t >= self.total_time


def _validate_bundle(bundle: Mapping[str, Any]) -> None:
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported bundle schema {bundle.get('schema_version')!r}; expected {SCHEMA_VERSION}.")
    if bundle.get("dimension") != 2:
        raise ValueError("The TidyBot MuJoCo runner supports planar 2D bundles only.")

    required = (
        "name",
        "workspace",
        "robot",
        "start",
        "goal",
        "deterministic_obstacles",
        "uncertain_obstacles",
        "uncertainty_dist_type",
        "robot_centerline",
        "rollout",
        "h3",
    )
    missing = [key for key in required if key not in bundle]
    if missing:
        raise ValueError(f"Bundle is missing required fields: {', '.join(missing)}.")

    _xy(bundle["workspace"]["lo"], "workspace.lo")
    _xy(bundle["workspace"]["hi"], "workspace.hi")
    _xy(bundle["start"], "start")
    _xy(bundle["goal"]["center"], "goal.center")
    _positive(bundle["robot"]["radius"], "robot.radius")
    rollout = _rollout_config(bundle)
    for field in ("physics_timestep", "control_timestep", "max_speed", "max_acceleration", "goal_tolerance", "max_tracking_error"):
        _positive(rollout[field], f"rollout.{field}")
    if rollout["control_timestep"] < rollout["physics_timestep"]:
        raise ValueError("rollout.control_timestep must be greater than or equal to rollout.physics_timestep.")
    if rollout["robot_model"] != "stanford_tidybot_base":
        raise ValueError("Only robot_model='stanford_tidybot_base' is supported.")
    if rollout["obstacle_asset_mode"] not in ("primitive", "realistic"):
        raise ValueError("rollout.obstacle_asset_mode must be either 'primitive' or 'realistic'.")
    if rollout["heading_mode"] not in ("fixed", "path_tangent"):
        raise ValueError("rollout.heading_mode must be either 'fixed' or 'path_tangent'.")
    _positive(rollout["heading_lookahead"], "rollout.heading_lookahead")
    if bundle["h3"].get("sampling_owner") != "julia":
        raise ValueError("H3 realizations must be sampled by Julia.")
    realizations = bundle["h3"].get("realizations")
    if not isinstance(realizations, list):
        raise ValueError("h3.realizations must be a list.")
    if bundle["rollout"].get("seed") is not None and len(realizations) != bundle["rollout"]["count"]:
        raise ValueError("A seeded bundle must contain one H3 realization per requested rollout.")
    if not bundle["robot_centerline"]:
        raise ValueError("robot_centerline must contain at least one waypoint.")


def _rollout_config(bundle: Mapping[str, Any]) -> dict[str, Any]:
    rollout = bundle["rollout"]
    return {
        "count": int(rollout["count"]),
        "physics_timestep": float(rollout.get("physics_timestep", DEFAULT_PHYSICS_TIMESTEP)),
        "control_timestep": float(rollout.get("control_timestep", DEFAULT_CONTROL_TIMESTEP)),
        "max_speed": float(rollout.get("max_speed", DEFAULT_MAX_SPEED)),
        "max_acceleration": float(rollout.get("max_acceleration", DEFAULT_MAX_ACCELERATION)),
        "goal_tolerance": float(rollout.get("goal_tolerance", DEFAULT_GOAL_TOLERANCE)),
        "max_tracking_error": float(rollout.get("max_tracking_error", DEFAULT_MAX_TRACKING_ERROR)),
        "max_simulation_time": float(rollout["max_simulation_time"]),
        "initial_yaw": float(rollout.get("initial_yaw", DEFAULT_INITIAL_YAW)),
        "heading_mode": str(rollout.get("heading_mode", DEFAULT_HEADING_MODE)),
        "heading_lookahead": float(rollout.get("heading_lookahead", DEFAULT_HEADING_LOOKAHEAD)),
        "robot_model": str(rollout.get("robot_model", "stanford_tidybot_base")),
        "obstacle_asset_mode": str(rollout.get("obstacle_asset_mode", "primitive")),
        "seed": rollout.get("seed"),
    }


def _add_defaults(root: ET.Element) -> None:
    default = ET.SubElement(root, "default")
    visual = ET.SubElement(default, "default", {"class": "visual"})
    ET.SubElement(visual, "geom", type="mesh", contype="0", conaffinity="0", group="2")
    collision = ET.SubElement(default, "default", {"class": "collision"})
    ET.SubElement(collision, "geom", type="mesh", group="3")


def _add_offscreen_visual(root: ET.Element, width: int | None, height: int | None) -> None:
    if width is None and height is None:
        return
    if width is None or height is None:
        raise ValueError("offscreen_width and offscreen_height must be provided together.")
    if width <= 0 or height <= 0:
        raise ValueError("offscreen_width and offscreen_height must be positive.")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(width), offheight=str(height))


def _add_mujoco_assets(root: ET.Element, bundle: Mapping[str, Any]) -> None:
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", name="black", rgba="0.11372549 0.11372549 0.10196078 1")
    ET.SubElement(asset, "material", name="gray", rgba="0.62745098 0.65098039 0.64705882 1")
    ET.SubElement(asset, "material", name="dark_gray", rgba="0.35294118 0.37647059 0.37254902 1")
    ET.SubElement(asset, "material", name="backpack_red", rgba="0.55 0.04 0.04 1")
    ET.SubElement(asset, "material", name="cardboard", rgba="0.55 0.34 0.16 1")
    ET.SubElement(asset, "material", name="chair_black", rgba="0.08 0.08 0.09 1")
    ET.SubElement(asset, "material", name="table_wood", rgba="0.42 0.24 0.10 1")
    for mesh_name in ("bumper", "bottom_plate", "body", "top_plate", "arm_plate"):
        ET.SubElement(asset, "mesh", name=mesh_name, file=f"base/{mesh_name}.stl")
    for kind, index, obstacle in _realistic_obstacles(bundle):
        assignment = _realistic_asset_assignment(obstacle, _realistic_variant_index(bundle, kind, index))
        mesh_file = assignment["asset"]["mesh"]
        if mesh_file is None:
            continue
        scale = assignment["scale"]
        ET.SubElement(
            asset,
            "mesh",
            name=_realistic_mesh_name(kind, index),
            file=f"obstacles/{mesh_file}",
            scale=_vector((scale, scale, scale)),
        )


def _add_tidybot_base(worldbody: ET.Element, start: Sequence[float], yaw: float) -> None:
    start_x, start_y = _xy(start, "start")
    base = ET.SubElement(worldbody, "body", name="base_link")
    ET.SubElement(base, "inertial", pos="0 0 0.035", mass="60", diaginertia="0.001 0.001 0.001")
    ET.SubElement(base, "joint", name="joint_x", type="slide", axis="1 0 0")
    ET.SubElement(base, "joint", name="joint_y", type="slide", axis="0 1 0")
    ET.SubElement(base, "joint", name="joint_th")
    for mesh_name, material in (
        ("bumper", "black"),
        ("bottom_plate", "dark_gray"),
        ("body", "gray"),
        ("top_plate", "dark_gray"),
        ("arm_plate", "gray"),
    ):
        ET.SubElement(base, "geom", {"class": "visual", "mesh": mesh_name, "material": material})
    for mesh_name in ("bumper", "bottom_plate", "body", "top_plate", "arm_plate"):
        ET.SubElement(base, "geom", {"class": "collision", "mesh": mesh_name})
    # qpos is initialized after model compilation; keyframes keep XML compile-time independent of qpos ordering.
    ET.SubElement(worldbody, "site", name="initial_pose_hint", pos=_vector((start_x, start_y, yaw)), size="0.001", rgba="0 0 0 0")


def _add_tidybot_actuators(root: ET.Element) -> None:
    actuator = ET.SubElement(root, "actuator")
    ET.SubElement(actuator, "position", name="joint_x", joint="joint_x", kp="1000000", kv="50000")
    ET.SubElement(actuator, "position", name="joint_y", joint="joint_y", kp="1000000", kv="50000")
    ET.SubElement(actuator, "position", name="joint_th", joint="joint_th", kp="50000", kv="1000")


def _add_workspace_visual(worldbody: ET.Element, workspace: Mapping[str, Any]) -> None:
    lo_x, lo_y = _xy(workspace["lo"], "workspace.lo")
    hi_x, hi_y = _xy(workspace["hi"], "workspace.hi")
    if not lo_x < hi_x or not lo_y < hi_y:
        raise ValueError("Workspace bounds must have strictly increasing coordinates.")
    size = max(hi_x - lo_x, hi_y - lo_y)
    ET.SubElement(
        worldbody,
        "geom",
        name="workspace_floor",
        type="plane",
        size=_vector((size, size, 0.01)),
        pos=_vector(((lo_x + hi_x) / 2, (lo_y + hi_y) / 2, -0.001)),
        contype="0",
        conaffinity="0",
        rgba="0.92 0.92 0.9 1",
    )
    ET.SubElement(worldbody, "light", name="overhead_light", pos=_vector(((lo_x + hi_x) / 2, (lo_y + hi_y) / 2, 4.0)))


def _add_workspace_walls(worldbody: ET.Element, workspace: Mapping[str, Any]) -> None:
    lo_x, lo_y = _xy(workspace["lo"], "workspace.lo")
    hi_x, hi_y = _xy(workspace["hi"], "workspace.hi")
    half_height = ROOM_WALL_HEIGHT / 2
    half_thickness = ROOM_WALL_THICKNESS / 2
    center_x = (lo_x + hi_x) / 2
    center_y = (lo_y + hi_y) / 2
    half_width = (hi_x - lo_x) / 2
    half_depth = (hi_y - lo_y) / 2
    physical_walls = bool(workspace.get("physical_walls", False))
    walls = (
        ("workspace_wall_left", (lo_x - half_thickness, center_y, half_height), (half_thickness, half_depth, half_height)),
        ("workspace_wall_right", (hi_x + half_thickness, center_y, half_height), (half_thickness, half_depth, half_height)),
        ("workspace_wall_bottom", (center_x, lo_y - half_thickness, half_height), (half_width, half_thickness, half_height)),
        ("workspace_wall_top", (center_x, hi_y + half_thickness, half_height), (half_width, half_thickness, half_height)),
    )
    for name, position, size in walls:
        attributes = {
            "name": name,
            "type": "box",
            "pos": _vector(position),
            "size": _vector(size),
            "rgba": "0.12 0.12 0.14 1",
        }
        if not physical_walls:
            attributes.update(contype="0", conaffinity="0")
        ET.SubElement(worldbody, "geom", attributes)


def _add_overview_camera(worldbody: ET.Element, workspace: Mapping[str, Any]) -> None:
    lo_x, lo_y = _xy(workspace["lo"], "workspace.lo")
    hi_x, hi_y = _xy(workspace["hi"], "workspace.hi")
    center_x = (lo_x + hi_x) / 2
    center_y = (lo_y + hi_y) / 2
    span = max(hi_x - lo_x, hi_y - lo_y)
    height = max(6.0, 1.25 * span)
    ET.SubElement(
        worldbody,
        "camera",
        name="overview",
        pos=_vector((center_x, center_y - 0.35 * span, height)),
        xyaxes="1 0 0 0 0.7 0.7",
    )


def _add_screenshot_camera(
    worldbody: ET.Element,
    workspace: Mapping[str, Any],
    mode: str,
    height_scale: float,
    x_offset_scale: float,
    y_offset_scale: float,
) -> None:
    lo_x, lo_y = _xy(workspace["lo"], "workspace.lo")
    hi_x, hi_y = _xy(workspace["hi"], "workspace.hi")
    center_x = (lo_x + hi_x) / 2
    center_y = (lo_y + hi_y) / 2
    span = max(hi_x - lo_x, hi_y - lo_y)
    height = max(1.0, height_scale * span)
    mode = mode.lower()
    if mode == "topdown":
        pos = (center_x + x_offset_scale * span, center_y + y_offset_scale * span, height)
        xyaxes = "1 0 0 0 1 0"
    elif mode in ("angled", "overview"):
        pos = (center_x + x_offset_scale * span, center_y + (y_offset_scale - 0.5) * span, height)
        xyaxes = "1 0 0 0 0.55 0.85"
    else:
        raise ValueError("screenshot camera mode must be 'angled', 'topdown', or 'overview'.")
    ET.SubElement(worldbody, "camera", name="screenshot", pos=_vector(pos), xyaxes=xyaxes)


def _add_goal_marker(worldbody: ET.Element, goal: Mapping[str, Any]) -> None:
    center_x, center_y = _xy(goal["center"], "goal.center")
    radius = _positive(goal["radius"], "goal.radius")
    ET.SubElement(
        worldbody,
        "geom",
        name="goal_marker",
        type="cylinder",
        size=_vector((radius, GOAL_MARKER_HEIGHT)),
        pos=_vector((center_x, center_y, GOAL_MARKER_HEIGHT)),
        contype="0",
        conaffinity="0",
        rgba="0.2 0.8 0.2 0.35",
    )


def _obstacle_bound_radius(obstacle: Mapping[str, Any]) -> float:
    shape = obstacle.get("shape")
    if shape == "disk":
        return _nonnegative(obstacle["radius"], "obstacle.radius")
    if shape == "box":
        if "bound_radius" in obstacle:
            return _nonnegative(obstacle["bound_radius"], "obstacle.bound_radius")
        if "lo" in obstacle:
            lo_x, lo_y = _xy(obstacle["lo"], "obstacle.lo")
            hi_x, hi_y = _xy(obstacle["hi"], "obstacle.hi")
            return math.hypot((hi_x - lo_x) / 2, (hi_y - lo_y) / 2)
        size_x, size_y = _xy(obstacle["size"], "obstacle.size")
        return math.hypot(size_x / 2, size_y / 2)
    raise ValueError(f"Unsupported obstacle shape {shape!r}.")


def _realistic_variant_index(bundle: Mapping[str, Any], kind: str, index: int) -> int:
    seed = _rollout_config(bundle)["seed"]
    base_seed = 0 if seed is None else int(seed)
    kind_salt = 17 if kind == "deterministic" else 31
    return base_seed + kind_salt + 101 * index


def _realistic_asset_assignment(obstacle: Mapping[str, Any], variant_index: int = 0) -> dict[str, Any]:
    radius = _obstacle_bound_radius(obstacle)
    if radius <= 0.23:
        asset_name = "backpack"
    elif radius <= 0.38:
        asset_name = "office_chair" if variant_index % 2 else "cardboard_box"
    elif radius <= 0.62:
        asset_name = "office_chair"
    else:
        asset_name = "table"
    asset = OBSTACLE_ASSET_CATALOG[asset_name]
    scale = min(1.0, OBSTACLE_FOOTPRINT_MARGIN * radius / float(asset["bound_radius"]))
    return {"name": asset_name, "asset": asset, "scale": scale, "planner_radius": radius}


def _uses_realistic_asset(bundle: Mapping[str, Any], kind: str, obstacle: Mapping[str, Any]) -> bool:
    if _rollout_config(bundle)["obstacle_asset_mode"] != "realistic":
        return False
    if _obstacle_bound_radius(obstacle) <= 0.0:
        return False
    return kind == "uncertain" or obstacle.get("shape") == "disk"


def _realistic_obstacles(bundle: Mapping[str, Any]) -> Iterable[tuple[str, int, Mapping[str, Any]]]:
    for kind, obstacles in (
        ("deterministic", bundle["deterministic_obstacles"]),
        ("uncertain", bundle["uncertain_obstacles"]),
    ):
        for index, obstacle in enumerate(obstacles):
            if _uses_realistic_asset(bundle, kind, obstacle):
                yield kind, index, obstacle


def _realistic_mesh_name(kind: str, index: int) -> str:
    return f"{kind}_{index}_visual_mesh"


def _obstacle_yaw(bundle: Mapping[str, Any], kind: str, index: int, realization_index: int = 0) -> float:
    seed = _rollout_config(bundle)["seed"]
    base_seed = 0 if seed is None else int(seed)
    kind_salt = 1_000_003 if kind == "deterministic" else 2_000_003
    rng = random.Random(base_seed + kind_salt + 1_009 * index + 9_176 * realization_index)
    return rng.uniform(-math.pi, math.pi)


def _yaw_quaternion(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def _add_realistic_obstacle_body(
    worldbody: ET.Element,
    kind: str,
    index: int,
    obstacle: Mapping[str, Any],
    bundle: Mapping[str, Any],
    mocap: bool = False,
) -> None:
    name = f"{kind}_{index}"
    center_x, center_y = _obstacle_center(obstacle, name)
    yaw = _obstacle_yaw(bundle, kind, index)
    body_attributes = {
        "name": f"{name}_body",
        "pos": _vector((center_x, center_y, 0.0)),
        "quat": _vector(_yaw_quaternion(yaw)),
    }
    if mocap:
        body_attributes["mocap"] = "true"
    body = ET.SubElement(worldbody, "body", body_attributes)
    assignment = _realistic_asset_assignment(obstacle, _realistic_variant_index(bundle, kind, index))
    asset = assignment["asset"]
    if asset["mesh"] is not None:
        ET.SubElement(
            body,
            "geom",
            name=f"{name}_visual",
            type="mesh",
            mesh=_realistic_mesh_name(kind, index),
            material=str(asset["material"]),
            contype="0",
            conaffinity="0",
            group="2",
        )
    _add_realistic_collision_geoms(body, name, assignment["name"], assignment["scale"], _realistic_mesh_name(kind, index))


def _add_realistic_collision_geoms(body: ET.Element, name: str, asset_name: str, scale: float, mesh_name: str) -> None:
    show_collision_geometry = asset_name == "table"
    for index, spec in enumerate(_realistic_collision_specs(asset_name)):
        attributes = {
            "name": f"{name}_collision_{index}",
            "type": spec["type"],
            "group": "0" if show_collision_geometry else "3",
        }
        if spec["type"] == "mesh":
            attributes["mesh"] = mesh_name
        else:
            attributes["size"] = _vector(tuple(scale * value for value in spec["size"]))
            attributes["pos"] = _vector(tuple(scale * value for value in spec["pos"]))
        if "euler" in spec:
            attributes["euler"] = _vector(spec["euler"])
        if show_collision_geometry:
            attributes["rgba"] = spec.get("rgba", "0.42 0.24 0.10 1")
        ET.SubElement(body, "geom", attributes)


def _realistic_collision_specs(asset_name: str) -> tuple[dict[str, Any], ...]:
    if asset_name == "backpack":
        return ({"type": "mesh"},)
    if asset_name == "cardboard_box":
        return ({"type": "box", "size": (0.25, 0.20, 0.15), "pos": (0.0, 0.0, 0.15)},)
    if asset_name == "table":
        return (
            {"type": "box", "size": (0.75, 0.40, 0.015), "pos": (0.0, 0.0, 1.0)},
            {"type": "cylinder", "size": (0.02, 0.50), "pos": (0.68, 0.38, 0.50), "rgba": "0.25 0.25 0.25 1"},
            {"type": "cylinder", "size": (0.02, 0.50), "pos": (0.68, -0.38, 0.50), "rgba": "0.25 0.25 0.25 1"},
            {"type": "cylinder", "size": (0.02, 0.50), "pos": (-0.68, -0.38, 0.50), "rgba": "0.25 0.25 0.25 1"},
            {"type": "cylinder", "size": (0.02, 0.50), "pos": (-0.68, 0.38, 0.50), "rgba": "0.25 0.25 0.25 1"},
        )
    if asset_name != "office_chair":
        raise ValueError(f"Unsupported realistic obstacle asset {asset_name!r}.")
    return (
        {"type": "mesh"},
    )


def _obstacle_center(obstacle: Mapping[str, Any], name: str) -> tuple[float, float]:
    shape = obstacle.get("shape")
    if shape == "disk":
        center = obstacle["center"] if "center" in obstacle else obstacle["mean"]
        return _xy(center, f"{name}.center")
    if shape == "box":
        if "lo" in obstacle:
            lo_x, lo_y = _xy(obstacle["lo"], f"{name}.lo")
            hi_x, hi_y = _xy(obstacle["hi"], f"{name}.hi")
            if not lo_x < hi_x or not lo_y < hi_y:
                raise ValueError(f"{name} bounds must have strictly increasing coordinates.")
            return (lo_x + hi_x) / 2, (lo_y + hi_y) / 2
        return _xy(obstacle["mean"], f"{name}.mean")
    raise ValueError(f"Unsupported obstacle shape {shape!r} for {name}.")


def _obstacle_geom_attributes(obstacle: Mapping[str, Any], name: str, rgba: str) -> dict[str, str]:
    half_height = OBSTACLE_HEIGHT / 2
    shape = obstacle.get("shape")
    if shape == "disk":
        radius = max(_nonnegative(obstacle["radius"], f"{name}.radius"), MINIMUM_GEOM_RADIUS)
        return {"type": "cylinder", "size": _vector((radius, half_height)), "rgba": rgba}
    if shape == "box":
        if "lo" in obstacle:
            lo_x, lo_y = _xy(obstacle["lo"], f"{name}.lo")
            hi_x, hi_y = _xy(obstacle["hi"], f"{name}.hi")
            if not lo_x < hi_x or not lo_y < hi_y:
                raise ValueError(f"{name} bounds must have strictly increasing coordinates.")
            size_x, size_y = hi_x - lo_x, hi_y - lo_y
        else:
            size_x, size_y = _xy(obstacle["size"], f"{name}.size")
            _positive(size_x, f"{name}.size[0]")
            _positive(size_y, f"{name}.size[1]")
        return {"type": "box", "size": _vector((size_x / 2, size_y / 2, half_height)), "rgba": rgba}
    raise ValueError(f"Unsupported obstacle shape {shape!r} for {name}.")


def _add_static_obstacle_geom(worldbody: ET.Element, name: str, obstacle: Mapping[str, Any]) -> None:
    center_x, center_y = _obstacle_center(obstacle, name)
    attributes = _obstacle_geom_attributes(obstacle, name, "0.35 0.35 0.4 1")
    attributes.update(name=name, pos=_vector((center_x, center_y, OBSTACLE_HEIGHT / 2)))
    ET.SubElement(worldbody, "geom", attrib=attributes)


def _add_uncertain_obstacle_body(worldbody: ET.Element, index: int, obstacle: Mapping[str, Any]) -> None:
    name = f"uncertain_{index}"
    center_x, center_y = _obstacle_center(obstacle, name)
    body = ET.SubElement(
        worldbody,
        "body",
        name=f"{name}_body",
        mocap="true",
        pos=_vector((center_x, center_y, OBSTACLE_HEIGHT / 2)),
    )
    attributes = _obstacle_geom_attributes(obstacle, name, "0.55 0.2 0.2 1")
    attributes.update(name=name, pos="0 0 0")
    ET.SubElement(body, "geom", attrib=attributes)
    if obstacle.get("shape") == "disk" and float(obstacle["radius"]) == 0.0:
        ET.SubElement(
            body,
            "geom",
            name=f"{name}_point_marker",
            type="cylinder",
            size=_vector((POINT_OBSTACLE_VISUAL_RADIUS, OBSTACLE_HEIGHT / 2 + 0.002)),
            pos="0 0 0",
            contype="0",
            conaffinity="0",
            rgba="0.85 0.25 0.25 0.75",
        )


def _reset_tidybot_pose(mujoco: Any, model: Any, data: Any, bundle: Mapping[str, Any]) -> None:
    getattr(mujoco, "mj_resetData")(model, data)
    rollout = _rollout_config(bundle)
    start_x, start_y = _xy(bundle["start"], "start")
    yaw = rollout["initial_yaw"]
    data.qpos[_joint_qposadr(mujoco, model, "joint_x")] = start_x
    data.qpos[_joint_qposadr(mujoco, model, "joint_y")] = start_y
    data.qpos[_joint_qposadr(mujoco, model, "joint_th")] = yaw
    data.ctrl[_actuator_id(model, "joint_x")] = start_x
    data.ctrl[_actuator_id(model, "joint_y")] = start_y
    data.ctrl[_actuator_id(model, "joint_th")] = yaw
    getattr(mujoco, "mj_forward")(model, data)


def _classify_robot_contacts(mujoco: Any, model: Any, data: Any) -> dict[str, Any]:
    uncertain = set()
    deterministic = set()
    boundary = set()
    details = []
    for index in range(data.ncon):
        contact = data.contact[index]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if not (_is_tidybot_geom(mujoco, model, geom1) or _is_tidybot_geom(mujoco, model, geom2)):
            continue
        geom1_is_tidybot = _is_tidybot_geom(mujoco, model, geom1)
        robot_geom = geom1 if geom1_is_tidybot else geom2
        other_geom = geom2 if geom1_is_tidybot else geom1
        robot_name = _geom_name(mujoco, model, robot_geom)
        other_name = _geom_name(mujoco, model, other_geom)
        if other_name.startswith("uncertain_"):
            uncertain.add(other_name)
        elif other_name.startswith("deterministic_"):
            deterministic.add(other_name)
        elif other_name.startswith("workspace_wall_"):
            boundary.add(other_name)
        else:
            continue
        details.append(
            {
                "robot_geom": robot_name,
                "other_geom": other_name,
                "position": [float(contact.pos[0]), float(contact.pos[1]), float(contact.pos[2])],
                "distance": float(contact.dist),
            }
        )
    return {
        "uncertain": sorted(uncertain),
        "deterministic": sorted(deterministic),
        "boundary": sorted(boundary),
        "details": details,
    }


def _is_tidybot_geom(mujoco: Any, model: Any, geom_id: int) -> bool:
    return int(model.geom_bodyid[geom_id]) == _body_id(mujoco, model, "base_link") and int(model.geom_contype[geom_id]) != 0


def _validate_tidybot_model(model: Any) -> None:
    for name in ("joint_x", "joint_y", "joint_th"):
        _actuator_id(model, name)
    mujoco = _native_mujoco()
    for name in ("joint_x", "joint_y", "joint_th"):
        _joint_qposadr(mujoco, model, name)
    _body_id(mujoco, model, "base_link")


def _cumulative_path_lengths(path: Sequence[tuple[float, float]]) -> list[float]:
    cumulative = [0.0]
    for index in range(1, len(path)):
        previous = path[index - 1]
        current = path[index]
        cumulative.append(cumulative[-1] + math.hypot(current[0] - previous[0], current[1] - previous[1]))
    return cumulative


def _interpolate_path_at_length(
    path: Sequence[tuple[float, float]],
    cumulative: Sequence[float],
    distance: float,
) -> tuple[float, float]:
    if len(path) == 1 or distance <= 0.0:
        return path[0]
    if distance >= cumulative[-1]:
        return path[-1]
    for index in range(1, len(cumulative)):
        if distance <= cumulative[index]:
            segment_length = cumulative[index] - cumulative[index - 1]
            if segment_length == 0.0:
                return path[index]
            alpha = (distance - cumulative[index - 1]) / segment_length
            start = path[index - 1]
            end = path[index]
            return (start[0] + alpha * (end[0] - start[0]), start[1] + alpha * (end[1] - start[1]))
    return path[-1]


def _unwrap_angle(angle: float, reference: float) -> float:
    return reference + math.atan2(math.sin(angle - reference), math.cos(angle - reference))


def _distance_to_polyline(point: tuple[float, float], path: Sequence[tuple[float, float]]) -> float:
    if len(path) == 1:
        return math.hypot(point[0] - path[0][0], point[1] - path[0][1])
    return min(_distance_to_segment(point, path[index - 1], path[index]) for index in range(1, len(path)))


def _distance_to_segment(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0.0:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared
    t = _clamp(t, 0.0, 1.0)
    projection = (start[0] + t * dx, start[1] + t * dy)
    return math.hypot(point[0] - projection[0], point[1] - projection[1])


def _mujoco_assets() -> dict[str, bytes]:
    assets = {}
    for path in TIDYBOT_ASSET_DIR.rglob("*"):
        if path.is_file():
            assets[f"base/{path.relative_to(TIDYBOT_ASSET_DIR)}"] = path.read_bytes()
    for path in OBSTACLE_ASSET_DIR.rglob("*"):
        if path.is_file():
            assets[f"obstacles/{path.relative_to(OBSTACLE_ASSET_DIR)}"] = path.read_bytes()
    return assets


def _minimal_tidybot_bundle() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "tidybot_measurement",
        "dimension": 2,
        "workspace": {"lo": [-1.0, -1.0], "hi": [1.0, 1.0], "physical_walls": False},
        "robot": {"radius": 1.0, "center_offset": [0.0, 0.0]},
        "start": [0.0, 0.0],
        "goal": {"center": [0.0, 0.0], "radius": 0.1},
        "deterministic_obstacles": [],
        "uncertain_obstacles": [],
        "uncertainty_dist_type": "gaussian",
        "robot_centerline_frame": "physical_robot_center",
        "robot_centerline": [[0.0, 0.0]],
        "rollout": {"count": 1, "max_simulation_time": 1.0, "seed": None},
        "h3": {"sampling_owner": "julia", "realizations": []},
    }


def _native_mujoco() -> Any:
    try:
        import mujoco
    except ModuleNotFoundError as error:
        raise RuntimeError("Install the native bindings with `uv pip install mujoco` or `pip install mujoco`.") from error
    return mujoco


def _body_id(mujoco: Any, model: Any, body_name: str) -> int:
    mjt_obj = getattr(mujoco, "mjtObj")
    body_id = getattr(mujoco, "mj_name2id")(model, getattr(mjt_obj, "mjOBJ_BODY"), body_name)
    if body_id < 0:
        raise RuntimeError(f"MuJoCo model has no body named {body_name!r}.")
    return int(body_id)


def _actuator_id(model: Any, actuator_name: str) -> int:
    try:
        return int(model.actuator(actuator_name).id)
    except KeyError as error:
        raise RuntimeError(f"MuJoCo model has no actuator named {actuator_name!r}.") from error


def _joint_qposadr(mujoco: Any, model: Any, joint_name: str) -> int:
    joint_id = _joint_id(mujoco, model, joint_name)
    return int(model.jnt_qposadr[joint_id])


def _joint_dofadr(mujoco: Any, model: Any, joint_name: str) -> int:
    joint_id = _joint_id(mujoco, model, joint_name)
    return int(model.jnt_dofadr[joint_id])


def _joint_id(mujoco: Any, model: Any, joint_name: str) -> int:
    mjt_obj = getattr(mujoco, "mjtObj")
    joint_id = getattr(mujoco, "mj_name2id")(model, getattr(mjt_obj, "mjOBJ_JOINT"), joint_name)
    if joint_id < 0:
        raise RuntimeError(f"MuJoCo model has no joint named {joint_name!r}.")
    return int(joint_id)


def _geom_name(mujoco: Any, model: Any, geom_id: int) -> str:
    mjt_obj = getattr(mujoco, "mjtObj")
    name = getattr(mujoco, "mj_id2name")(model, getattr(mjt_obj, "mjOBJ_GEOM"), geom_id)
    if name is None:
        return ""
    return name.decode() if isinstance(name, bytes) else str(name)


def _xy(values: Sequence[float], field_name: str) -> tuple[float, float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != 2:
        raise ValueError(f"{field_name} must be a length-two coordinate.")
    return float(values[0]), float(values[1])


def _positive(value: Any, field_name: str) -> float:
    number = float(value)
    if number <= 0:
        raise ValueError(f"{field_name} must be positive.")
    return number


def _nonnegative(value: Any, field_name: str) -> float:
    number = float(value)
    if number < 0:
        raise ValueError(f"{field_name} must be nonnegative.")
    return number


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def _mean(values: Iterable[float]) -> float:
    collected = list(values)
    return sum(collected) / len(collected) if collected else 0.0


def _vector(values: Sequence[float]) -> str:
    return " ".join(_number(value) for value in values)


def _number(value: float) -> str:
    return format(float(value), ".17g")


def _model_name(name: str) -> str:
    return "".join(character if character.isalnum() or character in "_-" else "_" for character in name) or "risk_planning"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, nargs="?", help="JSON bundle exported from RiskPlanning")
    parser.add_argument("--xml-output", type=Path, help="Destination for generated MJCF")
    parser.add_argument("--evaluate", action="store_true", help="Run TidyBot path-following rollouts")
    parser.add_argument("--summary-output", type=Path, help="Destination for rollout summary JSON")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="MuJoCo H3 worker processes; 0 selects the available CPU count",
    )
    parser.add_argument("--measure-robot", action="store_true", help="Print measured TidyBot collision radius and exit")
    parser.add_argument("--view", action="store_true", help="View one rollout with mujoco.viewer.launch_passive")
    parser.add_argument("--view-realization", type=int, default=0, help="Zero-based embedded H3 realization to display")
    parser.add_argument("--view-fps", type=float, default=DEFAULT_VIEW_FPS, help="Maximum viewer refresh rate")
    parser.add_argument("--view-speed", type=float, default=DEFAULT_VIEW_SPEED, help="Simulated seconds per wall-clock second")
    parser.add_argument(
        "--screenshot-times",
        help="Comma-separated normalized path times in [0, 1] to render headlessly as PNG screenshots",
    )
    parser.add_argument(
        "--screenshot-dir",
        type=Path,
        help="Directory for headless PNG screenshots; defaults to a screenshots directory next to the bundle",
    )
    parser.add_argument(
        "--screenshot-realization",
        type=int,
        default=0,
        help="Zero-based embedded H3 realization to render for headless screenshots",
    )
    parser.add_argument("--screenshot-width", type=int, default=DEFAULT_SCREENSHOT_WIDTH, help="Headless screenshot width in pixels")
    parser.add_argument("--screenshot-height", type=int, default=DEFAULT_SCREENSHOT_HEIGHT, help="Headless screenshot height in pixels")
    parser.add_argument(
        "--screenshot-camera-mode",
        choices=("angled", "topdown", "overview"),
        default="angled",
        help="Camera mode for headless screenshots",
    )
    parser.add_argument(
        "--screenshot-camera-height-scale",
        type=float,
        default=1.8,
        help="Screenshot camera height as a multiple of the larger workspace dimension",
    )
    parser.add_argument(
        "--screenshot-camera-x-offset-scale",
        type=float,
        default=0.0,
        help="Screenshot camera x offset as a multiple of the larger workspace dimension",
    )
    parser.add_argument(
        "--screenshot-camera-y-offset-scale",
        type=float,
        default=0.0,
        help="Screenshot camera y offset as a multiple of the larger workspace dimension",
    )
    parser.add_argument("--no-overlay", action="store_false", dest="view_overlay", help="Disable planned/executed path viewer overlays")
    parser.set_defaults(close_viewer_on_done=False)
    parser.add_argument(
        "--close-viewer-on-done",
        action="store_true",
        dest="close_viewer_on_done",
        help="Close the viewer when the replay reaches a goal, collision, or timeout",
    )
    parser.add_argument(
        "--keep-viewer-open-on-done",
        action="store_false",
        dest="close_viewer_on_done",
        help="Stop simulation on goal/collision but keep the viewer open until the window is closed",
    )
    parser.add_argument(
        "--overlay-update-stride",
        type=int,
        default=DEFAULT_OVERLAY_UPDATE_STRIDE,
        help="Redraw viewer overlays every N frames",
    )
    parser.add_argument(
        "--max-overlay-geoms",
        type=int,
        default=DEFAULT_MAX_OVERLAY_GEOMS,
        help="Maximum custom viewer geoms used for path overlays",
    )
    arguments = parser.parse_args()

    if arguments.measure_robot:
        print(json.dumps(measure_tidybot_bound_radius(), indent=2))
        return
    if arguments.bundle is None:
        raise SystemExit("bundle is required unless --measure-robot is used")

    bundle = load_bundle(arguments.bundle)
    screenshot_times = _parse_screenshot_times(arguments.screenshot_times) if arguments.screenshot_times is not None else None
    offscreen_width = arguments.screenshot_width if screenshot_times is not None else None
    offscreen_height = arguments.screenshot_height if screenshot_times is not None else None
    xml = build_mjcf(
        bundle,
        offscreen_width=offscreen_width,
        offscreen_height=offscreen_height,
        screenshot_camera_mode=arguments.screenshot_camera_mode if screenshot_times is not None else None,
        screenshot_camera_height_scale=arguments.screenshot_camera_height_scale,
        screenshot_camera_x_offset_scale=arguments.screenshot_camera_x_offset_scale,
        screenshot_camera_y_offset_scale=arguments.screenshot_camera_y_offset_scale,
    )
    output_path = arguments.xml_output or arguments.bundle.with_suffix(".mjcf")
    output_path.write_text(xml, encoding="utf-8")
    if arguments.evaluate:
        summary = evaluate_bundle(bundle, workers=arguments.workers)
        summary_text = json.dumps(summary, indent=2)
        if arguments.summary_output is not None:
            arguments.summary_output.write_text(summary_text + "\n", encoding="utf-8")
        else:
            print(summary_text)
    if arguments.view:
        _view_bundle(
            bundle,
            arguments.view_realization,
            arguments.view_fps,
            arguments.view_speed,
            arguments.view_overlay,
            arguments.overlay_update_stride,
            arguments.close_viewer_on_done,
            arguments.max_overlay_geoms,
        )
    if screenshot_times is not None:
        screenshot_dir = arguments.screenshot_dir or arguments.bundle.parent / "screenshots"
        saved_paths = _render_screenshots(
            bundle,
            screenshot_times,
            screenshot_dir,
            arguments.screenshot_realization,
            arguments.screenshot_width,
            arguments.screenshot_height,
            arguments.screenshot_camera_mode,
            arguments.screenshot_camera_height_scale,
            arguments.screenshot_camera_x_offset_scale,
            arguments.screenshot_camera_y_offset_scale,
        )
        print(json.dumps({"screenshots": [str(path) for path in saved_paths]}, indent=2))
    elif not arguments.evaluate:
        model = build_model(bundle)
        _validate_tidybot_model(model)
        realization_count = len(bundle["h3"]["realizations"])
        print(f"Compiled {model.nbody} bodies, {model.ngeom} geoms, and {model.nu} actuators with {realization_count} H3 states: {output_path}")


def _parse_screenshot_times(value: str) -> list[float]:
    fractions = []
    for item in value.split(","):
        stripped = item.strip()
        if not stripped:
            continue
        fraction = float(stripped)
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("screenshot times must be normalized values in [0, 1].")
        fractions.append(fraction)
    if not fractions:
        raise ValueError("--screenshot-times must contain at least one normalized value.")
    return sorted(fractions)


def _render_screenshots(
    bundle: Mapping[str, Any],
    screenshot_times: Sequence[float],
    screenshot_dir: Path,
    realization_index: int = 0,
    width: int = DEFAULT_SCREENSHOT_WIDTH,
    height: int = DEFAULT_SCREENSHOT_HEIGHT,
    camera_mode: str = "angled",
    camera_height_scale: float = 1.8,
    camera_x_offset_scale: float = 0.0,
    camera_y_offset_scale: float = 0.0,
) -> list[Path]:
    """Replay one realization without a viewer and save PNG frames from normalized path times."""
    if width <= 0 or height <= 0:
        raise ValueError("screenshot width and height must be positive.")
    if not screenshot_times:
        return []
    mujoco = _native_mujoco()
    model = build_model(
        bundle,
        offscreen_width=width,
        offscreen_height=height,
        screenshot_camera_mode=camera_mode,
        screenshot_camera_height_scale=camera_height_scale,
        screenshot_camera_x_offset_scale=camera_x_offset_scale,
        screenshot_camera_y_offset_scale=camera_y_offset_scale,
    )
    data = mujoco.MjData(model)
    selected_realization = _view_realization_index(bundle, realization_index)
    if selected_realization is None:
        _reset_tidybot_pose(mujoco, model, data, bundle)
    else:
        reset_h3_environment(model, data, bundle, selected_realization)

    rollout = _rollout_config(bundle)
    path = [_xy(point, f"robot_centerline[{index}]") for index, point in enumerate(bundle["robot_centerline"])]
    profile = ArcLengthProfile(path, rollout["max_speed"], rollout["max_acceleration"])
    target_times = [(fraction, fraction * profile.total_time) for fraction in screenshot_times]
    max_requested_time = max((time_value for _, time_value in target_times), default=0.0)
    if max_requested_time > rollout["max_simulation_time"]:
        raise ValueError("normalized screenshot times exceed rollout.max_simulation_time after scaling to the path duration.")
    x_actuator = _actuator_id(model, "joint_x")
    y_actuator = _actuator_id(model, "joint_y")
    yaw_actuator = _actuator_id(model, "joint_th")
    steps_per_control = max(1, int(round(rollout["control_timestep"] / model.opt.timestep)))
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    step = 0
    last_yaw_reference = rollout["initial_yaw"]
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for index, (fraction, target_time) in enumerate(target_times):
            while float(data.time) < target_time:
                if step % steps_per_control == 0:
                    ref = profile.reference_at(float(data.time))
                    data.ctrl[x_actuator] = ref[0]
                    data.ctrl[y_actuator] = ref[1]
                    if rollout["heading_mode"] == "path_tangent":
                        last_yaw_reference = profile.heading_at(
                            float(data.time), rollout["heading_lookahead"], last_yaw_reference
                        )
                    else:
                        last_yaw_reference = rollout["initial_yaw"]
                    data.ctrl[yaw_actuator] = last_yaw_reference
                mujoco.mj_step(model, data)
                step += 1
            renderer.update_scene(data, camera="screenshot")
            image = renderer.render()
            filename = f"screenshot_{index:03d}_u{fraction:05.3f}_t{target_time:07.3f}.png"
            output_path = screenshot_dir / filename
            _write_png_rgb(output_path, image)
            saved_paths.append(output_path)
    return saved_paths


def _write_png_rgb(path: Path, image: Any) -> None:
    """Write an RGB/RGBA uint8 image as PNG without adding an image dependency."""
    height = len(image)
    if height == 0:
        raise ValueError("Cannot write an empty PNG image.")
    width = len(image[0])
    color_type = 6 if len(image[0][0]) == 4 else 2
    bytes_per_pixel = 4 if color_type == 6 else 3
    raw_rows = []
    for row in image:
        row_bytes = bytearray()
        for pixel in row:
            row_bytes.extend(int(channel) & 0xFF for channel in pixel[:bytes_per_pixel])
        raw_rows.append(b"\x00" + bytes(row_bytes))
    raw = b"".join(raw_rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + kind + data + struct.pack("!I", checksum)

    header = struct.pack("!IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _view_bundle(
    bundle: Mapping[str, Any],
    realization_index: int = 0,
    view_fps: float = DEFAULT_VIEW_FPS,
    view_speed: float = DEFAULT_VIEW_SPEED,
    view_overlay: bool = True,
    overlay_update_stride: int = DEFAULT_OVERLAY_UPDATE_STRIDE,
    close_viewer_on_done: bool = False,
    max_overlay_geoms: int = DEFAULT_MAX_OVERLAY_GEOMS,
) -> None:
    """Replay one selected H3 realization with planned and executed path overlays."""
    _positive(view_fps, "view_fps")
    _positive(view_speed, "view_speed")
    if overlay_update_stride <= 0:
        raise ValueError("overlay_update_stride must be positive.")
    if max_overlay_geoms <= 0:
        raise ValueError("max_overlay_geoms must be positive.")
    mujoco = _native_mujoco()
    try:
        viewer_module = importlib.import_module("mujoco.viewer")
    except ModuleNotFoundError as error:
        raise RuntimeError("mujoco.viewer is unavailable in this Python environment.") from error
    model = build_model(bundle)
    data = mujoco.MjData(model)
    realizations = bundle["h3"]["realizations"]
    selected_realization = _view_realization_index(bundle, realization_index)
    if selected_realization is None:
        _reset_tidybot_pose(mujoco, model, data, bundle)
    else:
        reset_h3_environment(model, data, bundle, selected_realization)
    rollout = _rollout_config(bundle)
    path = [_xy(point, f"robot_centerline[{index}]") for index, point in enumerate(bundle["robot_centerline"])]
    profile = ArcLengthProfile(path, rollout["max_speed"], rollout["max_acceleration"])
    x_actuator = _actuator_id(model, "joint_x")
    y_actuator = _actuator_id(model, "joint_y")
    yaw_actuator = _actuator_id(model, "joint_th")
    x_joint = _joint_qposadr(mujoco, model, "joint_x")
    y_joint = _joint_qposadr(mujoco, model, "joint_y")
    goal_x, goal_y = _xy(bundle["goal"]["center"], "goal.center")
    goal_tolerance = max(_positive(bundle["goal"]["radius"], "goal.radius"), rollout["goal_tolerance"])
    steps_per_control = max(1, int(round(rollout["control_timestep"] / model.opt.timestep)))
    steps_per_frame = max(1, int(round((view_speed / view_fps) / model.opt.timestep)))
    frame_period = 1.0 / view_fps
    executed_path = [(float(data.qpos[x_joint]), float(data.qpos[y_joint]))]
    last_yaw_reference = rollout["initial_yaw"]
    with viewer_module.launch_passive(model, data) as viewer:
        with viewer.lock():
            _initialize_free_camera(mujoco, viewer, bundle["workspace"])
            if view_overlay:
                _draw_tracking_overlay(mujoco, viewer, path, executed_path, bundle["workspace"], max_overlay_geoms)
        viewer.sync()
        step = 0
        frame_index = 0
        done = False
        while viewer.is_running():
            frame_start = time.perf_counter()
            if not done:
                if data.time >= rollout["max_simulation_time"]:
                    done = True
                else:
                    for _ in range(steps_per_frame):
                        if step % steps_per_control == 0:
                            ref = profile.reference_at(float(data.time))
                            data.ctrl[x_actuator] = ref[0]
                            data.ctrl[y_actuator] = ref[1]
                            if rollout["heading_mode"] == "path_tangent":
                                last_yaw_reference = profile.heading_at(
                                    float(data.time), rollout["heading_lookahead"], last_yaw_reference
                                )
                            else:
                                last_yaw_reference = rollout["initial_yaw"]
                            data.ctrl[yaw_actuator] = last_yaw_reference
                        mujoco.mj_step(model, data)
                        step += 1
                        contacts = _classify_robot_contacts(mujoco, model, data)
                        x = float(data.qpos[x_joint])
                        y = float(data.qpos[y_joint])
                        done = bool(contacts["uncertain"] or contacts["deterministic"] or contacts["boundary"])
                        if profile.is_finished(float(data.time)) and math.hypot(x - goal_x, y - goal_y) <= goal_tolerance:
                            done = True
                        if data.time >= rollout["max_simulation_time"]:
                            done = True
                        if done:
                            break
                x = float(data.qpos[x_joint])
                y = float(data.qpos[y_joint])
                if not executed_path or executed_path[-1] != (x, y):
                    executed_path.append((x, y))
                if view_overlay and (frame_index % overlay_update_stride == 0 or done):
                    with viewer.lock():
                        _draw_tracking_overlay(mujoco, viewer, path, executed_path, bundle["workspace"], max_overlay_geoms)
                if done and close_viewer_on_done:
                    break
            viewer.sync()
            frame_index += 1
            remaining_frame_time = frame_period - (time.perf_counter() - frame_start)
            if remaining_frame_time > 0.0:
                time.sleep(remaining_frame_time)


def _initialize_free_camera(mujoco: Any, viewer: Any, workspace: Mapping[str, Any]) -> None:
    lo_x, lo_y = _xy(workspace["lo"], "workspace.lo")
    hi_x, hi_y = _xy(workspace["hi"], "workspace.hi")
    center_x = (lo_x + hi_x) / 2
    center_y = (lo_y + hi_y) / 2
    span = max(hi_x - lo_x, hi_y - lo_y)
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = (center_x, center_y, 0.0)
    viewer.cam.distance = max(6.0, 1.25 * span)
    viewer.cam.azimuth = 90.0
    viewer.cam.elevation = -80.0


def _view_realization_index(bundle: Mapping[str, Any], realization_index: int) -> int | None:
    """Validate a requested viewer realization and return its H3 index, if any."""
    realizations = bundle["h3"]["realizations"]
    if not realizations:
        if realization_index != 0:
            raise IndexError("A bundle without H3 realizations supports only --view-realization 0.")
        return None
    if not 0 <= realization_index < len(realizations):
        raise IndexError(f"H3 realization index {realization_index} is out of range.")
    return realization_index


def _draw_tracking_overlay(
    mujoco: Any,
    viewer: Any,
    planned_path: Sequence[tuple[float, float]],
    executed_path: Sequence[tuple[float, float]],
    workspace: Mapping[str, Any],
    max_overlay_geoms: int = DEFAULT_MAX_OVERLAY_GEOMS,
) -> None:
    """Draw planned nodes/edges (blue) and the executed centerline (orange)."""
    scene = viewer.user_scn
    scene.ngeom = 0
    lo_x, lo_y = _xy(workspace["lo"], "workspace.lo")
    hi_x, hi_y = _xy(workspace["hi"], "workspace.hi")
    span = max(hi_x - lo_x, hi_y - lo_y)
    marker_radius = 0.0025 * span
    line_width = 0.0015 * span
    available = min(int(scene.maxgeom), int(max_overlay_geoms))
    max_planned_points = max(2, min(len(planned_path), (available + 1) // 4))
    rendered_planned_path = _downsample_points(planned_path, max_planned_points)
    for start, end in zip(rendered_planned_path, rendered_planned_path[1:]):
        _append_overlay_segment(mujoco, scene, start, end, line_width, (0.1, 0.35, 1.0, 0.85), 0.035, available)
    for point in rendered_planned_path:
        _append_overlay_marker(mujoco, scene, point, marker_radius, (0.1, 0.35, 1.0, 0.9), available)
    executed_budget = max(0, available - int(scene.ngeom))
    rendered_executed_path = _downsample_points(executed_path, executed_budget + 1)
    for start, end in zip(rendered_executed_path, rendered_executed_path[1:]):
        _append_overlay_segment(mujoco, scene, start, end, line_width, (1.0, 0.45, 0.05, 0.9), 0.055, available)


def _downsample_points(points: Sequence[tuple[float, float]], limit: int) -> Sequence[tuple[float, float]]:
    if limit <= 0:
        return ()
    if len(points) <= limit:
        return points
    stride = (len(points) - 1) / (limit - 1) if limit > 1 else 0.0
    return [points[round(index * stride)] for index in range(limit)]


def _append_overlay_marker(
    mujoco: Any,
    scene: Any,
    point: tuple[float, float],
    radius: float,
    rgba: tuple[float, float, float, float],
    max_geoms: int,
) -> None:
    if scene.ngeom >= min(scene.maxgeom, max_geoms):
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        (radius, 0.0, 0.0),
        (point[0], point[1], radius),
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        rgba,
    )
    scene.ngeom += 1


def _append_overlay_segment(
    mujoco: Any,
    scene: Any,
    start: tuple[float, float],
    end: tuple[float, float],
    width: float,
    rgba: tuple[float, float, float, float],
    height: float,
    max_geoms: int,
) -> None:
    if scene.ngeom >= min(scene.maxgeom, max_geoms) or start == end:
        return
    mujoco.mjv_connector(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        width,
        (start[0], start[1], height),
        (end[0], end[1], height),
    )
    scene.geoms[scene.ngeom].rgba[:] = rgba
    scene.ngeom += 1


if __name__ == "__main__":
    main()
