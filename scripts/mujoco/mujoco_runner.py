"""Build planar H3 MuJoCo environments from a RiskPlanning JSON bundle.

Install the native bindings with ``pip install mujoco``. This module only
constructs and resets worlds; waypoint control and rollout result collection
are deliberately separate follow-up work.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET


SCHEMA_VERSION = 2
OBSTACLE_HEIGHT = 0.2
GOAL_MARKER_HEIGHT = 0.002
# MuJoCo rejects zero geom sizes. This preserves point-like source obstacles to
# numerical precision while retaining a collision target for the finite robot.
MINIMUM_GEOM_RADIUS = 1e-6


def load_bundle(path: str | Path) -> dict[str, Any]:
    """Load and validate a JSON experiment bundle exported by RiskPlanning."""
    with Path(path).open(encoding="utf-8") as handle:
        bundle = json.load(handle)
    _validate_bundle(bundle)
    return bundle


def build_mjcf(bundle: Mapping[str, Any]) -> str:
    """Build MJCF with fixed geometry and resettable uncertain mocap bodies."""
    _validate_bundle(bundle)
    rollout = bundle["rollout"]

    root = ET.Element("mujoco", model=_model_name(bundle["name"]))
    ET.SubElement(root, "compiler", angle="radian", coordinate="local")
    ET.SubElement(
        root,
        "option",
        timestep=_number(rollout["timestep"]),
        gravity="0 0 0",
        integrator="RK4",
    )
    ET.SubElement(root, "size", nconmax="200", njmax="100")
    ET.SubElement(root, "default")

    worldbody = ET.SubElement(root, "worldbody")
    _add_workspace_visual(worldbody, bundle["workspace"])
    _add_goal_marker(worldbody, bundle["goal"])

    for index, obstacle in enumerate(bundle["deterministic_obstacles"]):
        _add_static_obstacle_geom(worldbody, f"deterministic_{index}", obstacle)

    for index, obstacle in enumerate(bundle["uncertain_obstacles"]):
        _add_uncertain_obstacle_body(worldbody, index, obstacle)

    _add_robot(worldbody, bundle["robot"], bundle["start"])
    _add_robot_actuators(root)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def build_model(bundle: Mapping[str, Any]) -> Any:
    """Compile the model with the native ``mujoco`` Python bindings."""
    mujoco = _native_mujoco()
    return getattr(mujoco, "MjModel").from_xml_string(build_mjcf(bundle))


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

    getattr(mujoco, "mj_resetData")(model, data)
    for index, center in enumerate(centers):
        center_x, center_y = _xy(center, f"h3.realizations[{realization_index}].uncertain_centers[{index}]")
        body_id = _body_id(mujoco, model, f"uncertain_{index}_body")
        mocap_id = model.body_mocapid[body_id]
        if mocap_id < 0:
            raise RuntimeError(f"uncertain_{index}_body is not a MuJoCo mocap body.")
        data.mocap_pos[mocap_id] = (center_x, center_y, OBSTACLE_HEIGHT / 2)
        data.mocap_quat[mocap_id] = (1.0, 0.0, 0.0, 0.0)

    getattr(mujoco, "mj_forward")(model, data)
    return data


def instantiate_h3_environments(model: Any, bundle: Mapping[str, Any]) -> list[Any]:
    """Create one independent ``MjData`` state per Julia-sampled H3 world."""
    _validate_bundle(bundle)
    mujoco = _native_mujoco()
    data_type = getattr(mujoco, "MjData")
    return [
        reset_h3_environment(model, data_type(model), bundle, index)
        for index in range(len(bundle["h3"]["realizations"]))
    ]


def _validate_bundle(bundle: Mapping[str, Any]) -> None:
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported bundle schema {bundle.get('schema_version')!r}; expected {SCHEMA_VERSION}."
        )
    if bundle.get("dimension") != 2:
        raise ValueError("The initial MuJoCo runner supports planar 2D bundles only.")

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
    _positive(bundle["rollout"]["timestep"], "rollout.timestep")
    if bundle["h3"].get("sampling_owner") != "julia":
        raise ValueError("H3 realizations must be sampled by Julia.")
    realizations = bundle["h3"].get("realizations")
    if not isinstance(realizations, list):
        raise ValueError("h3.realizations must be a list.")
    if bundle["rollout"].get("seed") is not None and len(realizations) != bundle["rollout"]["count"]:
        raise ValueError("A seeded bundle must contain one H3 realization per requested rollout.")


def _add_workspace_visual(worldbody: ET.Element, workspace: Mapping[str, Any]) -> None:
    lo_x, lo_y = _xy(workspace["lo"], "workspace.lo")
    hi_x, hi_y = _xy(workspace["hi"], "workspace.hi")
    if not lo_x < hi_x or not lo_y < hi_y:
        raise ValueError("Workspace bounds must have strictly increasing coordinates.")

    ET.SubElement(
        worldbody,
        "geom",
        name="workspace_floor",
        type="plane",
        size=_vector((max(hi_x - lo_x, hi_y - lo_y),) * 2),
        pos=_vector(((lo_x + hi_x) / 2, (lo_y + hi_y) / 2, 0.0)),
        contype="0",
        conaffinity="0",
        rgba="0.95 0.95 0.95 1",
    )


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


def _add_robot(worldbody: ET.Element, robot: Mapping[str, Any], start: Sequence[float]) -> None:
    radius = _positive(robot["radius"], "robot.radius")
    start_x, start_y = _xy(start, "start")
    half_height = OBSTACLE_HEIGHT / 2
    body = ET.SubElement(
        worldbody,
        "body",
        name="robot",
        pos=_vector((start_x, start_y, half_height)),
    )
    ET.SubElement(body, "joint", name="robot_x", type="slide", axis="1 0 0", damping="1")
    ET.SubElement(body, "joint", name="robot_y", type="slide", axis="0 1 0", damping="1")
    ET.SubElement(
        body,
        "geom",
        name="robot_collision",
        type="cylinder",
        size=_vector((radius, half_height)),
        mass="1",
        rgba="0.15 0.3 0.85 1",
    )


def _add_robot_actuators(root: ET.Element) -> None:
    actuator = ET.SubElement(root, "actuator")
    ET.SubElement(actuator, "motor", name="robot_x_motor", joint="robot_x", gear="1")
    ET.SubElement(actuator, "motor", name="robot_y_motor", joint="robot_y", gear="1")


def _native_mujoco() -> Any:
    try:
        import mujoco
    except ModuleNotFoundError as error:
        raise RuntimeError("Install the native bindings with `pip install mujoco`.") from error
    return mujoco


def _body_id(mujoco: Any, model: Any, body_name: str) -> int:
    mjt_obj = getattr(mujoco, "mjtObj")
    body_id = getattr(mujoco, "mj_name2id")(model, getattr(mjt_obj, "mjOBJ_BODY"), body_name)
    if body_id < 0:
        raise RuntimeError(f"MuJoCo model has no body named {body_name!r}.")
    return int(body_id)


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


def _vector(values: Sequence[float]) -> str:
    return " ".join(_number(value) for value in values)


def _number(value: float) -> str:
    return format(float(value), ".17g")


def _model_name(name: str) -> str:
    return "".join(character if character.isalnum() or character in "_-" else "_" for character in name) or "risk_planning"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="JSON bundle exported from RiskPlanning")
    parser.add_argument("--xml-output", type=Path, help="Destination for generated MJCF")
    arguments = parser.parse_args()

    bundle = load_bundle(arguments.bundle)
    xml = build_mjcf(bundle)
    output_path = arguments.xml_output or arguments.bundle.with_suffix(".mjcf")
    output_path.write_text(xml, encoding="utf-8")
    model = build_model(bundle)
    realization_count = len(bundle["h3"]["realizations"])
    print(f"Compiled {model.nbody} bodies and {model.ngeom} geoms with {realization_count} H3 states: {output_path}")


if __name__ == "__main__":
    main()
