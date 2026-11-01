"""Weld BrainCo Revo2 hands onto the G1 29-DoF URDF at a fixed finger pose.

Both Revo2 hands are attached at the G1 wrist flange and every finger joint is
collapsed into a rigid fixed transform at a chosen pose, so the merged model keeps
exactly the 29 revolute joints the policies, the reference motions and the
deployment contract were built for.

Two artifacts are written, and the source trees are never modified:

* ``g1_29dof_revo2.urdf`` -- the merged, inspectable robot description. Its mesh
  references are relative to its own directory (``meshes/...``) and it declares
  ``meshdir="." strippath="false"``, so MuJoCo can compile it directly.
* ``g1_29dof_revo2_hands.xml`` -- a MuJoCo model holding *only* the two welded
  hands as visual-only geometry, one body per hand at its flange pose. The
  deployment simulation and the robot twin load it to draw Revo2 hands without
  changing their physics (see ``deployment/simulation/hand_visuals.py``).

    .venv/bin/python tools/attach_revo2_hands.py \
        --revo2-dir /path/to/revo2_description \
        --finger-pose grasp
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ElementTree

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_G1_URDF = REPOSITORY / "data" / "g1_description" / "g1_29dof_rev_1_0.urdf"
DEFAULT_OUTPUT = REPOSITORY / "data" / "g1_description" / "g1_29dof_revo2.urdf"
DEFAULT_REVO2_DIR = REPOSITORY / "assets" / "revo2_description"

HAND_SIDES = ("left", "right")
REVO2_PACKAGE = "revo2_description"
EXPECTED_BODY_JOINTS = 29
# One flat material for both hands: the Revo2 URDF declares unnamed, empty-string materials,
# which would otherwise be re-created for every visual element.
HAND_MATERIAL_NAME = "revo2_hand"
HAND_MATERIAL_RGBA = "0.82 0.84 0.87 1"
HAND_VISUAL_RGBA = "0.82 0.84 0.87 1"

# Flange-to-hand rotation, per side, in URDF roll/pitch/yaw.
#
# The composition is Rx(+-90 deg) * Ry(90 deg), which maps the Revo2 axes onto the flange as
#   Revo2 +Z (fingers) -> flange +X (along the forearm)
#   Revo2 +X (palm/flexion side) -> inward: -Y left, +Y right
#   Revo2 +Y (thumb side) -> up: -Z left, +Z right
# Flattened to URDF rpy (R = Rz*Ry*Rx) that is (+-90, 0, +-90). This is the convention asserted
# by robot_data_quality_web/tests/test_robot_assets.py as an anatomical matrix, independent of
# any Euler math; ANATOMICAL_MOUNT_COLUMNS below repeats that matrix so the tool checks itself.
MOUNT_RPY = {
    "left": (-math.pi / 2, 0.0, -math.pi / 2),
    "right": (math.pi / 2, 0.0, math.pi / 2),
}
ANATOMICAL_MOUNT_COLUMNS = {
    # The columns (not the rows) of the mount rotation are the Revo2 +X, +Y and +Z axes
    # expressed in the flange frame, i.e. R @ e_axis for each axis.
    "left": ((0.0, -1.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),
    "right": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
}

# Side-agnostic finger angles (radians) for the welded pose. Independent joints only; the
# distal segments follow through their <mimic> multipliers. Values stay inside the URDF limits.
FINGER_POSE_PRESETS = {
    "open": {},
    "grasp": {
        "thumb_metacarpal_joint": 0.55,
        "thumb_proximal_joint": 0.45,
        "index_proximal_joint": 0.90,
        "middle_proximal_joint": 0.95,
        "ring_proximal_joint": 0.95,
        "pinky_proximal_joint": 0.90,
    },
}

MOVABLE_JOINT_TYPES = ("revolute", "continuous", "prismatic")


class AssetError(ValueError):
    """The requested merge cannot produce a faithful robot description."""


def fail(message: str) -> None:
    raise AssetError(message)


def read_urdf(path: Path) -> ElementTree.Element:
    if not path.is_file():
        fail(f"URDF not found: {path}")
    try:
        return ElementTree.parse(path).getroot()
    except ElementTree.ParseError as error:
        raise AssetError(f"{path} is not valid XML: {error}") from error


def numbers(text: str | None, count: int, label: str, default: float = 0.0) -> list[float]:
    """Parse a whitespace separated URDF attribute of an exact arity."""
    if text is None:
        return [default] * count
    parts = text.split()
    if len(parts) != count:
        fail(f"{label} must have {count} components, got {text!r}")
    try:
        values = [float(part) for part in parts]
    except ValueError as error:
        raise AssetError(f"{label} is not numeric: {text!r}") from error
    if not all(math.isfinite(value) for value in values):
        fail(f"{label} must be finite: {text!r}")
    return values


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> list[float]:
    """URDF fixed-axis roll/pitch/yaw to a Hamilton wxyz quaternion."""
    cosine_roll, sine_roll = math.cos(roll / 2), math.sin(roll / 2)
    cosine_pitch, sine_pitch = math.cos(pitch / 2), math.sin(pitch / 2)
    cosine_yaw, sine_yaw = math.cos(yaw / 2), math.sin(yaw / 2)
    return [
        cosine_roll * cosine_pitch * cosine_yaw + sine_roll * sine_pitch * sine_yaw,
        sine_roll * cosine_pitch * cosine_yaw - cosine_roll * sine_pitch * sine_yaw,
        cosine_roll * sine_pitch * cosine_yaw + sine_roll * cosine_pitch * sine_yaw,
        cosine_roll * cosine_pitch * sine_yaw - sine_roll * sine_pitch * cosine_yaw,
    ]


def quat_to_rpy(quaternion: list[float]) -> list[float]:
    """Inverse of :func:`rpy_to_quat` for the normalized URDF rotation range."""
    norm = math.sqrt(sum(component * component for component in quaternion))
    if norm < 1e-12:
        fail("cannot convert a zero quaternion to roll/pitch/yaw")
    w, x, y, z = (component / norm for component in quaternion)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return [roll, pitch, yaw]


def quat_multiply(left: list[float], right: list[float]) -> list[float]:
    left_w, left_x, left_y, left_z = left
    right_w, right_x, right_y, right_z = right
    return [
        left_w * right_w - left_x * right_x - left_y * right_y - left_z * right_z,
        left_w * right_x + left_x * right_w + left_y * right_z - left_z * right_y,
        left_w * right_y - left_x * right_z + left_y * right_w + left_z * right_x,
        left_w * right_z + left_x * right_y - left_y * right_x + left_z * right_w,
    ]


def quat_inverse(quaternion: list[float]) -> list[float]:
    """Conjugate of a unit wxyz quaternion."""
    return [quaternion[0], -quaternion[1], -quaternion[2], -quaternion[3]]


def quat_from_axis_angle(axis: list[float], angle: float) -> list[float]:
    length = math.sqrt(sum(component * component for component in axis))
    if length < 1e-12:
        fail("cannot build a rotation from a zero joint axis")
    half = angle / 2
    scale = math.sin(half) / length
    return [math.cos(half), axis[0] * scale, axis[1] * scale, axis[2] * scale]


def rotate_vector(quaternion: list[float], vector: list[float]) -> list[float]:
    """Rotate a vector by a unit wxyz quaternion."""
    w, x, y, z = quaternion
    rotation = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return [sum(rotation[row][column] * vector[column] for column in range(3)) for row in range(3)]


def compose_transforms(
    parent_position: list[float], parent_quaternion: list[float],
    local_position: list[float], local_quaternion: list[float],
) -> tuple[list[float], list[float]]:
    """Apply a child transform on top of a parent frame."""
    rotated = rotate_vector(parent_quaternion, local_position)
    position = [parent_position[index] + rotated[index] for index in range(3)]
    return position, quat_multiply(parent_quaternion, local_quaternion)


def origin_of(element: ElementTree.Element, label: str) -> tuple[list[float], list[float]]:
    """Return ``(position, quaternion_wxyz)`` of an element's ``<origin>``."""
    origin = element.find("origin")
    if origin is None:
        return [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
    position = numbers(origin.get("xyz"), 3, f"{label} origin xyz")
    roll, pitch, yaw = numbers(origin.get("rpy"), 3, f"{label} origin rpy")
    return position, rpy_to_quat(roll, pitch, yaw)


def joint_origin(joint: ElementTree.Element) -> tuple[list[float], list[float]]:
    return origin_of(joint, joint.get("name") or "unnamed joint")


def format_vector(values: list[float]) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def write_joint_origin(joint: ElementTree.Element, position: list[float], quaternion: list[float]) -> None:
    origin = joint.find("origin")
    if origin is None:
        origin = ElementTree.SubElement(joint, "origin")
    origin.set("xyz", format_vector(position))
    origin.set("rpy", format_vector(quat_to_rpy(quaternion)))


def movable_joint_names(root: ElementTree.Element) -> list[str]:
    return [
        joint.get("name")
        for joint in root.findall("joint")
        if joint.get("type") in MOVABLE_JOINT_TYPES
    ]


def link_mass(link: ElementTree.Element) -> float:
    mass = link.find("inertial/mass")
    return 0.0 if mass is None else float(mass.get("value"))


def resolve_finger_pose(
    hand_root: ElementTree.Element, side: str, preset_values: dict[str, float],
    overrides: dict[str, float],
) -> dict[str, float]:
    """Resolve the welded angle of every movable hand joint, following ``<mimic>``.

    ``preset_values`` and ``overrides`` use side-agnostic names without the leading
    ``left_``/``right_``; the returned mapping uses full URDF joint names.
    """
    movable = {
        joint.get("name"): joint
        for joint in hand_root.findall("joint")
        if joint.get("type") in MOVABLE_JOINT_TYPES
    }
    values: dict[str, float] = {}
    prefix = f"{side}_"
    for name in movable:
        short_name = name[len(prefix):] if name.startswith(prefix) else name
        if short_name in preset_values:
            values[name] = float(preset_values[short_name])
        if short_name in overrides:
            values[name] = float(overrides[short_name])
        if name in overrides:
            values[name] = float(overrides[name])
    unknown = sorted(set(overrides) - set(movable) - {name[len(prefix):] for name in movable})
    if unknown:
        fail(f"unknown {side} hand joints requested: {unknown}")

    # Mimic chains are resolved to a fixed point; every source must already be known.
    for _ in range(len(movable) + 1):
        unresolved = [name for name in movable if name not in values]
        if not unresolved:
            break
        progressed = False
        for name in unresolved:
            mimic = movable[name].find("mimic")
            if mimic is None:
                values[name] = 0.0
                progressed = True
                continue
            source = mimic.get("joint")
            if source in values:
                multiplier = float(mimic.get("multiplier", "1"))
                offset = float(mimic.get("offset", "0"))
                values[name] = multiplier * values[source] + offset
                progressed = True
        if not progressed:
            fail(f"{side} hand has an unresolved mimic cycle: {sorted(name for name in movable if name not in values)}")
    else:
        fail(f"{side} hand mimic resolution did not converge")

    for name, angle in values.items():
        joint = movable[name]
        if joint.get("type") == "continuous":
            continue
        limit = joint.find("limit")
        if limit is None or limit.get("lower") is None or limit.get("upper") is None:
            continue
        lower, upper = float(limit.get("lower")), float(limit.get("upper"))
        if not lower - 1e-9 <= angle <= upper + 1e-9:
            fail(f"welded angle {angle:.4f} for {name} is outside its limits [{lower:.4f}, {upper:.4f}]")
    return values


def weld_hand_joints(hand_root: ElementTree.Element, welded_angles: dict[str, float]) -> int:
    """Collapse every movable hand joint into a fixed transform at its welded angle."""
    welded = 0
    for joint in hand_root.findall("joint"):
        if joint.get("type") not in MOVABLE_JOINT_TYPES:
            continue
        name = joint.get("name")
        position, quaternion = joint_origin(joint)
        axis_element = joint.find("axis")
        if axis_element is None:
            fail(f"movable joint {name} has no <axis>")
        axis = numbers(axis_element.get("xyz"), 3, f"{name} axis")
        angle = welded_angles[name]
        if joint.get("type") == "prismatic":
            offset = rotate_vector(quaternion, [component * angle for component in axis])
            position = [position[index] + offset[index] for index in range(3)]
        else:
            quaternion = quat_multiply(quaternion, quat_from_axis_angle(axis, angle))
        write_joint_origin(joint, position, quaternion)
        joint.set("type", "fixed")
        for tag in ("axis", "limit", "mimic", "dynamics", "safety_controller", "calibration"):
            for child in joint.findall(tag):
                joint.remove(child)
        welded += 1
    return welded


def copy_hand_meshes(hand_root: ElementTree.Element, package_root: Path, asset_root: Path) -> int:
    """Copy referenced hand meshes and rewrite ``package://`` URIs to relative paths.

    ``asset_root`` is the directory the merged URDF's mesh references are relative to,
    i.e. the directory that holds it. Paths keep the package-internal layout
    (``meshes/<hand>/<file>.STL``) so left and right meshes never overwrite each other.
    """
    copied: set[str] = set()
    for mesh in hand_root.iter("mesh"):
        filename = mesh.get("filename")
        prefix = f"package://{REVO2_PACKAGE}/"
        if not filename or not filename.startswith(prefix):
            fail(f"hand mesh must use the {prefix} URI scheme, got {filename!r}")
        relative = filename[len(prefix):]
        if relative.startswith("/") or ".." in Path(relative).parts or not relative.startswith("meshes/"):
            fail(f"hand mesh path must stay inside the package meshes directory: {filename!r}")
        if relative in copied:
            # A link may show the same mesh twice (solid body plus a visual shell).
            mesh.set("filename", relative)
            continue
        source = package_root / relative
        if not source.is_file():
            fail(f"hand mesh is missing from the package: {source}")
        destination = asset_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        mesh.set("filename", relative)
        copied.add(relative)
    return len(copied)


def relocate_body_meshes(body_root: ElementTree.Element, source_root: Path, asset_root: Path) -> int:
    """Copy every body mesh next to the merged URDF so the output is self-contained.

    A no-op when the output directory is the body description directory, which is the normal
    case. This also asserts that each referenced body mesh exists before anything is written.
    """
    relocated = 0
    for mesh in body_root.iter("mesh"):
        relative = Path(mesh.get("filename"))
        if relative.is_absolute() or ".." in relative.parts:
            fail(f"body mesh path must stay inside the description directory: {mesh.get('filename')!r}")
        source = source_root / relative
        if not source.is_file():
            fail(f"body mesh is missing: {source}")
        destination = asset_root / relative
        if destination.exists() and destination.resolve() == source.resolve():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        relocated += 1
    return relocated


def strip_hand_collisions(hand_root: ElementTree.Element) -> int:
    """Drop the hand collision geoms, matching the body's visual-only placeholder hand."""
    removed = 0
    for link in hand_root.findall("link"):
        for collision in link.findall("collision"):
            link.remove(collision)
            removed += 1
    return removed


def name_hand_materials(hand_root: ElementTree.Element) -> None:
    for material in hand_root.iter("material"):
        material.set("name", HAND_MATERIAL_NAME)


def attach_side(
    body_root: ElementTree.Element, hand_path: Path, side: str, *, asset_root: Path,
    mount_position_offset: list[float], mount_quaternion: list[float],
    finger_pose: dict[str, float], override_angles: dict[str, float],
    keep_hand_collision: bool,
) -> dict[str, float]:
    """Attach one hand and return its merge statistics."""
    hand_root = read_urdf(hand_path)
    hand_links = [link.get("name") for link in hand_root.findall("link")]
    hand_joints = [joint.get("name") for joint in hand_root.findall("joint")]
    body_links = {link.get("name") for link in body_root.findall("link")}
    body_joints = {joint.get("name") for joint in body_root.findall("joint")}
    collisions = sorted((set(hand_links) & body_links) | (set(hand_joints) & body_joints))
    if collisions:
        fail(f"{side} hand names collide with the body model: {collisions}")

    welded_angles = resolve_finger_pose(hand_root, side, finger_pose, override_angles)
    welded_count = weld_hand_joints(hand_root, welded_angles)
    hand_mass = sum(link_mass(link) for link in hand_root.findall("link"))

    mesh_count = copy_hand_meshes(hand_root, hand_path.parents[1], asset_root)
    if not keep_hand_collision:
        strip_hand_collisions(hand_root)
    name_hand_materials(hand_root)

    # The G1 description ends each arm with a fixed ``*_rubber_hand`` placeholder. Its frame is
    # the real mounting flange, so the Revo2 base link takes over that joint.
    placeholder_link = f"{side}_rubber_hand"
    flange_joint = body_root.find(f"joint[@name='{side}_hand_palm_joint']")
    if flange_joint is None:
        fail(f"body model has no {side}_hand_palm_joint flange joint")
    child = flange_joint.find("child")
    if child is None or child.get("link") != placeholder_link:
        fail(f"{side}_hand_palm_joint does not end at {placeholder_link}")
    placeholder = body_root.find(f"link[@name='{placeholder_link}']")
    if placeholder is None:
        fail(f"body model has no {placeholder_link} flange link")
    replaced_mass = link_mass(placeholder)

    flange_position, flange_quaternion = joint_origin(flange_joint)
    rotated_offset = rotate_vector(flange_quaternion, mount_position_offset)
    mount_position = [flange_position[index] + rotated_offset[index] for index in range(3)]
    mount_quaternion_composed = quat_multiply(flange_quaternion, mount_quaternion)
    write_joint_origin(flange_joint, mount_position, mount_quaternion_composed)
    child.set("link", f"{side}_base_link")

    body_root.remove(placeholder)
    for element in list(hand_root):
        body_root.append(element)

    return {
        "links": len(hand_links),
        "welded_joints": welded_count,
        "meshes": mesh_count,
        "mass": hand_mass,
        "replaced_mass": replaced_mass,
    }


def declare_hand_material(body_root: ElementTree.Element) -> None:
    """Declare one shared hand material so both hands render consistently."""
    for existing in body_root.findall(f"material[@name='{HAND_MATERIAL_NAME}']"):
        body_root.remove(existing)
    material = ElementTree.SubElement(body_root, "material", {"name": HAND_MATERIAL_NAME})
    ElementTree.SubElement(material, "color", {"rgba": HAND_MATERIAL_RGBA})


def declare_mujoco_compiler(body_root: ElementTree.Element) -> None:
    """Point the URDF's MuJoCo hints at the flattened, subdirectory-preserving layout."""
    for existing in body_root.findall("mujoco"):
        body_root.remove(existing)
    mujoco_element = ElementTree.Element("mujoco")
    # fusestatic must stay off: the URDF root link has no joint, and fusing it would merge
    # the pelvis into the massless world body and silently drop its inertia. These are the
    # same hints tools/urdf_to_mjcf.py applies before adding the floating base.
    ElementTree.SubElement(
        mujoco_element, "compiler",
        {"meshdir": ".", "strippath": "false", "discardvisual": "false",
         "fusestatic": "false", "balanceinertia": "true"},
    )
    body_root.insert(0, mujoco_element)


def verify_result(body_root: ElementTree.Element, expected_names: list[str]) -> list[str]:
    """Check the single invariant this merge must preserve: the movable joint set."""
    actual_names = movable_joint_names(body_root)
    if actual_names != expected_names:
        fail(
            "the merged model changed the movable joint list; "
            f"missing={sorted(set(expected_names) - set(actual_names))}, "
            f"added={sorted(set(actual_names) - set(expected_names))}"
        )
    if len(actual_names) != EXPECTED_BODY_JOINTS:
        fail(f"expected {EXPECTED_BODY_JOINTS} movable body joints, found {len(actual_names)}")
    return actual_names


def hand_link_poses(body_root: ElementTree.Element, side: str) -> dict[str, tuple[list[float], list[float]]]:
    """Every hand link's pose in the wrist frame, following the welded fixed joints."""
    child_joints: dict[str, list[tuple[str, ElementTree.Element]]] = {}
    for joint in body_root.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None:
            continue
        child_joints.setdefault(parent.get("link"), []).append((child.get("link"), joint))

    wrist_link = f"{side}_wrist_yaw_link"
    base_link = f"{side}_base_link"
    flange = [joint for link, joint in child_joints.get(wrist_link, []) if link == base_link]
    if len(flange) != 1:
        fail(f"expected one flange joint from {wrist_link} to {base_link}, found {len(flange)}")

    poses = {base_link: joint_origin(flange[0])}
    queue = [base_link]
    while queue:
        link = queue.pop(0)
        for child_link, joint in child_joints.get(link, []):
            local_position, local_quaternion = joint_origin(joint)
            poses[child_link] = compose_transforms(
                *poses[link], local_position, local_quaternion)
            queue.append(child_link)
    return poses


def write_hand_visual_mjcf(body_root: ElementTree.Element, path: Path) -> int:
    """Write a MuJoCo model with only the welded hands, as non-colliding geometry.

    One rigid body per hand sits at its flange pose and carries one flat geom per visual
    mesh. The finger hierarchy is deliberately collapsed (every finger joint is welded
    anyway), so a consumer only has to copy geoms onto the wrist body. Every geom is
    ``contype=0 conaffinity=0`` with zero density, so drawing the hands cannot add contacts
    or mass to the model that hosts them.
    """
    model = ElementTree.Element("mujoco", {"model": path.stem})
    ElementTree.SubElement(model, "compiler",
                           {"angle": "radian", "meshdir": ".", "strippath": "false"})
    asset = ElementTree.SubElement(model, "asset")
    worldbody = ElementTree.SubElement(model, "worldbody")

    mesh_names: dict[str, str] = {}
    geom_count = 0
    for side in HAND_SIDES:
        poses = hand_link_poses(body_root, side)
        flange_position, flange_quaternion = poses[f"{side}_base_link"]
        inverse_flange = quat_inverse(flange_quaternion)
        hand_body = ElementTree.SubElement(worldbody, "body", {
            "name": f"{side}_revo2_hand",
            "pos": format_vector(flange_position),
            "quat": format_vector(flange_quaternion),
        })
        for link_name, (link_position, link_quaternion) in poses.items():
            link = body_root.find(f"link[@name='{link_name}']")
            if link is None:
                continue
            for visual_index, visual in enumerate(link.findall("visual")):
                mesh_element = visual.find("geometry/mesh")
                if mesh_element is None:
                    continue  # primitive geometry has no STL to reference
                filename = mesh_element.get("filename")
                if filename not in mesh_names:
                    mesh_names[filename] = "revo2_" + re.sub(r"[^0-9A-Za-z]+", "_", filename)
                    ElementTree.SubElement(asset, "mesh", {
                        "name": mesh_names[filename],
                        "file": filename,
                        "scale": mesh_element.get("scale") or "1 1 1",
                    })
                visual_position, visual_quaternion = origin_of(
                    visual, f"{link_name} visual {visual_index}")
                world_position, world_quaternion = compose_transforms(
                    link_position, link_quaternion, visual_position, visual_quaternion)
                # Express the visual in the hand body frame that the consumer will attach.
                offset = [world_position[index] - flange_position[index] for index in range(3)]
                ElementTree.SubElement(hand_body, "geom", {
                    "name": f"{side}_revo2_visual_{geom_count:03d}",
                    "type": "mesh",
                    "mesh": mesh_names[filename],
                    "pos": format_vector(rotate_vector(inverse_flange, offset)),
                    "quat": format_vector(quat_multiply(inverse_flange, world_quaternion)),
                    "rgba": HAND_VISUAL_RGBA,
                    "group": "1",
                    "contype": "0",
                    "conaffinity": "0",
                    "density": "0",
                })
                geom_count += 1

    ElementTree.indent(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        + ElementTree.tostring(model, encoding="unicode") + "\n",
        encoding="utf-8",
    )
    return geom_count


def hand_visual_check(path: Path, expected_geoms: int) -> str:
    """Compile the hands-only model and confirm it carries no joints."""
    try:
        import mujoco
    except ImportError:
        return "MuJoCo is not installed; skipped the hand visual check"
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    except Exception as error:  # noqa: BLE001 - report the asset MuJoCo could not open
        raise AssetError(f"the hand visual model does not compile: {error}") from error
    if model.njnt != 0:
        fail(f"the hand visual model must have no joints, found {model.njnt}")
    if model.ngeom != expected_geoms:
        fail(f"the hand visual model must have {expected_geoms} geoms, found {model.ngeom}")
    if model.body_mass.sum() > 1e-9:
        fail(f"the hand visual model must be massless, found {model.body_mass.sum():.3g} kg")
    return f"hand visual check: {model.ngeom} massless visual geoms, 0 joints"


def compile_check(urdf_path: Path) -> int:
    """Compile the merged URDF with MuJoCo when it is installed."""
    try:
        import mujoco
    except ImportError:
        return -1
    try:
        model = mujoco.MjModel.from_xml_path(str(urdf_path))
    except Exception as error:  # MuJoCo raises a bare ValueError with the asset it could not open
        raise AssetError(f"the merged model does not compile: {error}") from error
    return int(model.njnt)


def parse_side_overrides(shared: str | None, left: str | None, right: str | None, label: str,
                         defaults: dict[str, list[float]]) -> dict[str, list[float]]:
    """Per-side 3-vector arguments: shared value, then per-side default, then explicit override."""
    if shared is not None:
        values = {side: numbers(shared, 3, label) for side in HAND_SIDES}
    else:
        values = {side: list(defaults[side]) for side in HAND_SIDES}
    for side, override in (("left", left), ("right", right)):
        if override is not None:
            values[side] = numbers(override, 3, f"{label} ({side})")
    return values


def verify_mount_convention() -> None:
    """Check that the default mount rpy really produces the anatomical orientation.

    Guarding the convention here means a future edit to the Euler values cannot silently
    rotate the hand around the forearm axis while still pointing the fingers forward.
    """
    for side in HAND_SIDES:
        quaternion = rpy_to_quat(*MOUNT_RPY[side])
        for column, expected in enumerate(ANATOMICAL_MOUNT_COLUMNS[side]):
            axis = [1.0 if index == column else 0.0 for index in range(3)]
            produced = rotate_vector(quaternion, axis)
            if max(abs(produced[index] - expected[index]) for index in range(3)) > 1e-9:
                fail(
                    f"{side} hand mount rotation is anatomically wrong: Revo2 axis "
                    f"{column} maps to {[round(value, 3) for value in produced]}, "
                    f"expected {list(expected)}"
                )


def parse_angle_overrides(pairs: list[str]) -> dict[str, float]:
    """Parse repeated ``JOINT=RADIANS`` arguments."""
    overrides: dict[str, float] = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator or not name:
            fail(f"--set expects JOINT=RADIANS, got {pair!r}")
        try:
            angle = float(value)
        except ValueError as error:
            raise AssetError(f"--set angle is not numeric: {pair!r}") from error
        if not math.isfinite(angle):
            fail(f"--set angle must be finite: {pair!r}")
        overrides[name.strip()] = angle
    return overrides


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--g1-urdf", type=Path, default=DEFAULT_G1_URDF,
                        help="body URDF providing the 29 revolute joints")
    parser.add_argument("--revo2-dir", type=Path, default=DEFAULT_REVO2_DIR,
                        help="root of the external revo2_description ROS package")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="merged URDF; hand meshes are copied next to it under meshes/")
    parser.add_argument("--hands-mjcf", type=Path, default=None,
                        help="hands-only MuJoCo model for the deployment visualisation; "
                             "defaults to <output stem>_hands.xml next to the output")
    parser.add_argument("--finger-pose", choices=sorted(FINGER_POSE_PRESETS), default="open",
                        help="welded finger pose preset")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="JOINT=RAD",
                        help="override one welded finger angle; repeatable")
    parser.add_argument("--mount-rpy", default=None,
                        help="flange-to-hand rotation in radians (roll pitch yaw) applied to BOTH "
                             "hands; default is the anatomical per-side convention "
                             "(-pi/2 0 -pi/2 left, pi/2 0 pi/2 right)")
    parser.add_argument("--left-mount-rpy", default=None, help="override for the left hand only")
    parser.add_argument("--right-mount-rpy", default=None, help="override for the right hand only")
    parser.add_argument("--mount-xyz", default="0 0 0",
                        help="extra flange-to-hand translation in metres, in the flange frame")
    parser.add_argument("--left-mount-xyz", default=None, help="override for the left hand only")
    parser.add_argument("--right-mount-xyz", default=None, help="override for the right hand only")
    parser.add_argument("--hand-collision", action="store_true",
                        help="keep the Revo2 collision meshes; default matches the visual-only "
                             "placeholder hand of the source model")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the MuJoCo compile check of the merged model")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    body_source = arguments.g1_urdf.expanduser().resolve()
    body_root = read_urdf(body_source)
    # Body meshes are referenced relative to the URDF that declares them.
    body_source_root = body_source.parent
    body_links = {link.get("name") for link in body_root.findall("link")}
    for required in ("pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link"):
        if required not in body_links:
            fail(f"{arguments.g1_urdf} does not look like the 29-DoF G1 body: no {required}")

    expected_joint_names = movable_joint_names(body_root)
    if len(expected_joint_names) != EXPECTED_BODY_JOINTS:
        fail(f"expected {EXPECTED_BODY_JOINTS} movable body joints in {arguments.g1_urdf}, "
             f"found {len(expected_joint_names)}")

    revo2_root = arguments.revo2_dir.expanduser().resolve()
    # Verify the built-in convention before touching any geometry: fingers along the forearm,
    # palm inward, thumb side up, per side.
    verify_mount_convention()
    mount_rotations = parse_side_overrides(
        arguments.mount_rpy, arguments.left_mount_rpy, arguments.right_mount_rpy, "mount rpy",
        {side: list(MOUNT_RPY[side]) for side in HAND_SIDES},
    )
    mount_offsets = parse_side_overrides(
        arguments.mount_xyz, arguments.left_mount_xyz, arguments.right_mount_xyz, "mount xyz",
        {side: [0.0, 0.0, 0.0] for side in HAND_SIDES},
    )
    override_angles = parse_angle_overrides(arguments.overrides)
    finger_pose = dict(FINGER_POSE_PRESETS[arguments.finger_pose])

    output_path = arguments.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Mesh references in the merged URDF are relative to its own directory.
    asset_root = output_path.parent

    statistics = {}
    for side in HAND_SIDES:
        hand_path = revo2_root / "urdf" / f"revo2_{side}_hand.urdf"
        statistics[side] = attach_side(
            body_root, hand_path, side,
            asset_root=asset_root,
            mount_position_offset=mount_offsets[side],
            mount_quaternion=rpy_to_quat(*mount_rotations[side]),
            finger_pose=finger_pose,
            override_angles=override_angles,
            keep_hand_collision=arguments.hand_collision,
        )
    declare_hand_material(body_root)
    declare_mujoco_compiler(body_root)
    verify_result(body_root, expected_joint_names)
    # Name the merged model after its own file so MJCF/USD artifacts stay distinguishable.
    body_root.set("name", output_path.stem)
    # Hand meshes already live in the output directory; body meshes only need copying when the
    # output is not the body description directory.
    relocated = relocate_body_meshes(body_root, body_source_root, asset_root)

    ElementTree.indent(body_root, space="  ")
    output_path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n' + ElementTree.tostring(body_root, encoding="unicode") + "\n",
        encoding="utf-8",
    )
    print(f"body joints: {len(expected_joint_names)} (unchanged), pose={arguments.finger_pose}")
    if relocated:
        print(f"copied {relocated} body meshes into {asset_root}")
    for side in HAND_SIDES:
        entry = statistics[side]
        delta = entry["mass"] - entry["replaced_mass"]
        print(
            f"{side} hand: {entry['links']} links, {entry['welded_joints']} welded joints, "
            f"{entry['meshes']} meshes, mass {entry['mass']:.3f} kg "
            f"(replaced rubber hand {entry['replaced_mass']:.3f} kg, delta {delta:+.3f} kg)"
        )
    print(f"wrote {output_path}")

    hands_path = (arguments.hands_mjcf.expanduser().resolve() if arguments.hands_mjcf is not None
                  else output_path.with_name(f"{output_path.stem}_hands.xml"))
    hand_geoms = write_hand_visual_mjcf(body_root, hands_path)
    print(f"wrote {hands_path} ({hand_geoms} visual hand geoms)")

    if not arguments.no_verify:
        joint_count = compile_check(output_path)
        if joint_count < 0:
            print("MuJoCo is not installed; skipped the compile check", file=sys.stderr)
        elif joint_count != EXPECTED_BODY_JOINTS:
            fail(f"merged model compiles to {joint_count} joints, expected {EXPECTED_BODY_JOINTS}")
        else:
            print(f"MuJoCo compile check: {joint_count} hinge joints")
        print(hand_visual_check(hands_path, hand_geoms))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssetError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
