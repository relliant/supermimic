"""Draw BrainCo Revo2 hands in a MuJoCo scene without touching that scene's physics.

The deployment tools build one MuJoCo model that is also the sim2sim physics
model. Replacing the rubber hands with real Revo2 bodies would move mass to the
wrist and change the very policy behaviour those tools exist to check, so the
hands are added as *visual-only* geometry instead: every geom keeps
``contype=conaffinity=0`` and zero density, and it is parented to the existing
wrist body. Model mass, degrees of freedom, joint order and contacts stay exactly
what the trained policy was validated against.

Geometry comes from ``data/g1_description/g1_29dof_revo2_hands.xml``, which
``tools/attach_revo2_hands.py`` writes. It holds one rigid body per hand at its
flange pose with the welded finger pose already baked in, so this module only
copies geoms and meshes; it does not re-implement the mounting transform.

Nothing here steps physics, opens a device or contacts the robot.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_HANDS_MJCF = REPOSITORY / "data" / "g1_description" / "g1_29dof_revo2_hands.xml"
HAND_SIDES = ("left", "right")
WRIST_BODY = "{side}_wrist_yaw_link"
HAND_BODY = "{side}_revo2_hand"
# The stock G1 description ends each arm in a molded, non-articulated rubber hand. Drawing the
# Revo2 hand on top of it would show both at once, so the placeholder is hidden when it exists.
PLACEHOLDER_HAND_BODY = "{side}_rubber_hand"
# CLI vocabulary for the deployment tools; only the Revo2 hand asset exists today.
VISUAL_HAND_CHOICES = ("none", "revo2")


class HandVisualError(ValueError):
    """The hand asset cannot be drawn on the requested scene."""


def resolve_choice(choice: str) -> Path | None:
    """Map a ``--visual-hands`` value to the asset to draw, or ``None`` to draw nothing."""
    if choice == "none":
        return None
    if choice == "revo2":
        return DEFAULT_HANDS_MJCF
    raise HandVisualError(f"unknown hand visual {choice!r}; choose one of {list(VISUAL_HAND_CHOICES)}")


def resolve_cli_choice(choice: str, report=print) -> Path | None:
    """Resolve a CLI choice, degrading to the model's own hands when the asset is absent.

    A missing asset must not stop a monitoring tool from starting, but it must not be
    silent either: the operator has to know that the picture is not the Revo2 hand.
    """
    path = resolve_choice(choice)
    if path is not None and not path.is_file():
        report(f"warning: {path} is missing; drawing the model's own hands instead. "
               "Generate it with tools/attach_revo2_hands.py and deploy data/g1_description/.")
        return None
    return path


def _quat_multiply(left, right):
    left_w, left_x, left_y, left_z = left
    right_w, right_x, right_y, right_z = right
    return np.array([
        left_w * right_w - left_x * right_x - left_y * right_y - left_z * right_z,
        left_w * right_x + left_x * right_w + left_y * right_z - left_z * right_y,
        left_w * right_y - left_x * right_z + left_y * right_w + left_z * right_x,
        left_w * right_z + left_x * right_y - left_y * right_x + left_z * right_w,
    ])


def _rotate(quaternion, vector):
    w, x, y, z = quaternion
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return rotation @ np.asarray(vector, dtype=np.float64)


def _mesh_file(donor_path: Path, donor_meshdir: str, mesh_file: str, target_dir: Path | None) -> str:
    """Resolve a donor mesh path so the target scene can load it."""
    source = Path(mesh_file)
    if not source.is_absolute():
        source = Path(donor_path).parent / (donor_meshdir or "") / source
    source = source.resolve()
    if not source.is_file():
        raise HandVisualError(f"hand mesh is missing: {source}")
    if target_dir is None:
        return str(source)
    relative = os.path.relpath(source, target_dir)
    # Keep the scene relocatable when the asset sits beside it, absolute otherwise.
    return str(source) if relative.startswith("..") else relative


def add_visual_hands(specification, hands_mjcf: str | Path = DEFAULT_HANDS_MJCF,
                     target_dir: str | Path | None = None) -> list[str]:
    """Copy both hands onto the wrist bodies of ``specification`` as visual-only geoms.

    The placeholder rubber-hand geoms are removed so the Revo2 hand is the only one drawn;
    their body keeps its own inertial, so the model mass does not change.

    Returns the names of the added geoms. Call after any collision-mask rewriting:
    the geoms are created non-colliding and must stay that way.
    """
    import mujoco

    hands_path = Path(hands_mjcf).expanduser().resolve()
    if not hands_path.is_file():
        raise HandVisualError(
            f"hand visual asset not found: {hands_path}; generate it with "
            "tools/attach_revo2_hands.py"
        )
    target_directory = None if target_dir is None else Path(target_dir).resolve()
    donor = mujoco.MjSpec.from_file(str(hands_path))
    donor_meshdir = getattr(donor.compiler, "meshdir", "") or ""

    for side in HAND_SIDES:
        placeholder = specification.body(PLACEHOLDER_HAND_BODY.format(side=side))
        if placeholder is None:
            continue
        for geom in list(placeholder.geoms):
            specification.delete(geom)

    added: list[str] = []
    for side in HAND_SIDES:
        hand_body = donor.body(HAND_BODY.format(side=side))
        if hand_body is None:
            raise HandVisualError(f"{hands_path} has no {HAND_BODY.format(side=side)} body")
        wrist_body = specification.body(WRIST_BODY.format(side=side))
        if wrist_body is None:
            raise HandVisualError(f"the scene has no {WRIST_BODY.format(side=side)} body")

        body_position = np.asarray(hand_body.pos, dtype=np.float64)
        body_quaternion = np.asarray(hand_body.quat, dtype=np.float64)
        for index, geom in enumerate(hand_body.geoms):
            if int(geom.type) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            mesh = donor.mesh(geom.meshname)
            if mesh is None:
                raise HandVisualError(f"{hands_path} has no mesh named {geom.meshname!r}")
            mesh_name = f"revo2_{side}_mesh_{index:03d}"
            if specification.mesh(mesh_name) is None:
                specification.add_mesh(
                    name=mesh_name,
                    file=_mesh_file(hands_path, donor_meshdir, mesh.file, target_directory),
                    scale=list(np.asarray(mesh.scale, dtype=np.float64)),
                )
            position = body_position + _rotate(body_quaternion, np.asarray(geom.pos, dtype=np.float64))
            quaternion = _quat_multiply(body_quaternion, np.asarray(geom.quat, dtype=np.float64))
            added_geom = wrist_body.add_geom(
                name=f"revo2_{side}_visual_{index:03d}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                pos=[float(value) for value in position],
                quat=[float(value) for value in quaternion],
                rgba=[0.82, 0.84, 0.87, 1.0],
                group=1,
                contype=0,
                conaffinity=0,
                density=0,
            )
            added.append(added_geom.name)
    if not added:
        raise HandVisualError(f"{hands_path} has no mesh geoms to draw")
    return added


def verify_visual_hands(model, geom_names: list[str]) -> None:
    """Fail loudly if the drawn hands could ever influence physics."""
    import mujoco

    wrist_bodies = {
        model.body(WRIST_BODY.format(side=side)).id for side in HAND_SIDES
        if model.body(WRIST_BODY.format(side=side)) is not None
    }
    for name in geom_names:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id < 0:
            raise HandVisualError(f"hand visual geom {name!r} is missing from the compiled model")
        if model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]:
            raise HandVisualError(
                f"hand visual geom {name!r} became colliding "
                f"(contype={model.geom_contype[geom_id]}, conaffinity={model.geom_conaffinity[geom_id]})"
            )
        if int(model.geom_bodyid[geom_id]) not in wrist_bodies:
            raise HandVisualError(f"hand visual geom {name!r} is not attached to a wrist body")
