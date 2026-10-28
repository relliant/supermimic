"""Fixed initial-yaw reference alignment, mirroring the native runtime.

The reference clip and the robot have unrelated world headings, so the first
reference frame of a session is rotated by the yaw difference once. The offset is
never recomputed, because a moving offset would silently rotate the policy's
orientation input (and the tilt diagnostic) every frame.

Quaternions are wxyz; rotation matrices act on column vectors, matching
``supermimic/rotations.py`` and ``deployment/native/src/runtime.cpp``.
"""

from __future__ import annotations

import math

import numpy as np


def normalize_quaternion_wxyz(quaternion: np.ndarray) -> np.ndarray:
    values = np.asarray(quaternion, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("Quaternion must be finite and have nonzero norm")
    return values / norm


def quaternion_to_rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = normalize_quaternion_wxyz(quaternion)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_radians(quaternion: np.ndarray) -> float:
    """Heading of a wxyz quaternion, from the projected body x axis."""
    rotation = quaternion_to_rotation_wxyz(quaternion)
    return math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))


def multiply_quaternion_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = np.asarray(left, dtype=np.float64)
    rw, rx, ry, rz = np.asarray(right, dtype=np.float64)
    return np.array([
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    ])


class ReferenceAlignment:
    """Apply one fixed yaw offset for the whole lifetime of a session."""

    def __init__(self, initial_reference_quaternion_wxyz: np.ndarray,
                 initial_robot_quaternion_wxyz: np.ndarray) -> None:
        self.reference_yaw = yaw_radians(initial_reference_quaternion_wxyz)
        self.robot_yaw = yaw_radians(initial_robot_quaternion_wxyz)
        offset = self.robot_yaw - self.reference_yaw
        half = 0.5 * offset
        self.offset_quaternion_wxyz = np.array(
            [math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64,
        )

    @property
    def offset_radians(self) -> float:
        return self.robot_yaw - self.reference_yaw

    def align(self, reference_quaternion_wxyz: np.ndarray) -> np.ndarray:
        rotated = multiply_quaternion_wxyz(self.offset_quaternion_wxyz, reference_quaternion_wxyz)
        return normalize_quaternion_wxyz(rotated).astype(np.float32)


def align_reference_yaw(reference_quaternion_wxyz: np.ndarray,
                        initial_robot_quaternion_wxyz: np.ndarray) -> np.ndarray:
    """One-shot form of ``ReferenceAlignment`` for the single reference frame."""
    return ReferenceAlignment(reference_quaternion_wxyz, initial_robot_quaternion_wxyz).align(
        reference_quaternion_wxyz
    )


def tilt_angle_radians(robot_quaternion_wxyz: np.ndarray,
                       reference_quaternion_wxyz: np.ndarray) -> float:
    """Reference-relative tilt, exactly as ``checkTilt`` in the native runtime.

    Each body's world up axis is expressed in its own frame and the two are
    compared, so a common heading does not contribute to the angle.
    """
    robot_rotation = quaternion_to_rotation_wxyz(robot_quaternion_wxyz)
    reference_rotation = quaternion_to_rotation_wxyz(reference_quaternion_wxyz)
    world_up = np.array([0.0, 0.0, 1.0])
    cosine = float(np.dot(robot_rotation.T @ world_up, reference_rotation.T @ world_up))
    return math.acos(min(1.0, max(-1.0, cosine)))
