"""Single-robot CPU features matching the shared torch training contract.

Avoid dozens of tiny torch dispatches contending with Python DDS callbacks.
The general/batched contract remains in common.contract; parity tests compare
every feature and history row against that implementation.
"""

from __future__ import annotations

import numpy as np

from deployment.common.contract import (
    ACTION_DIM, GOAL_FRAME_DIM, LEGACY_OBSERVATION_SCHEMA, OBSERVATION_DIM,
    observation_dim,
)


def _finite_array(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values with shape {shape}")
    return array


def _rotation_matrices(quaternions: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(quaternions, axis=-1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError("Quaternion must have nonzero norm")
    normalized = quaternions / norms
    scalar, axis_x, axis_y, axis_z = np.moveaxis(normalized, -1, 0)
    return np.stack((
        1 - 2 * (axis_y * axis_y + axis_z * axis_z),
        2 * (axis_x * axis_y - scalar * axis_z),
        2 * (axis_x * axis_z + scalar * axis_y),
        2 * (axis_x * axis_y + scalar * axis_z),
        1 - 2 * (axis_x * axis_x + axis_z * axis_z),
        2 * (axis_y * axis_z - scalar * axis_x),
        2 * (axis_x * axis_z - scalar * axis_y),
        2 * (axis_y * axis_z + scalar * axis_x),
        1 - 2 * (axis_x * axis_x + axis_y * axis_y),
    ), axis=-1).reshape(quaternions.shape[:-1] + (3, 3))


def build_observation(joint_position, joint_velocity, root_quaternion_wxyz,
                      angular_velocity_body, previous_action,
                      reference_quaternion_wxyz, default_joint_position, *,
                      schema: str = LEGACY_OBSERVATION_SCHEMA) -> np.ndarray:
    """Unscaled paper93 or legacy99 observation."""
    dimension = observation_dim(schema)
    position = _finite_array(joint_position, (ACTION_DIM,), "joint_position")
    velocity = _finite_array(joint_velocity, (ACTION_DIM,), "joint_velocity")
    angular_velocity = _finite_array(angular_velocity_body, (3,), "angular_velocity_body")
    action = _finite_array(previous_action, (ACTION_DIM,), "previous_action")
    default_position = _finite_array(default_joint_position, (ACTION_DIM,), "default_joint_position")
    quaternion = _finite_array(root_quaternion_wxyz, (4,), "root_quaternion_wxyz")
    rotation = _rotation_matrices(quaternion)
    values = [position - default_position, velocity, angular_velocity, -rotation[2], action]
    if dimension == OBSERVATION_DIM:
        reference = _finite_array(reference_quaternion_wxyz, (4,), "reference_quaternion_wxyz")
        values.append((rotation.T @ _rotation_matrices(reference))[:, :2].reshape(6))
    return np.concatenate(values)


def initialize_history(observation, history_length: int, *,
                       schema: str = LEGACY_OBSERVATION_SCHEMA) -> np.ndarray:
    dimension = observation_dim(schema)
    features = _finite_array(observation, (dimension,), "observation")
    if isinstance(history_length, bool) or not isinstance(history_length, int) or history_length < 1:
        raise ValueError("history_length must be a positive integer")
    return np.repeat(features[None], history_length, axis=0)


def update_history(history, observation, *,
                   schema: str = LEGACY_OBSERVATION_SCHEMA) -> np.ndarray:
    dimension = observation_dim(schema)
    features = _finite_array(observation, (dimension,), "observation")
    previous = np.asarray(history, dtype=np.float32)
    if (previous.ndim != 2 or previous.shape[0] < 1
            or previous.shape[1] != dimension or not np.isfinite(previous).all()):
        raise ValueError(f"history must contain finite [H, {dimension}] features")
    return np.concatenate((previous[1:], features[None]), axis=0)


def build_current_goal(reference, goal_frames: int) -> np.ndarray:
    """The first K-frame goal only, preserving supplied endpoint velocities."""
    if isinstance(goal_frames, bool) or not isinstance(goal_frames, int) or goal_frames < 1:
        raise ValueError("goal_frames must be a positive integer")
    rows = np.asarray(reference, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[0] < 1 or rows.shape[1] != 71 or not np.isfinite(rows).all():
        raise ValueError("reference must contain finite [N, 71] rows")
    rotation = _rotation_matrices(rows[:, 3:7])
    future_indices = np.minimum(np.arange(1, goal_frames + 1), len(rows) - 1)
    future = rows[future_indices]
    future_rotation = rotation[future_indices]
    heading_x, heading_y = rotation[0, 0, 0], rotation[0, 1, 0]
    heading_norm = np.sqrt(heading_x * heading_x + heading_y * heading_y + np.float32(1e-9))
    cosine, sine = heading_x / heading_norm, heading_y / heading_norm
    inverse_heading = np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]], dtype=np.float32)
    displacement = (inverse_heading @ (future[:, :3] - rows[0, :3])[..., None])[..., 0]
    orientation = (inverse_heading @ future_rotation)[..., :, :2].reshape(goal_frames, 6)
    inverse_rotation = future_rotation.transpose(0, 2, 1)
    linear_velocity = (inverse_rotation @ future[:, 65:68, None])[..., 0]
    angular_velocity = (inverse_rotation @ future[:, 68:71, None])[..., 0]
    return np.concatenate((displacement, orientation, linear_velocity, angular_velocity,
                           future[:, 7:36], future[:, 36:65] * np.float32(0.1)), axis=1).reshape(
        GOAL_FRAME_DIM * goal_frames)
