"""Pure diagnostics for the onboard twin and teleoperation controller.

Everything here is a *measurement*. The returned structure is displayed on the
twin page and written to metrics; it never changes a control target, never ends a
phase, never publishes, and never raises on unusual data values. Whether a
reported excursion matters is the operator's decision.

Only programming errors (a payload of the wrong width) raise, because continuing
with a misaligned vector would silently attribute one joint's numbers to another.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from deployment.robot.alignment import tilt_angle_radians

JOINT_COUNT = 29


def _vector(value, name: str) -> np.ndarray:
    numbers = np.array(value, dtype=np.float64, copy=True)
    if numbers.shape != (JOINT_COUNT,):
        raise ValueError(f"{name} must have exactly {JOINT_COUNT} values")
    return numbers


def _quaternion(value, name: str) -> np.ndarray:
    numbers = np.array(value, dtype=np.float64, copy=True)
    if numbers.shape != (4,):
        raise ValueError(f"{name} must have exactly 4 wxyz values")
    return numbers


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Elementwise ratio that stays finite when a denominator is unusable."""
    safe = np.where(denominator > 0, denominator, 1.0)
    return numerator / safe


def _finite_max(values: np.ndarray) -> float:
    with np.errstate(invalid="ignore"):
        finite = values[np.isfinite(values)]
    return float(np.max(finite)) if finite.size else float("nan")


def _json_number(value: float) -> float | None:
    """Non-finite measurements must not break the JSON status writer."""
    return float(value) if math.isfinite(value) else None


@dataclass(frozen=True)
class Diagnostics:
    """All measured quantities, plus the indices that cross a configured threshold."""

    position_exceeded: np.ndarray
    velocity_ratio: np.ndarray
    torque_ratio: np.ndarray
    temperature: np.ndarray
    motorstate: np.ndarray
    tracking_error: np.ndarray
    position_exceeded_joints: tuple[int, ...]
    velocity_exceeded_joints: tuple[int, ...]
    torque_exceeded_joints: tuple[int, ...]
    temperature_exceeded_joints: tuple[int, ...]
    motorstate_fault_joints: tuple[int, ...]
    maximum_position_exceeded: float
    maximum_velocity_ratio: float
    maximum_torque_ratio: float
    maximum_temperature: float
    maximum_tracking_error: float
    tilt_error_radians: float | None
    tilt_limit_radians: float
    state_age_seconds: float | None
    state_timeout_seconds: float
    inference_seconds: float | None
    inference_budget_seconds: float
    discarded_ticks: int

    def to_dict(self) -> dict:
        """JSON-safe projection; every NumPy value becomes a plain Python number."""
        return {
            "position_exceeded": [_json_number(value) for value in self.position_exceeded],
            "velocity_ratio": [_json_number(value) for value in self.velocity_ratio],
            "torque_ratio": [_json_number(value) for value in self.torque_ratio],
            "temperature": [_json_number(value) for value in self.temperature],
            "motorstate": self.motorstate.tolist(),
            "tracking_error": [_json_number(value) for value in self.tracking_error],
            "position_exceeded_joints": list(self.position_exceeded_joints),
            "velocity_exceeded_joints": list(self.velocity_exceeded_joints),
            "torque_exceeded_joints": list(self.torque_exceeded_joints),
            "temperature_exceeded_joints": list(self.temperature_exceeded_joints),
            "motorstate_fault_joints": list(self.motorstate_fault_joints),
            "maximum_position_exceeded": _json_number(self.maximum_position_exceeded),
            "maximum_velocity_ratio": _json_number(self.maximum_velocity_ratio),
            "maximum_torque_ratio": _json_number(self.maximum_torque_ratio),
            "maximum_temperature": _json_number(self.maximum_temperature),
            "maximum_tracking_error": _json_number(self.maximum_tracking_error),
            "tilt_error_radians": (None if self.tilt_error_radians is None
                                   else _json_number(self.tilt_error_radians)),
            "tilt_limit_radians": self.tilt_limit_radians,
            "state_age_seconds": (None if self.state_age_seconds is None
                                  else _json_number(self.state_age_seconds)),
            "state_timeout_seconds": self.state_timeout_seconds,
            "inference_seconds": (None if self.inference_seconds is None
                                  else _json_number(self.inference_seconds)),
            "inference_budget_seconds": self.inference_budget_seconds,
            "discarded_ticks": self.discarded_ticks,
            "any_position_exceeded": bool(self.position_exceeded_joints),
            "any_velocity_exceeded": bool(self.velocity_exceeded_joints),
            "any_torque_exceeded": bool(self.torque_exceeded_joints),
            "any_temperature_exceeded": bool(self.temperature_exceeded_joints),
            "any_motorstate_fault": bool(self.motorstate_fault_joints),
            "any_tilt_exceeded": (self.tilt_error_radians is not None
                                  and self.tilt_error_radians > self.tilt_limit_radians),
            "state_age_exceeded": (self.state_age_seconds is not None
                                   and self.state_age_seconds > self.state_timeout_seconds),
            "inference_over_budget": (self.inference_seconds is not None
                                      and self.inference_seconds > self.inference_budget_seconds),
        }


def diagnose(*, joint_position, joint_velocity, temperature, motorstate, gains,
             target_position=None, root_quaternion_wxyz=None,
             reference_quaternion_wxyz=None, state_age_seconds: float | None = None,
             inference_seconds: float | None = None, discarded_ticks: int = 0) -> Diagnostics:
    """Measure one instant; inputs are copied and never modified."""
    position = _vector(joint_position, "joint_position")
    velocity = _vector(joint_velocity, "joint_velocity")
    motor_temperature = np.array(temperature, dtype=np.float64, copy=True)
    if motor_temperature.shape != (JOINT_COUNT,):
        raise ValueError(f"temperature must have exactly {JOINT_COUNT} values")
    motor_state = np.array(motorstate, dtype=np.float64, copy=True)
    if motor_state.shape != (JOINT_COUNT,):
        raise ValueError(f"motorstate must have exactly {JOINT_COUNT} values")

    with np.errstate(invalid="ignore"):
        above = np.where(position > gains.position_upper, position - gains.position_upper, 0.0)
        below = np.where(position < gains.position_lower, gains.position_lower - position, 0.0)
        position_exceeded = np.maximum(above, below)

    velocity_ratio = np.abs(_ratio(velocity, np.asarray(gains.velocity_limit, dtype=np.float64)))

    if target_position is None:
        # No command exists yet (twin before a session, or shadow without a target).
        torque_ratio = np.zeros(JOINT_COUNT, dtype=np.float64)
        tracking_error = np.zeros(JOINT_COUNT, dtype=np.float64)
    else:
        target = _vector(target_position, "target_position")
        with np.errstate(invalid="ignore"):
            predicted_torque = (np.asarray(gains.kp, dtype=np.float64) * (target - position)
                                - np.asarray(gains.kd, dtype=np.float64) * velocity)
            tracking_error = position - target
        torque_ratio = _ratio(np.abs(predicted_torque), np.asarray(gains.torque_limit, dtype=np.float64))

    tilt_error = None
    if root_quaternion_wxyz is not None and reference_quaternion_wxyz is not None:
        robot_quaternion = _quaternion(root_quaternion_wxyz, "root_quaternion_wxyz")
        reference_quaternion = _quaternion(reference_quaternion_wxyz, "reference_quaternion_wxyz")
        try:
            tilt_error = tilt_angle_radians(robot_quaternion, reference_quaternion)
        except ValueError:
            # A degenerate measured or reference quaternion is itself reported
            # through the state/CRC diagnostics; do not raise from a display path.
            tilt_error = None

    return Diagnostics(
        position_exceeded=position_exceeded,
        velocity_ratio=velocity_ratio,
        torque_ratio=torque_ratio,
        temperature=motor_temperature,
        motorstate=motor_state,
        tracking_error=tracking_error,
        position_exceeded_joints=tuple(int(index) for index in np.flatnonzero(position_exceeded > 0)),
        velocity_exceeded_joints=tuple(int(index) for index in np.flatnonzero(velocity_ratio > 1)),
        torque_exceeded_joints=tuple(int(index) for index in np.flatnonzero(torque_ratio > 1)),
        temperature_exceeded_joints=tuple(
            int(index) for index in np.flatnonzero(motor_temperature >= gains.maximum_temperature)),
        motorstate_fault_joints=tuple(int(index) for index in np.flatnonzero(motor_state != 0)),
        maximum_position_exceeded=_finite_max(position_exceeded),
        maximum_velocity_ratio=_finite_max(velocity_ratio),
        maximum_torque_ratio=_finite_max(torque_ratio),
        maximum_temperature=_finite_max(motor_temperature),
        maximum_tracking_error=_finite_max(np.abs(tracking_error)),
        tilt_error_radians=tilt_error,
        tilt_limit_radians=float(gains.maximum_tilt_error),
        state_age_seconds=None if state_age_seconds is None else float(state_age_seconds),
        state_timeout_seconds=float(gains.state_timeout_ms) / 1000.0,
        inference_seconds=None if inference_seconds is None else float(inference_seconds),
        inference_budget_seconds=float(gains.inference_timeout_ms) / 1000.0,
        discarded_ticks=int(discarded_ticks),
    )


def damping_gains(joint_velocity, gains) -> tuple[np.ndarray, np.ndarray]:
    """Damping-only PD for the operator stop path.

    ``kd`` is saturated by the current speed so the resulting damping torque stays
    inside the per-joint torque limit, mirroring the native writer. This is the
    deliberate, operator-initiated shutdown command only.
    """
    velocity = _vector(joint_velocity, "joint_velocity")
    with np.errstate(invalid="ignore", divide="ignore"):
        saturated = np.asarray(gains.torque_limit, dtype=np.float64) / np.maximum(0.01, np.abs(velocity))
    kd = np.minimum(np.asarray(gains.damping_kd, dtype=np.float64), saturated)
    kd = np.where(np.isfinite(kd), kd, 0.0)
    return np.zeros(JOINT_COUNT, dtype=np.float64), kd


def summarize(diagnostics: Diagnostics) -> str:
    """One-line log summary; never used for control decisions."""
    parts = [
        f"tilt={_format(diagnostics.tilt_error_radians)}/{diagnostics.tilt_limit_radians:.2f}",
        f"torque_max={diagnostics.maximum_torque_ratio:.2f}",
        f"velocity_max={diagnostics.maximum_velocity_ratio:.2f}",
        f"temperature_max={diagnostics.maximum_temperature:.1f}",
        f"state_age={_format(diagnostics.state_age_seconds)}",
        f"inference={_format(diagnostics.inference_seconds)}",
        f"discarded={diagnostics.discarded_ticks}",
    ]
    for label, indices in (("position", diagnostics.position_exceeded_joints),
                           ("velocity", diagnostics.velocity_exceeded_joints),
                           ("torque", diagnostics.torque_exceeded_joints),
                           ("temperature", diagnostics.temperature_exceeded_joints),
                           ("motorstate", diagnostics.motorstate_fault_joints)):
        if indices:
            parts.append(f"{label}_joints={list(indices)}")
    return " ".join(parts)


def _format(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    return f"{value:.3f}"
