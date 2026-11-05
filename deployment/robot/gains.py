"""Control gains and diagnostic thresholds for the onboard G1 controller.

This module only supplies numbers. It performs no checks on measured state and
never commands anything, so it is shared by the teleoperation controller and the
read-only twin without either influencing the other.

Per-joint gains, action scale and the default pose come from the same
``robot_parameters`` source that produced the exported policy, so the hardware
loop uses the trained actuator constants rather than a second hand-maintained
copy. A profile file may override them, and may optionally pin the exact policy
file by SHA256. Fixed standing preparation and policy handover durations are
explicit transition parameters; steady-state policy output stays unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

JOINT_COUNT = 29
DEFAULT_BASE_IMU = "lowstate_base_imu"
LEGACY_BASE_IMU = "torso_as_pelvis"
DEFAULT_DAMPING_KD = 2.0


class PreparationMode(str, Enum):
    """Finite startup interpolation contracts understood by the controller."""

    MEASURED_Q_LINEAR = "measured_q_linear"
    FROZEN_ORIGIN_SMOOTHSTEP = "frozen_origin_smoothstep"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _joint_vector(value: Any, name: str, *, fill: np.ndarray | None = None) -> np.ndarray:
    """Accept one scalar broadcast to 29 joints, or an explicit 29-value array."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    if isinstance(value, (int, float)):
        numbers = np.full(JOINT_COUNT, float(value), dtype=np.float64)
        source = "scalar"
    else:
        numbers = np.asarray(value, dtype=np.float64)
        if numbers.shape != (JOINT_COUNT,):
            raise ValueError(f"{name} must be a scalar or exactly {JOINT_COUNT} numbers")
        source = "array"
    if fill is not None:
        numbers = np.where(np.isfinite(numbers), numbers, fill)
    if not np.isfinite(numbers).all():
        raise ValueError(f"{name} must contain only finite numbers ({source})")
    return numbers


def _positive_number(profile: dict, key: str, default: float) -> float:
    if key not in profile:
        return float(default)
    value = profile[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{key} must be a finite positive number")
    return number


def _nonnegative_number(profile: dict, key: str, default: float) -> float:
    value = profile.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite nonnegative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{key} must be a finite nonnegative number")
    return number


def _boolean(profile: dict, key: str, default: bool) -> bool:
    value = profile.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _canonical_value(profile: dict, canonical: str, aliases: tuple[str, ...], default: Any,
                     migrations: list[dict[str, str]]) -> Any:
    """Read one canonical key, accepting one unambiguous legacy spelling."""
    present = [key for key in (canonical, *aliases) if key in profile]
    if len(present) > 1:
        raise ValueError(
            f"Conflicting profile keys for {canonical}: {', '.join(present)}; use only {canonical}"
        )
    if not present:
        return default
    key = present[0]
    if key != canonical:
        migrations.append({"from": key, "to": canonical})
    return profile[key]


@dataclass(frozen=True)
class ControllerGains:
    """Immutable numeric configuration for one run."""

    kp: np.ndarray
    kd: np.ndarray
    damping_kd: np.ndarray
    torque_limit: np.ndarray
    velocity_limit: np.ndarray
    position_lower: np.ndarray
    position_upper: np.ndarray
    default_joint_position: np.ndarray
    action_scale: np.ndarray
    sensor_to_policy_base_wxyz: np.ndarray
    lowstate_base_imu: str
    maximum_temperature: float
    maximum_tilt_error: float
    state_timeout_ms: float
    inference_timeout_ms: float
    preparation_seconds: float
    reentry_seconds: float
    shutdown_seconds: float
    maximum_start_position_error: float
    standing_joint_position: np.ndarray
    preparation_mode: PreparationMode
    policy_blend_seconds: float
    startup_admission_enabled: bool
    stand_hold_seconds: float
    stand_max_position_error: float
    stand_max_velocity: float
    stand_max_tilt_radians: float
    policy_stability_seconds: float
    policy_stability_max_velocity: float
    policy_stability_max_tilt_radians: float
    policy_sha256: str | None = None
    provenance: dict = field(default_factory=dict)

    @property
    def sensor_to_pelvis_wxyz(self) -> np.ndarray:
        """Compatibility accessor; profiles should use sensor_to_policy_base_wxyz."""
        return self.sensor_to_policy_base_wxyz

    @property
    def imu_frame(self) -> str:
        """Compatibility accessor; profiles should use lowstate_base_imu."""
        return self.lowstate_base_imu

    @classmethod
    def load(cls, mjcf: str | Path, profile_path: str | Path | None = None,
             *, policy_path: str | Path | None = None) -> "ControllerGains":
        """Build gains from the MJCF and an optional JSON profile override."""
        from deployment.common.contract import robot_parameters

        mjcf_path = Path(mjcf).expanduser().resolve(strict=True)
        parameters = robot_parameters(mjcf_path)
        profile: dict = {}
        profile_source = None
        if profile_path is not None:
            profile_source = Path(profile_path).expanduser().resolve(strict=True)
            profile = json.loads(profile_source.read_text(encoding="utf-8"))
            if not isinstance(profile, dict):
                raise ValueError("Gains profile must be a JSON object")
            version = profile.get("schema_version", 1)
            if version != 1:
                raise ValueError(f"Unsupported gains profile schema_version: {version!r}")

        migrations: list[dict[str, str]] = []
        # The policy base IMU is LowState.imu_state from rt/lowstate; no secondary
        # IMU selection or articulated waist compensation is applied here.
        lowstate_base_imu = _canonical_value(
            profile, "lowstate_base_imu", ("imu_frame",), DEFAULT_BASE_IMU, migrations,
        )
        if lowstate_base_imu == LEGACY_BASE_IMU:
            migrations.append({"from": LEGACY_BASE_IMU, "to": DEFAULT_BASE_IMU})
            lowstate_base_imu = DEFAULT_BASE_IMU
        if lowstate_base_imu != DEFAULT_BASE_IMU:
            raise ValueError(
                f"lowstate_base_imu must be {DEFAULT_BASE_IMU!r} for this controller; "
                f"got {lowstate_base_imu!r}"
            )
        calibration = np.asarray(_canonical_value(
            profile, "sensor_to_policy_base_wxyz", ("sensor_to_pelvis_wxyz",),
            [1.0, 0.0, 0.0, 0.0], migrations,
        ), dtype=np.float64)
        if calibration.shape != (4,):
            raise ValueError("sensor_to_policy_base_wxyz must contain exactly four wxyz values")
        norm = float(np.linalg.norm(calibration))
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-4:
            raise ValueError("sensor_to_policy_base_wxyz must be a normalized quaternion")

        mode_value = profile.get(
            "preparation_mode", PreparationMode.FROZEN_ORIGIN_SMOOTHSTEP.value,
        )
        try:
            preparation_mode = PreparationMode(mode_value)
        except (TypeError, ValueError) as error:
            choices = ", ".join(mode.value for mode in PreparationMode)
            raise ValueError(f"preparation_mode must be one of: {choices}") from error

        expected_policy = profile.get("policy_sha256")
        if expected_policy is not None:
            if not isinstance(expected_policy, str) or len(expected_policy) != 64:
                raise ValueError("policy_sha256 must be a 64-character hex digest")
            if policy_path is None:
                raise ValueError("policy_sha256 requires --policy so it can be verified")
            actual = _sha256(Path(policy_path).expanduser().resolve(strict=True))
            if actual.lower() != expected_policy.lower():
                raise ValueError(
                    f"policy_sha256 mismatch: profile pins {expected_policy}, policy file is {actual}"
                )

        kp = _joint_vector(profile["kp"], "kp") if "kp" in profile else np.asarray(
            parameters["kp"], dtype=np.float64)
        kd = _joint_vector(profile["kd"], "kd") if "kd" in profile else np.asarray(
            parameters["kd"], dtype=np.float64)
        torque_limit = (_joint_vector(profile["torque_limit"], "torque_limit")
                        if "torque_limit" in profile
                        else np.asarray(parameters["effort_limit"], dtype=np.float64))
        velocity_limit = (_joint_vector(profile["velocity_limit"], "velocity_limit")
                          if "velocity_limit" in profile
                          else np.asarray(parameters["velocity_limit"], dtype=np.float64))
        position_lower = (_joint_vector(profile["position_lower"], "position_lower")
                          if "position_lower" in profile
                          else np.asarray(parameters["joint_lower"], dtype=np.float64))
        position_upper = (_joint_vector(profile["position_upper"], "position_upper")
                          if "position_upper" in profile
                          else np.asarray(parameters["joint_upper"], dtype=np.float64))
        damping_kd = (_joint_vector(profile["damping_kd"], "damping_kd")
                      if "damping_kd" in profile
                      else np.full(JOINT_COUNT, DEFAULT_DAMPING_KD, dtype=np.float64))

        for name, values in (("velocity_limit", velocity_limit), ("torque_limit", torque_limit),
                             ("damping_kd", damping_kd)):
            if np.any(values <= 0):
                raise ValueError(f"{name} must be strictly positive")
        if np.any(position_lower >= position_upper):
            raise ValueError("position_lower must be strictly less than position_upper")
        standing_position = _joint_vector(
            profile.get("standing_joint_position", parameters["default_joint_position"]),
            "standing_joint_position",
        )
        if np.any(standing_position < position_lower) or np.any(standing_position > position_upper):
            raise ValueError("standing_joint_position must lie within the configured joint ranges")

        return cls(
            kp=kp, kd=kd, damping_kd=damping_kd, torque_limit=torque_limit,
            velocity_limit=velocity_limit, position_lower=position_lower,
            position_upper=position_upper,
            default_joint_position=np.asarray(parameters["default_joint_position"], dtype=np.float64),
            action_scale=np.asarray(parameters["action_scale"], dtype=np.float64),
            sensor_to_policy_base_wxyz=calibration, lowstate_base_imu=lowstate_base_imu,
            maximum_temperature=_positive_number(profile, "maximum_temperature", 70.0),
            maximum_tilt_error=_positive_number(profile, "maximum_tilt_error", 0.6),
            state_timeout_ms=_positive_number(profile, "state_timeout_ms", 100.0),
            inference_timeout_ms=_positive_number(profile, "inference_timeout_ms", 20.0),
            preparation_seconds=_positive_number(profile, "preparation_seconds", 3.0),
            reentry_seconds=_positive_number(profile, "reentry_seconds", 2.0),
            shutdown_seconds=_positive_number(profile, "shutdown_seconds", 0.2),
            maximum_start_position_error=_positive_number(
                profile, "maximum_start_position_error", 0.35),
            standing_joint_position=standing_position,
            preparation_mode=preparation_mode,
            policy_blend_seconds=_nonnegative_number(profile, "policy_blend_seconds", 2.0),
            startup_admission_enabled=_boolean(profile, "startup_admission_enabled", False),
            stand_hold_seconds=_nonnegative_number(profile, "stand_hold_seconds", 1.0),
            stand_max_position_error=_positive_number(profile, "stand_max_position_error", 0.1),
            stand_max_velocity=_positive_number(profile, "stand_max_velocity", 0.5),
            stand_max_tilt_radians=_positive_number(
                profile, "stand_max_tilt_radians", math.radians(10.0)),
            policy_stability_seconds=_positive_number(
                profile, "policy_stability_seconds", 3.0),
            policy_stability_max_velocity=_positive_number(
                profile, "policy_stability_max_velocity", 1.0),
            policy_stability_max_tilt_radians=_positive_number(
                profile, "policy_stability_max_tilt_radians", math.radians(8.0)),
            policy_sha256=None if expected_policy is None else expected_policy.lower(),
            provenance={
                "mjcf": str(mjcf_path),
                "mjcf_sha256": _sha256(mjcf_path),
                "profile": None if profile_source is None else str(profile_source),
                "profile_sha256": None if profile_source is None else _sha256(profile_source),
                "gain_overrides": sorted(
                    key for key in ("kp", "kd", "damping_kd", "torque_limit", "velocity_limit",
                                    "position_lower", "position_upper")
                    if key in profile
                ),
                "profile_migrations": migrations,
            },
        )

    def describe(self) -> dict:
        """Compact JSON-safe summary for logs and the twin status page."""
        return {
            "lowstate_base_imu": self.lowstate_base_imu,
            "sensor_to_policy_base_wxyz": self.sensor_to_policy_base_wxyz.tolist(),
            "maximum_temperature": self.maximum_temperature,
            "maximum_tilt_error": self.maximum_tilt_error,
            "state_timeout_ms": self.state_timeout_ms,
            "inference_timeout_ms": self.inference_timeout_ms,
            "preparation_seconds": self.preparation_seconds,
            "standing_joint_position": self.standing_joint_position.tolist(),
            "preparation_mode": self.preparation_mode.value,
            "policy_blend_seconds": self.policy_blend_seconds,
            "startup_admission_enabled": self.startup_admission_enabled,
            "stand_hold_seconds": self.stand_hold_seconds,
            "stand_max_position_error": self.stand_max_position_error,
            "stand_max_velocity": self.stand_max_velocity,
            "stand_max_tilt_radians": self.stand_max_tilt_radians,
            "policy_stability_seconds": self.policy_stability_seconds,
            "policy_stability_max_velocity": self.policy_stability_max_velocity,
            "policy_stability_max_tilt_radians": self.policy_stability_max_tilt_radians,
            "reentry_seconds": self.reentry_seconds,
            "shutdown_seconds": self.shutdown_seconds,
            "maximum_start_position_error": self.maximum_start_position_error,
            "policy_sha256": self.policy_sha256,
            "hardware_pd_source": ("profile_override" if any(
                key in self.provenance.get("gain_overrides", []) for key in ("kp", "kd"))
                else "training_baseline"),
            "policy_action_scale_source": "deployment.common.contract.robot_parameters",
            "kp": self.kp.tolist(),
            "kd": self.kd.tolist(),
            "torque_limit": self.torque_limit.tolist(),
            "default_joint_position": self.default_joint_position.tolist(),
            "action_scale": self.action_scale.tolist(),
            **self.provenance,
        }
