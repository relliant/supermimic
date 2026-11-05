"""HG ``LowState`` decoding, CRC and read-only monitoring.

The CRC mirrors ``messageCrc`` in ``deployment/native/src/sdk2.cpp``: the SDK's
word-wise, non-reflected CRC32 over every 4-byte word except the trailing CRC
field, computed on the same little-endian packed layout the vendor uses. The
vendor's compiled implementation is preferred when it is importable, so the
checksum on the robot is bit-identical to the one the stock controller validates;
a pure-Python packer produces the same value when the native library is absent
(desktop tests, and any host where the SDK was built without its .so).

Everything in this module is receive-only. No publisher object is created here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import struct
import threading
import time

import numpy as np

JOINT_COUNT = 29
MOTOR_SLOT_COUNT = 35
CRC_POLYNOMIAL = 0x04C11DB7
LOWSTATE_TOPIC = "rt/lowstate"
LOWCMD_TOPIC = "rt/lowcmd"

# Byte layouts taken verbatim from unitree_sdk2py/utils/crc.py. The trailing CRC
# word is included in the pack but excluded from the checksum range below.
_LOWSTATE_FORMAT = "<2I2B2xI" + "13fh2x" + "B3x4f2hf7I" * MOTOR_SLOT_COUNT + "40B5I"
_LOWCMD_FORMAT = "<2B2x" + "B3x5fI" * MOTOR_SLOT_COUNT + "5I"

_SDK_CRC = None
_SDK_CRC_CHECKED = False


def _pack_low_state(message) -> bytes:
    imu = message.imu_state
    values: list = [
        int(message.version[0]), int(message.version[1]),
        int(message.mode_pr), int(message.mode_machine), int(message.tick),
    ]
    values.extend(float(value) for value in imu.quaternion)
    values.extend(float(value) for value in imu.gyroscope)
    values.extend(float(value) for value in imu.accelerometer)
    values.extend(float(value) for value in imu.rpy)
    values.append(int(imu.temperature))
    for motor in message.motor_state:
        values.append(int(motor.mode))
        values.extend(float(value) for value in (motor.q, motor.dq, motor.ddq, motor.tau_est))
        values.extend(int(value) for value in motor.temperature)
        values.append(float(motor.vol))
        values.extend(int(value) for value in motor.sensor)
        values.append(int(motor.motorstate))
        values.extend(int(value) for value in motor.reserve)
    values.extend(int(value) for value in message.wireless_remote)
    values.extend(int(value) for value in message.reserve)
    values.append(int(message.crc))
    return struct.pack(_LOWSTATE_FORMAT, *values)


def _pack_low_cmd(message) -> bytes:
    values: list = [int(message.mode_pr), int(message.mode_machine)]
    for motor in message.motor_cmd:
        values.append(int(motor.mode))
        values.extend(float(value) for value in (motor.q, motor.dq, motor.tau, motor.kp, motor.kd))
        values.append(int(motor.reserve))
    values.extend(int(value) for value in message.reserve)
    values.append(int(message.crc))
    return struct.pack(_LOWCMD_FORMAT, *values)


def _checksum(payload: bytes) -> int:
    """Word-wise non-reflected CRC32 over every word but the trailing CRC field."""
    checksum = 0xFFFFFFFF
    for offset in range(0, len(payload) - 4, 4):
        word = int.from_bytes(payload[offset:offset + 4], "little")
        bit = 0x80000000
        while bit:
            if checksum & 0x80000000:
                checksum = ((checksum << 1) & 0xFFFFFFFF) ^ CRC_POLYNOMIAL
            else:
                checksum = (checksum << 1) & 0xFFFFFFFF
            if word & bit:
                checksum ^= CRC_POLYNOMIAL
            bit >>= 1
    return checksum


def _sdk_crc():
    """Return the vendor CRC helper once, or None when the SDK is unavailable."""
    global _SDK_CRC, _SDK_CRC_CHECKED
    if _SDK_CRC_CHECKED:
        return _SDK_CRC
    _SDK_CRC_CHECKED = True
    try:
        from unitree_sdk2py.utils.crc import CRC

        _SDK_CRC = CRC()
    except Exception:  # noqa: BLE001 - any import or shared-library failure falls back
        _SDK_CRC = None
    return _SDK_CRC


def crc_backend() -> str:
    """Name the active CRC implementation for logs and status pages."""
    return "unitree_sdk2py" if _sdk_crc() is not None else "python"


def message_crc(message) -> int:
    """CRC for an HG ``LowState_`` or ``LowCmd_``, matching the SDK binary."""
    typename = getattr(message, "__idl_typename__", None)
    sdk = _sdk_crc()
    if sdk is not None:
        try:
            return int(sdk.Crc(message))
        except Exception:  # noqa: BLE001 - fall through to the pure packer
            pass
    if typename == "unitree_hg.msg.dds_.LowCmd_":
        return _checksum(_pack_low_cmd(message))
    if typename == "unitree_hg.msg.dds_.LowState_":
        return _checksum(_pack_low_state(message))
    raise TypeError(f"Unsupported message type for CRC: {typename!r}")


@dataclass(frozen=True)
class RobotSnapshot:
    """One accepted measured state; immutable so readers cannot race a writer."""

    joint_position: np.ndarray
    joint_velocity: np.ndarray
    measured_torque: np.ndarray
    temperature: np.ndarray
    motorstate: np.ndarray
    root_quaternion_wxyz: np.ndarray
    angular_velocity_body: np.ndarray
    mode_pr: int
    mode_machine: int
    tick: int
    received_at: float
    accepted_index: int

    def age_seconds(self, *, now: float | None = None) -> float:
        return (time.monotonic() if now is None else now) - self.received_at


@dataclass
class MonitorCounters:
    """Transport health counters. Diagnostics only; nothing gates on them."""

    messages: int = 0
    accepted: int = 0
    crc_failures: int = 0
    non_pr_frames: int = 0
    invalid_values: int = 0
    tick_repeats: int = 0
    tick_regressions: int = 0
    tick_resets: int = 0
    machine_mode_changes: int = 0
    last_tick: int | None = None
    last_mode_machine: int | None = None
    crc_backend: str = "uninitialized"

    def to_dict(self) -> dict:
        return {
            "messages": self.messages,
            "accepted": self.accepted,
            "crc_failures": self.crc_failures,
            "non_pr_frames": self.non_pr_frames,
            "invalid_values": self.invalid_values,
            "tick_repeats": self.tick_repeats,
            "tick_regressions": self.tick_regressions,
            "tick_resets": self.tick_resets,
            "machine_mode_changes": self.machine_mode_changes,
            "last_tick": self.last_tick,
            "last_mode_machine": self.last_mode_machine,
            "crc_backend": self.crc_backend,
        }


def apply_imu_calibration(quaternion_wxyz: np.ndarray, gyroscope: np.ndarray,
                          calibration_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the fixed sensor-to-policy-base axis calibration.

    The source is ``rt/lowstate.imu_state``. The same fixed mounting rotation is
    applied to its wxyz orientation and body-frame gyro; no secondary sensor or
    waist kinematics are involved.
    """
    from deployment.robot.alignment import multiply_quaternion_wxyz, normalize_quaternion_wxyz

    calibration = np.asarray(calibration_wxyz, dtype=np.float64)
    inverse = np.array([calibration[0], -calibration[1], -calibration[2], -calibration[3]])
    world_from_pelvis = multiply_quaternion_wxyz(np.asarray(quaternion_wxyz, dtype=np.float64), inverse)
    rotation = np.array([
        [1 - 2 * (calibration[2] ** 2 + calibration[3] ** 2),
         2 * (calibration[1] * calibration[2] - calibration[0] * calibration[3]),
         2 * (calibration[1] * calibration[3] + calibration[0] * calibration[2])],
        [2 * (calibration[1] * calibration[2] + calibration[0] * calibration[3]),
         1 - 2 * (calibration[1] ** 2 + calibration[3] ** 2),
         2 * (calibration[2] * calibration[3] - calibration[0] * calibration[1])],
        [2 * (calibration[1] * calibration[3] - calibration[0] * calibration[2]),
         2 * (calibration[2] * calibration[3] + calibration[0] * calibration[1]),
         1 - 2 * (calibration[1] ** 2 + calibration[2] ** 2)],
    ])
    return (normalize_quaternion_wxyz(world_from_pelvis).astype(np.float32),
            (rotation @ np.asarray(gyroscope, dtype=np.float64)).astype(np.float32))


class LowStateMonitor:
    """Subscribe to ``rt/lowstate`` and expose the latest accepted snapshot.

    Only CRC-valid messages reach the snapshot. A wrong ``mode_pr`` is recorded in
    the counters and on the snapshot rather than rejected, so the twin can show
    it; this monitor never gates anything anyway.
    """

    def __init__(self, *, topic: str = LOWSTATE_TOPIC,
                 sensor_to_policy_base_wxyz: np.ndarray | None = None,
                 calibration_wxyz: np.ndarray | None = None) -> None:
        if sensor_to_policy_base_wxyz is not None and calibration_wxyz is not None:
            raise ValueError(
                "sensor_to_policy_base_wxyz conflicts with legacy calibration_wxyz"
            )
        calibration = (sensor_to_policy_base_wxyz
                       if sensor_to_policy_base_wxyz is not None else calibration_wxyz)
        self.topic = topic
        self.sensor_to_policy_base_wxyz = (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if calibration is None else np.asarray(calibration, dtype=np.float64)
        )
        # Attribute compatibility for callers not yet migrated to the canonical name.
        self.calibration_wxyz = self.sensor_to_policy_base_wxyz
        self._lock = threading.Lock()
        self._snapshot: RobotSnapshot | None = None
        self._counters = MonitorCounters()
        self._subscriber = None
        self._interface: str | None = None
        self._domain: int | None = None

    # -- lifecycle ---------------------------------------------------------
    def attach(self, domain: int, interface: str) -> None:
        """Create the DDS participant and the receive-only subscriber."""
        if os.environ.get("CYCLONEDDS_URI"):
            raise RuntimeError(
                "Unset CYCLONEDDS_URI; explicit interface/domain binding must not be overridden"
            )
        if isinstance(domain, bool) or not isinstance(domain, int) or not 0 <= domain <= 232:
            raise ValueError("DDS domain must be an integer in 0..232")
        if not isinstance(interface, str) or not interface:
            raise ValueError("An explicit network interface is required")
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

        ChannelFactoryInitialize(domain, interface)
        self._interface, self._domain = interface, domain
        self._subscriber = ChannelSubscriber(self.topic, LowState_)
        self._subscriber.Init(self._receive, 1)
        with self._lock:
            self._counters.crc_backend = crc_backend()

    def close(self) -> None:
        subscriber, self._subscriber = self._subscriber, None
        if subscriber is None:
            return
        try:
            subscriber.Close()
        except Exception:  # noqa: BLE001 - shutdown must not mask the caller's exit path
            pass

    # -- reads -------------------------------------------------------------
    def snapshot(self) -> RobotSnapshot | None:
        with self._lock:
            return self._snapshot

    def counters(self) -> dict:
        with self._lock:
            return self._counters.to_dict()

    def age_seconds(self, *, now: float | None = None) -> float | None:
        snapshot = self.snapshot()
        return None if snapshot is None else snapshot.age_seconds(now=now)

    # -- decode ------------------------------------------------------------
    def _receive(self, message) -> None:
        self.ingest_message(message)

    def ingest_message(self, message, *, received_at: float | None = None) -> None:
        """Decode one ``LowState_``-shaped object; separate so tests need no DDS."""
        received_at = time.monotonic() if received_at is None else float(received_at)
        try:
            valid_crc = int(message.crc) == message_crc(message)
        except Exception:  # noqa: BLE001 - a malformed sample must not kill the reader
            valid_crc = False
        with self._lock:
            self._counters.messages += 1
            if not valid_crc:
                self._counters.crc_failures += 1
                return
            snapshot = self._snapshot_from(message, received_at)
            if snapshot is None:
                self._counters.invalid_values += 1
                return
            self._track_tick(snapshot)
            if snapshot.mode_pr != 0:
                self._counters.non_pr_frames += 1
            self._counters.accepted += 1
            self._snapshot = snapshot

    def _track_tick(self, snapshot: RobotSnapshot) -> None:
        previous = self._counters.last_tick
        if previous is not None:
            delta = (snapshot.tick - previous) & 0xFFFFFFFF
            if delta == 0:
                self._counters.tick_repeats += 1
            elif delta > 0x7FFFFFFF:
                self._counters.tick_regressions += 1
            elif delta > 1000:
                # A jump far beyond a handful of missed 500 Hz frames means the
                # controller restarted its counter rather than dropping packets.
                self._counters.tick_resets += 1
        if (self._counters.last_mode_machine is not None
                and snapshot.mode_machine != self._counters.last_mode_machine):
            self._counters.machine_mode_changes += 1
        self._counters.last_tick = snapshot.tick
        self._counters.last_mode_machine = snapshot.mode_machine

    def _snapshot_from(self, message, received_at: float) -> RobotSnapshot | None:
        imu = message.imu_state
        quaternion = np.asarray(imu.quaternion, dtype=np.float64)
        gyroscope = np.asarray(imu.gyroscope, dtype=np.float64)
        if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
            return None
        if gyroscope.shape != (3,) or not np.isfinite(gyroscope).all():
            return None
        norm = float(np.linalg.norm(quaternion))
        if not math.isfinite(norm) or abs(norm - 1.0) > 0.05:
            return None

        position = np.empty(JOINT_COUNT, dtype=np.float64)
        velocity = np.empty(JOINT_COUNT, dtype=np.float64)
        torque = np.empty(JOINT_COUNT, dtype=np.float64)
        temperature = np.empty(JOINT_COUNT, dtype=np.float64)
        motor_state = np.empty(JOINT_COUNT, dtype=np.uint32)
        for index in range(JOINT_COUNT):
            motor = message.motor_state[index]
            position[index] = float(motor.q)
            velocity[index] = float(motor.dq)
            torque[index] = float(motor.tau_est)
            motor_temperature = motor.temperature
            temperature[index] = float(max(motor_temperature[0], motor_temperature[1]))
            motor_state[index] = int(motor.motorstate)
        if not (np.isfinite(position).all() and np.isfinite(velocity).all()
                and np.isfinite(torque).all() and np.isfinite(temperature).all()):
            return None

        calibrated_quaternion, calibrated_gyro = apply_imu_calibration(
            quaternion, gyroscope, self.sensor_to_policy_base_wxyz,
        )
        return RobotSnapshot(
            joint_position=position.astype(np.float32),
            joint_velocity=velocity.astype(np.float32),
            measured_torque=torque.astype(np.float32),
            temperature=temperature.astype(np.float32),
            motorstate=motor_state,
            root_quaternion_wxyz=calibrated_quaternion,
            angular_velocity_body=calibrated_gyro,
            mode_pr=int(message.mode_pr),
            mode_machine=int(message.mode_machine),
            tick=int(message.tick),
            received_at=received_at,
            accepted_index=self._counters.accepted + 1,
        )


@dataclass
class LowCommandObserver:
    """Receive-only view of our own published commands, for the twin's third column."""

    position: np.ndarray | None = None
    received_at: float | None = None
    messages: int = 0
    crc_failures: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "messages": self.messages,
                "crc_failures": self.crc_failures,
                "has_command": self.position is not None,
                "age_seconds": (None if self.received_at is None
                                else time.monotonic() - self.received_at),
            }

    def position_copy(self) -> np.ndarray | None:
        with self._lock:
            return None if self.position is None else self.position.copy()


class LowCommandSubscriber:
    """Subscribe to ``rt/lowcmd`` read-only.

    This is a separate subscriber object, never a publisher; it exists so the twin
    can display the commanded target next to the measured state.
    """

    def __init__(self, observer: LowCommandObserver, *, topic: str = LOWCMD_TOPIC) -> None:
        self.observer = observer
        self.topic = topic
        self._subscriber = None

    def attach(self) -> None:
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

        self._subscriber = ChannelSubscriber(self.topic, LowCmd_)
        self._subscriber.Init(self._receive, 1)

    def close(self) -> None:
        subscriber, self._subscriber = self._subscriber, None
        if subscriber is None:
            return
        try:
            subscriber.Close()
        except Exception:  # noqa: BLE001 - shutdown must not mask the caller's exit path
            pass

    def _receive(self, message) -> None:
        self.ingest_message(message)

    def ingest_message(self, message, *, received_at: float | None = None) -> None:
        """Decode one ``LowCmd_``-shaped object; separate so tests need no DDS."""
        received_at = time.monotonic() if received_at is None else float(received_at)
        try:
            valid_crc = int(message.crc) == message_crc(message)
        except Exception:  # noqa: BLE001 - a malformed sample must not kill the reader
            valid_crc = False
        with self.observer._lock:
            self.observer.messages += 1
            if not valid_crc:
                self.observer.crc_failures += 1
                return
            self.observer.position = np.array(
                [float(message.motor_cmd[index].q) for index in range(JOINT_COUNT)],
                dtype=np.float32,
            )
            self.observer.received_at = received_at
