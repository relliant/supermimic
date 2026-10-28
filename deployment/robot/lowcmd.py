"""``LowCmd`` construction and the 500 Hz command writer.

Field usage matches ``send()`` in ``deployment/native/src/sdk2.cpp`` exactly:
``mode_pr = 0``, ``mode_machine`` copied from the measured state, ``mode = 1`` for
the 29 body motors with ``dq = 0`` and ``tau = 0``, and slots 29..34 left at their
zero initialisation so hand motors are never commanded. The CRC covers the same
bytes the vendor controller validates.

The published target is exactly ``q0 + action_scale * action``. There is no
position clamp, rate limit or ``[-1, 1]`` clipping anywhere in this path.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading
import time

import numpy as np

from deployment.robot.lowstate import JOINT_COUNT, message_crc
from deployment.robot.safety import damping_gains

COMMAND_PERIOD = 0.002


def default_command_factory():
    """Create an empty HG ``LowCmd_``; imported lazily so tests need no SDK."""
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_

    return unitree_hg_msg_dds__LowCmd_()


def build_low_command(*, position, mode_machine: int, kp, kd, factory=None):
    """Build one fully populated, CRC-signed command message."""
    message = (factory or default_command_factory)()
    message.mode_pr = 0
    message.mode_machine = int(mode_machine)
    for joint in range(JOINT_COUNT):
        motor = message.motor_cmd[joint]
        motor.mode = 1
        motor.q = float(position[joint])
        motor.dq = 0.0
        motor.tau = 0.0
        motor.kp = float(kp[joint])
        motor.kd = float(kd[joint])
    # Slots JOINT_COUNT..MOTOR_SLOT_COUNT-1 keep mode 0: no hand commands.
    message.crc = message_crc(message)
    return message


@dataclass(frozen=True)
class TargetCommand:
    """One policy-produced joint target, with its production timestamp."""

    position: np.ndarray
    computed_at: float

    def age_seconds(self, *, now: float | None = None) -> float:
        return (time.monotonic() if now is None else now) - self.computed_at


class CommandMailbox:
    """Latest-target hand-off between the 50 Hz policy loop and the 500 Hz writer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._command: TargetCommand | None = None
        self._stores = 0

    def store(self, position, *, now: float | None = None) -> TargetCommand:
        command = TargetCommand(
            position=np.array(position, dtype=np.float64, copy=True),
            computed_at=time.monotonic() if now is None else float(now),
        )
        with self._lock:
            self._command = command
            self._stores += 1
        return command

    def load(self) -> TargetCommand | None:
        with self._lock:
            return self._command

    @property
    def stores(self) -> int:
        with self._lock:
            return self._stores


class LowCommandWriter:
    """Publish the latest target at 500 Hz on a thread with its own deadline.

    No freshness, tilt, torque or temperature condition stops publication, and no
    check can end a control phase. The only additional command this class ever
    sends is the operator-requested damping ramp on ``stop``.
    """

    def __init__(self, publish, gains, *, mailbox: CommandMailbox | None = None,
                 snapshot_supplier=None, period: float = COMMAND_PERIOD,
                 max_lateness: float = 0.02, factory=None,
                 clock=time.monotonic, sleep=time.sleep) -> None:
        if not callable(publish):
            raise ValueError("publish must be callable")
        if not math.isfinite(period) or period <= 0:
            raise ValueError("period must be finite and positive")
        self.publish = publish
        self.gains = gains
        self.mailbox = mailbox if mailbox is not None else CommandMailbox()
        self.snapshot_supplier = snapshot_supplier
        self.period = float(period)
        self.max_lateness = float(max_lateness)
        self.factory = factory or default_command_factory
        self._clock = clock
        self._sleep = sleep
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.sends = 0
        self.periods_late = 0
        self.max_interval = 0.0
        self.intervals: deque[float] = deque(maxlen=4000)
        self.damping_sends = 0
        self.damping_skipped = False

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Writer already started")
        self._thread = threading.Thread(target=self._run, name="lowcmd-writer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Request a stop, run the damping ramp, and join the writer."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0 + self.gains.shutdown_seconds)
            self._thread = None

    # -- loop --------------------------------------------------------------
    def _run(self) -> None:
        deadline = self._clock()
        previous_send: float | None = None
        while not self._stop.is_set():
            command = self.mailbox.load()
            if command is not None:
                snapshot = self.snapshot_supplier() if self.snapshot_supplier else None
                mode_machine = 0 if snapshot is None else snapshot.mode_machine
                self.publish(build_low_command(
                    position=command.position, mode_machine=mode_machine,
                    kp=self.gains.kp, kd=self.gains.kd, factory=self.factory,
                ))
                sent_at = self._clock()
                with self._lock:
                    self.sends += 1
                    if previous_send is not None:
                        interval = sent_at - previous_send
                        self.intervals.append(interval)
                        self.max_interval = max(self.max_interval, interval)
                previous_send = sent_at
            deadline += self.period
            now = self._clock()
            if now - deadline > self.max_lateness:
                # Resynchronise instead of replaying a burst of missed periods.
                with self._lock:
                    self.periods_late += 1
                deadline = now
            self._sleep(max(0.0, deadline - self._clock()))
        self._damping_phase()

    def _damping_phase(self) -> None:
        """Bounded damping using only fresh, finite feedback."""
        if self.mailbox.load() is None:
            return
        end_at = self._clock() + self.gains.shutdown_seconds
        timeout = self.gains.state_timeout_ms / 1000.0
        while self._clock() < end_at:
            snapshot = self.snapshot_supplier() if self.snapshot_supplier else None
            if snapshot is None or snapshot.age_seconds(now=self._clock()) > timeout:
                self.damping_skipped = True
                return
            if not (np.isfinite(snapshot.joint_velocity).all()
                    and np.isfinite(snapshot.joint_position).all()):
                self.damping_skipped = True
                return
            kp, kd = damping_gains(snapshot.joint_velocity, self.gains)
            self.publish(build_low_command(
                position=np.zeros(JOINT_COUNT), mode_machine=snapshot.mode_machine,
                kp=kp, kd=kd, factory=self.factory,
            ))
            with self._lock:
                self.damping_sends += 1
            self._sleep(self.period)

    # -- reporting ---------------------------------------------------------
    def statistics(self) -> dict:
        with self._lock:
            intervals = np.fromiter(self.intervals, dtype=np.float64)
            percentile = float(np.percentile(intervals, 99)) if intervals.size > 1 else None
            return {
                "sends": self.sends,
                "damping_sends": self.damping_sends,
                "damping_skipped": self.damping_skipped,
                "periods_late": self.periods_late,
                "max_interval_seconds": self.max_interval,
                "p99_interval_seconds": percentile,
                "target_period_seconds": self.period,
            }
