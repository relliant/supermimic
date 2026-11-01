"""Onboard Pico teleoperation: live reference -> ONNX policy -> ``rt/lowcmd``.

Design boundaries that this module deliberately keeps:

* Steady policy targets are ``q0 + action_scale * action`` without clipping.
  Startup and session transitions explicitly blend toward policy targets.
* Diagnostics from ``deployment.robot.safety`` are computed and reported but never
  end a phase, never stop publication and never send damping on their own.
* Only four things move the state machine: startup, a reference session being
  established, an operator input (Pico right A / ``q`` / Ctrl-C), and exit.
* Pause means *hold the previous motion*: the reference cursor freezes, but the
  50 Hz policy and the 500 Hz writer keep running, so the policy retains the
  feedback it needs to balance in place. There is no time limit on HOLD.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import select
import sys
import time
import uuid

import numpy as np

from deployment.common.contract import ACTION_DIM, CONTROL_DT
from deployment.robot.alignment import ReferenceAlignment
from deployment.robot.features import (
    build_current_goal, build_observation, initialize_history, update_history,
)
from deployment.robot.lowcmd import CommandMailbox, LowCommandWriter, WriterJoinTimeout
from deployment.robot.lifecycle import defer_sigint
from deployment.robot.lowstate import JOINT_COUNT
from deployment.robot.safety import diagnose, summarize
from deployment.streaming.live import LiveReferenceReceiver
from deployment.streaming.protocol import (
    packet_key, status_key,
)

PHASE_WAITING = "WAITING"
PHASE_PREPARING = "PREPARING"
PHASE_REENTRY = "REENTRY"
PHASE_TRACKING = "TRACKING"
PHASE_HOLD = "HOLD"
PHASE_STOPPED = "STOPPED"
PHASE_STANDING = "STANDING"
PHASE_STAND_HOLD = "STAND_HOLD"
PHASE_POLICY_BLEND = "POLICY_BLEND"

PHASE_ORDER = (PHASE_WAITING, PHASE_PREPARING, PHASE_REENTRY, PHASE_TRACKING,
               PHASE_HOLD, PHASE_STOPPED, PHASE_STANDING, PHASE_STAND_HOLD,
               PHASE_POLICY_BLEND)

_CONTROLLER_STATUS_WRITE = """
if redis.call('get', KEYS[1]) ~= ARGV[1] then return 0 end
redis.call('set', KEYS[2], ARGV[2], 'EX', 2)
return 1
"""
_CONTROLLER_LOCK_RELEASE = (
    "if redis.call('get', KEYS[1]) == ARGV[1] "
    "then return redis.call('del', KEYS[1]) else return 0 end"
)


class OperatorStopWatcher:
    """Terminal q/stop and s/standing-confirm lines; no implicit confirmation."""

    def __init__(self, stream=None, enabled: bool | None = None) -> None:
        self.stream = sys.stdin if stream is None else stream
        self.enabled = (bool(getattr(self.stream, "isatty", lambda: False)())
                        if enabled is None else bool(enabled))
        self.presses = 0
        self.standing_confirmation = False

    def poll(self) -> bool:
        self.standing_confirmation = False
        if not self.enabled:
            return False
        try:
            ready, _, _ = select.select([self.stream], [], [], 0)
        except (OSError, ValueError):
            self.enabled = False
            return False
        if not ready:
            return False
        try:
            line = self.stream.readline()
        except (OSError, ValueError):
            self.enabled = False
            return False
        if not line:
            self.enabled = False
            return False
        if line.strip().lower() == "q":
            self.presses += 1
            return True
        self.standing_confirmation = line.strip().lower() == "s"
        return False


def smooth_fraction(fraction: float) -> float:
    """Quintic smoothstep: zero target velocity/acceleration at both ends."""
    progress = max(0.0, min(1.0, float(fraction)))
    return progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))


def stop_writer_before_close(writer: LowCommandWriter) -> None:
    """Retain DDS/state resources until outstanding writes have really ended.

    A blocked SDK call cannot be cancelled safely by closing its publisher from
    another thread. Repeated bounded joins keep that ownership explicit.
    """
    with defer_sigint():
        while True:
            try:
                writer.stop()
            except WriterJoinTimeout:
                print("Writer still active; keeping publisher and state subscriber open. "
                      "Use onsite hardware stop if needed; waiting for SDK write to return.",
                      file=sys.stderr, flush=True)
                continue
            if not writer.is_joined:
                raise RuntimeError("Writer stop returned without joining; refusing publisher close")
            return


class RobotAdapter:
    """One 50 Hz control tick over the receiver's rolling reference window.

    ``LiveReferenceReceiver`` drives this object instead of a MuJoCo simulation.
    Behaviours share the entry point:

    ``pose``   publish a stored joint target (before any session, or after a
               refused reentry) so the robot holds still.
    ``pose_ramp`` quintic transition between two frozen joint targets, without
                  executing the learned policy.
    ``policy`` the closed loop: measured state plus the frozen/moving window.
    ``policy_ramp`` the same inference with an explicit transition from the
                    previous target to the policy output.
    """

    def __init__(self, policy, gains, snapshot_supplier, publish_target, *,
                 monotonic=time.monotonic, perf_counter=time.perf_counter) -> None:
        self.policy = policy
        self.gains = gains
        self.snapshot_supplier = snapshot_supplier
        self.publish_target = publish_target
        self._monotonic = monotonic
        self._perf_counter = perf_counter
        self.window: np.ndarray | None = None
        self.name = "waiting"
        self.history: np.ndarray | None = None
        self.previous_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.mode = "pose"
        self.pose_target: np.ndarray | None = None
        self.ramp_origin: np.ndarray | None = None
        self.ramp_target: np.ndarray | None = None
        self.ramp_started = 0.0
        self.ramp_seconds = 0.0
        self.policy_blend_elapsed = 0.0
        self._last_successful_policy_tick: float | None = None
        self.alignment: ReferenceAlignment | None = None
        self.alignment_offset_radians: float | None = None
        self.steps = 0
        self.ramps = 0
        self.discarded_ticks = 0
        self.inference_seconds: float | None = None
        self.last_action: np.ndarray | None = None
        self.last_target: np.ndarray | None = None
        self._goal_cache: np.ndarray | None = None
        self._goal_key: np.ndarray | None = None

    # -- reference ---------------------------------------------------------
    def accept_reference(self, reference, name: str, *, reset: bool) -> None:
        self.window = np.array(reference, dtype=np.float32, copy=True)
        self.name = name
        self._goal_cache = None
        self._goal_key = None
        if not reset:
            return
        self.history = None
        self.previous_action = np.zeros(ACTION_DIM, dtype=np.float32)
        if self.alignment is None:
            snapshot = self.snapshot_supplier()
            if snapshot is not None and self.window.shape[0] >= 1:
                # Fixed once for the whole run: HOLD and reentry never recompute it,
                # so the policy's orientation input cannot silently rotate.
                self.alignment = ReferenceAlignment(
                    self.window[0, 3:7], snapshot.root_quaternion_wxyz,
                )
                self.alignment_offset_radians = float(self.alignment.offset_radians)

    def reference_quaternion(self) -> np.ndarray:
        if self.window is None:
            raise RuntimeError("No reference window has been accepted yet")
        reference = self.window[0, 3:7]
        return reference if self.alignment is None else self.alignment.align(reference)

    def reference_joint_position(self) -> np.ndarray:
        if self.window is None:
            raise RuntimeError("No reference window has been accepted yet")
        return self.window[0, 7:36].astype(np.float64)

    # -- modes -------------------------------------------------------------
    def hold_pose(self, position) -> None:
        self.pose_target = np.array(position, dtype=np.float64, copy=True)
        self.mode = "pose"
        self._publish(self.pose_target)

    def begin_ramp(self, origin, seconds: float) -> None:
        self.ramp_origin = np.array(origin, dtype=np.float64, copy=True)
        self.ramp_seconds = max(0.0, float(seconds))
        self.ramp_started = self._monotonic()
        self.ramps += 1
        self.ramp_target = None
        self.policy_blend_elapsed = 0.0
        self._last_successful_policy_tick = None

    def begin_policy_ramp(self, origin, seconds: float) -> None:
        """Run feedback inference while blending toward its changing target."""
        self.begin_ramp(origin, seconds)
        self.previous_action = np.asarray(
            (self.ramp_origin - self.gains.default_joint_position) / self.gains.action_scale,
            dtype=np.float32,
        )
        self.mode = "policy_ramp"

    def begin_pose_ramp(self, origin, target, seconds: float) -> None:
        self.begin_ramp(origin, seconds)
        self.ramp_target = np.array(target, dtype=np.float64, copy=True)
        self.mode = "pose_ramp"

    def prepare_standing(self, snapshot) -> None:
        """Use sim2sim's default standing goal without resetting measured state."""
        reference = np.zeros((self.policy.goal_frames + 1, 71), dtype=np.float32)
        reference[:, 2] = 0.8
        upright = np.array([1.0, 0.0, 0.0, 0.0])
        standing_alignment = ReferenceAlignment(upright, snapshot.root_quaternion_wxyz)
        reference[:, 3:7] = standing_alignment.align(upright)
        reference[:, 7:36] = self.gains.standing_joint_position
        # Standing uses the measured heading, but must not fix Pico's yaw offset.
        self.window = reference
        self.name = "standing"
        self.history = None
        self.previous_action[:] = 0.0
        self._goal_cache = None
        self._goal_key = None
        self.begin_pose_ramp(snapshot.joint_position, self.gains.standing_joint_position,
                             self.gains.preparation_seconds)

    def begin_standing_policy(self) -> None:
        """Explicitly leave the fixed-pose hold, resetting inference history."""
        if self.mode != "pose" or self.last_target is None:
            raise RuntimeError("Standing policy requires a completed fixed-pose preparation")
        self.history = None
        self.begin_policy_ramp(self.last_target, self.gains.policy_blend_seconds)

    @property
    def ramp_fraction(self) -> float:
        if self.mode not in ("pose_ramp", "policy_ramp"):
            return 1.0
        if self.ramp_seconds <= 0:
            return 1.0
        elapsed = (self.policy_blend_elapsed if self.mode == "policy_ramp"
                   else self._monotonic() - self.ramp_started)
        return max(0.0, min(1.0, elapsed / self.ramp_seconds))

    # -- tick --------------------------------------------------------------
    def advance(self) -> bool:
        if self.mode == "pose":
            if self.pose_target is None:
                return False
            self._publish(self.pose_target)
            return True
        if self.mode == "pose_ramp":
            return self._ramp_tick()
        if self.window is None:
            return False
        return self._policy_tick()

    def _ramp_tick(self) -> bool:
        if self.ramp_origin is None or self.ramp_target is None:
            return False
        fraction = self.ramp_fraction
        target = self.ramp_origin + smooth_fraction(fraction) * (self.ramp_target - self.ramp_origin)
        self._publish(target)
        if fraction >= 1.0:
            self.pose_target = self.ramp_target.copy()
            self.mode = "pose"
        return True

    def _policy_tick(self) -> bool:
        snapshot = self.snapshot_supplier()
        if snapshot is None:
            self._last_successful_policy_tick = None
            return False
        observation = build_observation(
            snapshot.joint_position, snapshot.joint_velocity,
            snapshot.root_quaternion_wxyz, snapshot.angular_velocity_body,
            self.previous_action, self.reference_quaternion(),
            self.gains.default_joint_position,
        )
        self.history = (initialize_history(observation, self.policy.history_length)
                        if self.history is None
                        else update_history(self.history, observation))
        started = self._perf_counter()
        try:
            action = self.policy.infer(self.history, self._goal())
        except ValueError:
            # Non-finite action: nothing meaningful can be computed for this tick.
            # Keep publishing the previous target; the phase does not change.
            self.discarded_ticks += 1
            self.inference_seconds = self._perf_counter() - started
            self._last_successful_policy_tick = None
            return False
        self.inference_seconds = self._perf_counter() - started
        target = self.gains.default_joint_position + self.gains.action_scale * action
        blending = self.mode == "policy_ramp"
        if blending:
            now = self._monotonic()
            if self._last_successful_policy_tick is not None:
                self.policy_blend_elapsed += max(0.0, now - self._last_successful_policy_tick)
            self._last_successful_policy_tick = now
            fraction = self.ramp_fraction
            target = self.ramp_origin + smooth_fraction(fraction) * (target - self.ramp_origin)
            if fraction >= 1.0:
                self.mode = "policy"
        self.last_action = np.asarray(action, dtype=np.float32)
        # History must describe the target actually executed during a blend,
        # not the unblended raw policy output.
        self.previous_action = np.asarray(
            (target - self.gains.default_joint_position) / self.gains.action_scale,
            dtype=np.float32,
        ) if blending else self.last_action.copy()
        self._publish(target)
        self.steps += 1
        return True

    def _goal(self) -> np.ndarray:
        key = self.window
        if self._goal_key is None or not np.array_equal(key, self._goal_key):
            self._goal_cache = build_current_goal(self.window, self.policy.goal_frames)
            self._goal_key = key.copy()
        return self._goal_cache

    def _publish(self, target) -> None:
        position = np.asarray(target, dtype=np.float64)
        self.last_target = position.copy()
        self.publish_target(position)

    def describe(self) -> dict:
        return {
            "mode": self.mode,
            "reference_name": self.name,
            "policy_steps": self.steps,
            "ramps": self.ramps,
            "ramp_fraction": self.ramp_fraction,
            "discarded_ticks": self.discarded_ticks,
            "inference_seconds": self.inference_seconds,
            "alignment_offset_radians": self.alignment_offset_radians,
        }


@dataclass
class SessionRejection:
    """Why a session's start pose was refused, for the status page."""

    session_id: str
    joints: dict = field(default_factory=dict)
    limit: float = 0.0

    def describe(self) -> dict:
        return {"session_id": self.session_id, "joints": self.joints, "limit": self.limit}


class TeleopController:
    """Owns the 50 Hz loop, the optional 500 Hz writer and the operator interface."""

    def __init__(self, *, client, channel: str, receiver: LiveReferenceReceiver,
                 adapter: RobotAdapter, monitor, gains, policy, mode: str,
                 publisher=None, writer: LowCommandWriter | None = None,
                 recorder: "RunRecorder | None" = None,
                 metrics_path=None, seconds: float | None = None,
                 status_period: float = CONTROL_DT, monotonic=time.monotonic,
                 wall_clock=time.time, sleep=time.sleep) -> None:
        if mode not in ("shadow", "teleop"):
            raise ValueError("mode must be 'shadow' or 'teleop'")
        self.client = client
        self.channel = channel
        self.receiver = receiver
        self.adapter = adapter
        self.monitor = monitor
        self.gains = gains
        self.policy = policy
        self.mode = mode
        self.publisher = publisher
        self.writer = writer
        self.recorder = recorder
        self.metrics_path = metrics_path
        self.seconds = seconds
        self.status_period = status_period
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._sleep = sleep
        # Must equal the id the producer reads from the status key, so take it
        # from the receiver that publishes that status.
        self.controller_id = receiver.controller_id
        self.controller_lock = channel + ":controller"
        self.phase = PHASE_WAITING
        self.rejection: SessionRejection | None = None
        self.sessions_seen = 0
        self.stop_requested = False
        self.stop_reason = ""
        self.started_at = monotonic()
        self.last_status_write = 0.0
        self.max_tick_seconds = 0.0
        self.tick_durations: deque[float] = deque(maxlen=3000)
        self.policy_times: deque[float] = deque(maxlen=200)
        self.control_times: list[float] = []
        self.ownership: dict = {}
        self._last_summary = 0.0
        self._last_phase = None
        self.startup_started = False
        self.input_ready = False
        self.standing_confirmed = False
        self._shutdown_complete = False
        self._lock_acquired = False

    # -- operator ----------------------------------------------------------
    def request_stop(self, reason: str) -> None:
        if not self.stop_requested:
            self.stop_requested = True
            self.stop_reason = reason

    def confirm_standing(self) -> bool:
        """A fresh local operator command, never Pico A or elapsed time."""
        if (self.stop_requested or self.phase != PHASE_STAND_HOLD
                or self.standing_confirmed):
            print("Standing confirmation ignored: wait for STAND_HOLD and issue s again",
                  flush=True)
            return False
        self.adapter.begin_standing_policy()
        self.standing_confirmed = True
        self.phase = PHASE_POLICY_BLEND
        print("POLICY_BLEND: operator confirmed support; blending from fixed standing target",
              flush=True)
        return True

    # -- sessions ----------------------------------------------------------
    def on_new_session(self, previous_window=None, previous_name="standing") -> None:
        self.sessions_seen = self.receiver.session_count
        window = self.adapter.window
        snapshot = self.monitor.snapshot()
        if window is None or snapshot is None:
            return
        error = np.abs(self.adapter.reference_joint_position() - snapshot.joint_position)
        exceeded = np.flatnonzero(error > self.gains.maximum_start_position_error)
        if self.sessions_seen > 1 and exceeded.size:
            self.rejection = SessionRejection(
                session_id=str(self.receiver.session_id),
                joints={f"{int(index)}": float(error[index]) for index in exceeded},
                limit=float(self.gains.maximum_start_position_error),
            )
            self.receiver.stop("reentry start pose differs from measured pose")
            if previous_window is not None:
                self.adapter.accept_reference(previous_window, previous_name, reset=True)
                self.adapter.mode = "policy"
            else:
                self.adapter.hold_pose(snapshot.joint_position)
            print(
                "Reentry refused: reference start pose differs from the measured pose at "
                f"joints {sorted(int(index) for index in exceeded)} "
                f"(limit {self.gains.maximum_start_position_error:.2f} rad); keeping previous reference",
                flush=True,
            )
            return
        self.rejection = None
        seconds = (self.gains.preparation_seconds if self.sessions_seen <= 1
                   else self.gains.reentry_seconds)
        origin = (snapshot.joint_position if self.adapter.last_target is None
                  else self.adapter.last_target)
        self.adapter.begin_policy_ramp(origin, seconds)
        label = "PREPARING" if self.sessions_seen <= 1 else "REENTRY"
        print(f"{label}: ramping to the reference start pose over {seconds:.2f} s", flush=True)

    def derive_phase(self) -> str:
        if self.stop_requested:
            return PHASE_STOPPED
        if not self.input_ready:
            if self.adapter.mode == "pose_ramp" or not self.startup_started:
                return PHASE_PREPARING
            return PHASE_POLICY_BLEND if self.standing_confirmed else PHASE_STAND_HOLD
        if self.rejection is not None:
            return PHASE_HOLD
        if self.sessions_seen == 0:
            return PHASE_STANDING
        # Without an advancing reference there is nothing to ramp toward or track,
        # so the honest label is HOLD even mid-ramp.
        if self.receiver.state not in ("playing", "buffering", "holding"):
            return PHASE_HOLD
        if self.adapter.mode == "policy_ramp":
            return PHASE_PREPARING if self.sessions_seen <= 1 else PHASE_REENTRY
        if self.adapter.mode == "policy":
            return PHASE_TRACKING
        return PHASE_WAITING

    # -- loop --------------------------------------------------------------
    def step(self) -> None:
        """One 20 ms control tick, including owner-checked status publication.

        The status write lives here rather than in ``run`` so no caller can
        advance the controller without telling the producer it is alive.
        """
        now = self._monotonic()
        wall = self._wall_clock()
        policy_steps_before = self.adapter.steps
        if not self.startup_started:
            snapshot = self.monitor.snapshot()
            if snapshot is None:
                raise RuntimeError("Standing preparation requires measured state")
            self.adapter.prepare_standing(snapshot)
            self.startup_started = True
        if not self.input_ready:
            self.adapter.advance()
            self.input_ready = (self.standing_confirmed and self.adapter.mode == "policy"
                                and self.adapter.steps > 0)
        else:
            previous_window = self.adapter.window
            previous_name = self.adapter.name
            self.receiver.ingest(self._read_payload(), self.adapter, wall_time=wall)
            if self.receiver.session_count != self.sessions_seen:
                self.on_new_session(previous_window, previous_name)
            if self.receiver.state in ("playing", "holding", "buffering"):
                if self.receiver.tick(self.adapter, wall_time=wall, monotonic_time=now):
                    self.control_times.append(now)
                    del self.control_times[:-200]
            elif self.adapter.window is not None:
                # Standing/HOLD continue feedback inference without Pico traffic.
                self.adapter.advance()
        if self.adapter.steps > policy_steps_before:
            self.policy_times.append(self._monotonic())
        self.phase = self.derive_phase()
        self._record_tick()
        self._publish_status(now)

    def run(self) -> int:
        try:
            self._acquire_lock()
            if self.mode == "teleop" and self.writer is not None:
                self.writer.start()
            self.phase = PHASE_PREPARING
            print(f"MODE {self.mode} channel={self.channel} phase={self.phase}", flush=True)
            print("Fixed standing target first; at STAND_HOLD verify support and measured pose, "
                  "then type s + Enter for policy handover. Pico stays disabled until STANDING.",
                  flush=True)
            print("Operator stop: q then Enter, or Ctrl-C. Pico A is not a hardware emergency stop.",
                  flush=True)
            deadline = self._monotonic()
            watcher = OperatorStopWatcher()
            while not self.stop_requested:
                if watcher.poll():
                    self.request_stop("operator pressed q")
                    break
                if watcher.standing_confirmation:
                    self.confirm_standing()
                tick_started = self._monotonic()
                if self.writer is not None and self.writer.error is not None:
                    raise RuntimeError(f"Motor writer failed: {self.writer.error}")
                self.step()
                self._log_progress(tick_started)
                elapsed = self._monotonic() - tick_started
                self.max_tick_seconds = max(self.max_tick_seconds, elapsed)
                self.tick_durations.append(elapsed)
                if self.seconds is not None:
                    if tick_started - self.started_at >= self.seconds:
                        self.request_stop("--seconds elapsed")
                        break
                self.phase = self.derive_phase()
                if self.phase != self._last_phase:
                    print(f"PHASE {self.phase}"
                          + (f": {self.rejection.describe()}" if self.rejection else ""),
                          flush=True)
                    self._last_phase = self.phase
                deadline += CONTROL_DT
                self._sleep(max(0.0, deadline - self._monotonic()))
                if self._monotonic() - deadline > CONTROL_DT:
                    deadline = self._monotonic()
        except KeyboardInterrupt:
            self.request_stop("operator interrupted")
        except Exception as error:
            self.request_stop(f"controller error: {type(error).__name__}: {error}")
            raise
        finally:
            self.shutdown()
        if self.writer is not None and self.writer.error is not None:
            raise RuntimeError(f"Motor writer shutdown failed: {self.writer.error}")
        return 0

    def shutdown(self) -> None:
        if self._shutdown_complete:
            return
        with defer_sigint():
            self.phase = PHASE_STOPPED
            print(f"STOPPING: {self.stop_reason or 'requested'}", flush=True)
            if self.writer is not None:
                stop_writer_before_close(self.writer)
                if self.writer.error:
                    print(f"Writer shutdown report: {self.writer.error}", file=sys.stderr, flush=True)
            try:
                if self.publisher is not None:
                    self.publisher.Close()
            except Exception as error:  # noqa: BLE001 - retain evidence without losing metrics
                print(f"Publisher close failed: {error}", file=sys.stderr, flush=True)
            finally:
                self.publisher = None
                if self._lock_acquired:
                    self._release_lock()
                    self._lock_acquired = False
                self._shutdown_complete = True
                self._write_metrics()

    # -- transport ---------------------------------------------------------
    def _read_payload(self) -> bytes | None:
        try:
            return self.client.get(packet_key(self.channel))
        except Exception:  # noqa: BLE001 - a transient Redis error is not a control decision
            return None

    def _acquire_lock(self) -> None:
        try:
            acquired = self.client.set(self.controller_lock, self.controller_id, nx=True)
        except Exception as error:  # noqa: BLE001
            raise RuntimeError(f"Redis unavailable: {type(error).__name__}") from error
        if not acquired:
            raise RuntimeError(
                "Another controller owns this channel; use a different --channel"
            )
        self._lock_acquired = True

    def _release_lock(self) -> None:
        try:
            self.client.eval(_CONTROLLER_LOCK_RELEASE, 1, self.controller_lock,
                             self.controller_id)
        except Exception as error:  # noqa: BLE001 - keep cleanup failure visible
            print(f"Controller lock release failed: {error}; check ownership before manual cleanup",
                  file=sys.stderr, flush=True)

    def _publish_status(self, now: float) -> None:
        if now - self.last_status_write < self.status_period:
            return
        self.last_status_write = now
        status = self.receiver.status(paused=False)
        frequency = 0.0
        if len(self.control_times) > 1:
            frequency = (len(self.control_times) - 1) / max(
                1e-6, self.control_times[-1] - self.control_times[0])
        status.update(
            phase=self.phase,
            control_mode=self.mode,
            control_frequency_hz=frequency,
            max_tick_seconds=self.max_tick_seconds,
            policy_frequency_hz=self.policy_frequency_hz(),
            rejected_reentry=None if self.rejection is None else self.rejection.describe(),
            adapter=self.adapter.describe(),
            owner=self.ownership,
            input_ready=self.input_ready,
            startup=self.startup_status(),
        )
        try:
            owned = self.client.eval(_CONTROLLER_STATUS_WRITE, 2,
                                     self.controller_lock, status_key(self.channel),
                                     self.controller_id, json.dumps(status))
        except Exception:  # noqa: BLE001 - the producer notices the missing heartbeat
            return
        if not owned:
            raise RuntimeError("Controller channel ownership lost")

    # -- diagnostics -------------------------------------------------------
    def startup_status(self) -> dict:
        snapshot = self.monitor.snapshot()
        position_error = (None if snapshot is None else float(np.max(np.abs(
            snapshot.joint_position - self.gains.standing_joint_position))))
        maximum_velocity = (None if snapshot is None
                            else float(np.max(np.abs(snapshot.joint_velocity))))
        return {
            "phase": self.phase, "operator_confirmed": self.standing_confirmed,
            "policy_ready": self.input_ready,
            "awaiting_confirmation": self.phase == PHASE_STAND_HOLD,
            "confirmation_command": "s + Enter in controller terminal",
            "standing_max_joint_error_radians": position_error,
            "measured_max_velocity_radians_per_second": maximum_velocity,
            "criterion": "fixed pose completed; local operator confirmation; finite policy handover completed; not balance verification",
        }

    def policy_frequency_hz(self) -> float:
        if len(self.policy_times) < 2:
            return 0.0
        return (len(self.policy_times) - 1) / max(
            1e-6, self.policy_times[-1] - self.policy_times[0])

    def diagnostics(self):
        snapshot = self.monitor.snapshot()
        if snapshot is None:
            return None
        reference_quaternion = None
        if self.adapter.window is not None:
            reference_quaternion = self.adapter.reference_quaternion()
        return diagnose(
            joint_position=snapshot.joint_position,
            joint_velocity=snapshot.joint_velocity,
            temperature=snapshot.temperature,
            motorstate=snapshot.motorstate,
            gains=self.gains,
            target_position=self.adapter.last_target,
            root_quaternion_wxyz=snapshot.root_quaternion_wxyz,
            reference_quaternion_wxyz=reference_quaternion,
            state_age_seconds=snapshot.age_seconds(now=self._monotonic()),
            inference_seconds=self.adapter.inference_seconds,
            discarded_ticks=self.adapter.discarded_ticks,
        )

    def _log_progress(self, now: float) -> None:
        if now - self._last_summary < 5.0:
            return
        self._last_summary = now
        diagnostics = self.diagnostics()
        if diagnostics is not None:
            print(f"{self.phase} {self.receiver.state} {summarize(diagnostics)}", flush=True)

    def _record_tick(self) -> None:
        if self.recorder is None:
            return
        snapshot = self.monitor.snapshot()
        if snapshot is None:
            return
        self.recorder.append(
            time=self._monotonic() - self.started_at,
            phase=PHASE_ORDER.index(self.phase) if self.phase in PHASE_ORDER else -1,
            joint_position=snapshot.joint_position,
            joint_velocity=snapshot.joint_velocity,
            target=self.adapter.last_target,
            reference=(None if self.adapter.window is None
                       else self.adapter.window[0]),
            tick=snapshot.tick,
        )

    def _write_metrics(self) -> None:
        if self.metrics_path is None:
            return
        diagnostics = self.diagnostics()
        report = {
            "control_mode": self.mode,
            "channel": self.channel,
            "phases": list(PHASE_ORDER),
            "final_phase": self.phase,
            "stop_reason": self.stop_reason,
            "sessions": self.receiver.session_count,
            "control_steps": self.receiver.control_steps,
            "policy_steps": self.adapter.steps,
            "ramps": self.adapter.ramps,
            "discarded_ticks": self.adapter.discarded_ticks,
            "alignment_offset_radians": self.adapter.alignment_offset_radians,
            "max_tick_seconds": self.max_tick_seconds,
            "policy_frequency_hz": self.policy_frequency_hz(),
            "tick_timing": (None if not self.tick_durations else {
                "samples": len(self.tick_durations),
                "median_seconds": float(np.median(self.tick_durations)),
                "p95_seconds": float(np.percentile(self.tick_durations, 95)),
                "max_seconds": max(self.tick_durations),
                "over_20ms": sum(duration > CONTROL_DT for duration in self.tick_durations),
            }),
            "reference_status": self.receiver.status(paused=False),
            "writer": None if self.writer is None else self.writer.statistics(),
            "owner": self.ownership,
            "gains": self.gains.describe(),
            "input_ready": self.input_ready,
            "startup": self.startup_status(),
            "reference_time_limits": False,
            "owner_lock_ttl_seconds": None,
            "state_counters": self.monitor.counters(),
            "diagnostics": None if diagnostics is None else diagnostics.to_dict(),
        }
        with open(self.metrics_path, "x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(f"Metrics written to {self.metrics_path}", flush=True)


class RunRecorder:
    """Bounded in-memory recording of the commanded and measured closed loop."""

    def __init__(self) -> None:
        self.time: list[float] = []
        self.phase: list[int] = []
        self.joint_position: list[np.ndarray] = []
        self.joint_velocity: list[np.ndarray] = []
        self.target: list[np.ndarray] = []
        self.reference: list[np.ndarray] = []
        self.tick: list[int] = []

    def append(self, *, time: float, phase: int, joint_position, joint_velocity,
               target, reference, tick: int) -> None:
        self.time.append(float(time))
        self.phase.append(int(phase))
        self.joint_position.append(np.asarray(joint_position, dtype=np.float32))
        self.joint_velocity.append(np.asarray(joint_velocity, dtype=np.float32))
        self.target.append(np.full(JOINT_COUNT, np.nan, dtype=np.float32)
                           if target is None else np.asarray(target, dtype=np.float32))
        self.reference.append(np.full(71, np.nan, dtype=np.float32)
                              if reference is None else np.asarray(reference, dtype=np.float32))
        self.tick.append(int(tick))

    def save(self, path) -> None:
        # An explicit handle keeps the caller's exact path; ``np.savez_compressed``
        # would silently append ``.npz`` and defeat the "must not exist" check.
        with open(path, "xb") as stream:
            np.savez_compressed(
                stream,
                time=np.asarray(self.time, dtype=np.float64),
                phase=np.asarray(self.phase, dtype=np.int8),
                joint_position=np.asarray(self.joint_position,
                                          dtype=np.float32).reshape(-1, JOINT_COUNT),
                joint_velocity=np.asarray(self.joint_velocity,
                                          dtype=np.float32).reshape(-1, JOINT_COUNT),
                target=np.asarray(self.target, dtype=np.float32).reshape(-1, JOINT_COUNT),
                reference=np.asarray(self.reference, dtype=np.float32).reshape(-1, 71),
                tick=np.asarray(self.tick, dtype=np.int64),
                phases=np.asarray(PHASE_ORDER),
            )


# -- DDS ownership ---------------------------------------------------------


def _active_mode_name(result) -> str:
    """Extract the active controller name from a ``CheckMode`` reply.

    Different SDK releases return ``(code, dict)`` or ``(code, (form, mode))``, so
    both shapes are accepted rather than pinning one build's contract.
    """
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise RuntimeError(f"Unexpected CheckMode reply: {result!r}")
    code, data = result
    if code != 0:
        raise RuntimeError(f"CheckMode failed with code {code}")
    if data is None:
        return ""
    if isinstance(data, dict):
        for key in ("name", "mode", "form"):
            value = data.get(key)
            if isinstance(value, str):
                return value
        return ""
    if isinstance(data, (tuple, list)):
        for value in data:
            if isinstance(value, str):
                return value
        return ""
    return "" if data == "" else str(data)


def take_ownership(client_factory=None) -> tuple[object, dict]:
    """Release the stock controller so ``rt/lowcmd`` is accepted.

    This runs only in ``--mode teleop``, which is itself the operator's
    authorization to both take control and enable the motors. A failure to confirm
    the resulting state aborts instead of continuing half-released.
    """
    if client_factory is None:
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
            MotionSwitcherClient,
        )

        client_factory = MotionSwitcherClient
    switcher = client_factory()
    switcher.SetTimeout(3.0)
    switcher.Init()
    summary = {"initial_mode": None, "released": False, "final_mode": None}
    active = _active_mode_name(switcher.CheckMode())
    summary["initial_mode"] = active
    if active:
        code, _ = switcher.ReleaseMode()
        if code != 0:
            raise RuntimeError(
                f"ReleaseMode failed with code {code}; control ownership unchanged "
                f"(mode {active!r})"
            )
        summary["released"] = True
        active = _active_mode_name(switcher.CheckMode())
        if active:
            raise RuntimeError(
                f"Stock controller still active after ReleaseMode: {active!r}"
            )
    summary["final_mode"] = active
    return switcher, summary


# -- command line ----------------------------------------------------------

DEFAULT_MJCF = Path(__file__).resolve().parents[2] / "data" / "g1_description" / "g1_29dof.xml"


def _positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def wait_for_state(monitor, *, timeout: float = 10.0, monotonic=time.monotonic):
    """Wait for one CRC-valid measured state before touching control ownership."""
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        snapshot = monitor.snapshot()
        if snapshot is not None:
            return snapshot
        time.sleep(0.02)
    raise RuntimeError(
        f"No valid state received within {timeout:.0f} s; check interface, domain and CRC"
    )


def _discard_target(position) -> None:
    """Shadow-mode sink: a target is computed and then goes nowhere."""


def build_publish_target(mode: str, mailbox: CommandMailbox):
    """Route targets to the command mailbox only when teleoperation is enabled.

    Shadow mode must stay incapable of reaching a command path, so this decision
    lives in one reviewable place instead of inside the entry-point flow.
    """
    if mode == "teleop":
        return mailbox.store
    if mode == "shadow":
        return _discard_target
    raise ValueError("mode must be 'shadow' or 'teleop'")


def warmup_standing_policy(policy, gains, snapshot, *, steps: int = 10) -> dict:
    """Discard complete observation/goal/inference ticks before any ownership.

    ORT-only preflight does not warm the torch rotation/history kernels. Keep
    their lazy initialization outside the controller lease and motor writer.
    """
    adapter = RobotAdapter(policy, gains, lambda: snapshot, _discard_target)
    adapter.prepare_standing(snapshot)
    adapter.mode = "policy"  # Discarded inference only, never the fixed-pose command path.
    durations = []
    for _ in range(steps):
        started_at = time.perf_counter()
        if not adapter.advance():
            raise RuntimeError("Standing policy warmup did not produce finite output")
        durations.append(time.perf_counter() - started_at)
    return {"steps": steps, "max_tick_seconds": max(durations),
            "last_tick_seconds": durations[-1], "published": False}


def cleanup_runtime(*, controller, writer, publisher, monitor, client,
                    recorder=None, record_path=None) -> None:
    """Tear down in dependency order, also covering partially built runtimes."""
    with defer_sigint():
        try:
            if controller is not None:
                controller.shutdown()
            else:
                if writer is not None:
                    stop_writer_before_close(writer)
                if publisher is not None:
                    publisher.Close()
        finally:
            # Never destroy feedback while a writer might still need it for
            # a pending write or its damping phase.
            if writer is None or writer.is_joined:
                try:
                    if monitor is not None:
                        monitor.close()
                finally:
                    try:
                        if client is not None:
                            client.close()
                    finally:
                        if recorder is not None and record_path is not None:
                            recorder.save(record_path)
                            print(f"Recording written to {record_path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("shadow", "teleop"), default="shadow",
                        help="shadow computes everything but publishes nothing; "
                             "teleop takes control ownership and drives the motors")
    parser.add_argument("--interface", help="Explicit robot network interface, e.g. eth1")
    parser.add_argument("--domain", type=int, help="Verified DDS domain")
    parser.add_argument("--policy", type=Path, help="Exported ONNX policy")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--gains", type=Path, help="JSON gains/diagnostic-threshold profile")
    parser.add_argument("--channel", default="supermimic:pico")
    parser.add_argument("--redis-host", default="127.0.0.1")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--redis-db", type=int, default=0)
    parser.add_argument("--allow-remote-redis", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seconds", type=_positive)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--check", action="store_true",
                        help="Offline readiness report; opens no DDS and no Redis")
    parser.add_argument("--check-no-render", action="store_true",
                        help="With --check, skip the offscreen render probe")
    arguments = parser.parse_args(argv)

    if arguments.check:
        # Read-only self test: no DDS participant, no Redis client, no publisher,
        # and no control-ownership request.
        from deployment.robot.preflight import format_report, run_preflight

        checks = run_preflight(mjcf=arguments.mjcf, policy=arguments.policy,
                               gains=arguments.gains,
                               render=not arguments.check_no_render)
        print(format_report(checks), flush=True)
        return 0 if all(check.status != "fail" for check in checks) else 1
    output_paths = [path for path in (arguments.record, arguments.metrics) if path is not None]
    for path in output_paths:
        if os.path.lexists(path) or not path.parent.is_dir():
            parser.error(f"Output must not exist and its parent must exist: {path}")
    if len(set(output_paths)) != len(output_paths):
        parser.error("--record and --metrics must use different paths")
    if not arguments.interface or arguments.domain is None or arguments.policy is None:
        parser.error("--interface, --domain and --policy are required unless --check is used")
    if os.environ.get("CYCLONEDDS_URI"):
        parser.error("Unset CYCLONEDDS_URI; explicit interface/domain binding must not be overridden")

    monitor = client = publisher = writer = controller = recorder = None
    try:
        from deployment.robot.gains import ControllerGains
        from deployment.robot.lowstate import LowStateMonitor, crc_backend
        from deployment.simulation.sim2sim import OnnxPolicy
        from deployment.streaming.protocol import connect_redis

        import torch

        torch.set_num_threads(1)
        policy = OnnxPolicy(arguments.policy)
        gains = ControllerGains.load(arguments.mjcf, arguments.gains,
                                     policy_path=arguments.policy)
        if arguments.mode == "teleop" and crc_backend() == "python":
            print("WARNING: the SDK CRC library is unavailable; the pure-Python fallback "
                  "cannot sustain 500 Hz. Fix the SDK installation before teleoperation.",
                  flush=True)

        monitor = LowStateMonitor(calibration_wxyz=gains.sensor_to_pelvis_wxyz)
        monitor.attach(arguments.domain, arguments.interface)
        print(f"Subscribed to rt/lowstate on {arguments.interface} domain {arguments.domain}",
              flush=True)
        snapshot = wait_for_state(monitor)
        monitor_supplier = monitor.snapshot
        warmup = warmup_standing_policy(policy, gains, snapshot)
        print(f"Discarded standing-policy warmup: {warmup}", flush=True)
        snapshot = wait_for_state(monitor)

        mailbox = CommandMailbox()
        if arguments.mode == "teleop":
            # The switcher must outlive the call so its RPC client is not collected.
            switcher, ownership = take_ownership()
            print(f"Control ownership: {ownership}", flush=True)
            from unitree_sdk2py.core.channel import ChannelPublisher
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

            publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
            publisher.Init()
        else:
            switcher, ownership = None, {"mode": "shadow", "published": False}
            publisher = None
        publish_target = build_publish_target(arguments.mode, mailbox)

        adapter = RobotAdapter(policy, gains, monitor_supplier, publish_target)
        snapshot = wait_for_state(monitor)
        adapter.hold_pose(snapshot.joint_position)

        writer = None
        if arguments.mode == "teleop":
            writer = LowCommandWriter(publisher.Write, gains, mailbox=mailbox,
                                      snapshot_supplier=monitor_supplier)

        receiver = LiveReferenceReceiver(uuid.uuid4().hex, policy.goal_frames)
        client = connect_redis(arguments.redis_host, arguments.redis_port,
                               arguments.redis_db,
                               allow_remote=arguments.allow_remote_redis)
        recorder = RunRecorder() if arguments.record is not None else None
        controller = TeleopController(
            client=client, channel=arguments.channel, receiver=receiver,
            adapter=adapter, monitor=monitor, gains=gains, policy=policy,
            mode=arguments.mode, publisher=publisher, writer=writer,
            recorder=recorder, metrics_path=arguments.metrics,
            seconds=arguments.seconds,
        )
        controller.ownership = ownership
        print(f"policy {arguments.policy} H={policy.history_length} K={policy.goal_frames}",
              flush=True)
        print(f"channel {arguments.channel} redis {arguments.redis_host}:{arguments.redis_port}",
              flush=True)
        controller.run()
        return 0
    except (ValueError, RuntimeError, OSError, ImportError, TimeoutError) as error:
        print(f"teleop_g1 failed: {error}", file=sys.stderr)
        return 1
    finally:
        cleanup_runtime(controller=controller, writer=writer, publisher=publisher,
                        monitor=monitor, client=client, recorder=recorder,
                        record_path=arguments.record)


if __name__ == "__main__":
    raise SystemExit(main())
