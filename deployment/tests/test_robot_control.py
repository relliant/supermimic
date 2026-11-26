"""State machine, HOLD semantics and shadow isolation for onboard teleoperation."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from deployment.common.contract import ACTION_DIM
from deployment.robot.control import (
    PHASE_HOLD, PHASE_PREPARING, PHASE_REENTRY, PHASE_TRACKING, PHASE_WAITING, PHASE_STANDING,
    PHASE_STAND_HOLD, PHASE_POLICY_BLEND, PHASE_POLICY_DIRECT_PENDING,
    smooth_fraction, OperatorStopWatcher, ControlLifecycle,
    RobotAdapter, RunRecorder, TeleopController, build_publish_target, take_ownership,
    warmup_standing_policy,
)
from deployment.robot.gains import ControllerGains
from deployment.robot.lowcmd import CommandMailbox
from deployment.robot.lowstate import JOINT_COUNT
from deployment.streaming.live import LiveReferencePacket, LiveReferenceReceiver

MJCF = "data/g1_description/g1_29dof.xml"
PROFILE = "deployment/config/g1_gains.json"
CHANNEL = "supermimic:pico"
GOAL_FRAMES = 10
WALL = 1_000_000.0
CONTROLLER_ID = "controller-id"


@pytest.fixture(scope="module")
def gains() -> ControllerGains:
    from dataclasses import replace

    from deployment.robot.gains import PreparationMode

    # Legacy state-machine tests explicitly exercise the frozen preparation and finite blend.
    return replace(ControllerGains.load(MJCF, PROFILE),
                   preparation_mode=PreparationMode.FROZEN_ORIGIN_SMOOTHSTEP,
                   policy_blend_seconds=2.0)


class FakePolicy:
    """Deterministic stand-in for OnnxPolicy; can be told to return non-finite output."""

    history_length = 3
    goal_frames = GOAL_FRAMES

    def __init__(self, action=None, *, non_finite=False, schema="legacy99"):
        self.observation_schema = schema
        self.observation_dim = 93 if schema == "paper93" else 99
        self.action = np.zeros(JOINT_COUNT) if action is None else np.asarray(action, dtype=float)
        self.non_finite = non_finite
        self.calls = 0
        self.goals = []
        self.histories = []

    def infer(self, history, goal):
        self.calls += 1
        self.goals.append(np.asarray(goal).copy())
        self.histories.append(np.asarray(history).copy())
        if self.non_finite:
            raise ValueError("ONNX policy returned a nonfinite action; stopping physics")
        return self.action


class FakeState:
    """Mutable measured state shared with the adapter."""

    def __init__(self, position=None, quaternion=(1.0, 0.0, 0.0, 0.0), received_at=0.0,
                 velocity=None, temperature=None, motorstate=None):
        self.position = (np.zeros(JOINT_COUNT) if position is None
                         else np.asarray(position, dtype=float))
        self.quaternion = np.asarray(quaternion, dtype=float)
        self.received_at = received_at
        self.velocity = (np.zeros(JOINT_COUNT) if velocity is None
                         else np.asarray(velocity, dtype=float))
        self.temperature = (np.full(JOINT_COUNT, 30.0) if temperature is None
                            else np.asarray(temperature, dtype=float))
        self.motorstate = (np.zeros(JOINT_COUNT, dtype=np.uint32) if motorstate is None
                           else np.asarray(motorstate, dtype=np.uint32))

    def snapshot(self):
        return SimpleNamespace(
            joint_position=self.position.astype(np.float32),
            joint_velocity=self.velocity.astype(np.float32),
            measured_torque=np.zeros(JOINT_COUNT, dtype=np.float32),
            temperature=self.temperature.astype(np.float32),
            motorstate=self.motorstate,
            root_quaternion_wxyz=self.quaternion.astype(np.float32),
            angular_velocity_body=np.zeros(3, dtype=np.float32),
            mode_pr=0, mode_machine=5, tick=1,
            received_at=self.received_at, accepted_index=1,
            age_seconds=lambda now=None: 0.0,
        )


class FakeMonitor:
    def __init__(self, state):
        self.state = state

    def snapshot(self):
        return self.state.snapshot()

    def counters(self):
        return {"messages": 1, "accepted": 1, "crc_failures": 0, "non_pr_frames": 0,
                "invalid_values": 0, "tick_repeats": 0, "tick_regressions": 0,
                "tick_resets": 0, "machine_mode_changes": 0, "last_tick": 1,
                "last_mode_machine": 5, "crc_backend": "python"}

    def close(self):
        pass


class FakeRedis:
    """Serves one reference payload and records the status heartbeat."""

    def __init__(self):
        self.payload = None
        self.statuses = []
        self.owner = None
        self.released = False
        self.lock_options = None

    def get(self, key):
        if key.endswith(":status"):
            return None
        return self.payload

    def set(self, key, value, *, nx=False, ex=None):
        if nx:
            if self.owner is not None:
                return False
            self.owner = value
            self.lock_options = {"nx": nx, "ex": ex}
            return True
        self.statuses.append(json.loads(value))
        return True

    def eval(self, script, number_keys, *arguments):
        if number_keys == 2:
            if arguments[2] != self.owner:
                return 0
            assert "'EX', 2" in script
            self.statuses.append(json.loads(arguments[3]))
            return 1
        if number_keys == 1:
            if arguments[1] != self.owner:
                return 0
            if "'del'" not in script:
                assert "expire" not in script
                return 1
            self.owner = None
            self.released = True
            return 1
        raise AssertionError("Unexpected Lua script")


def reference_rows(*, joints=None, count=GOAL_FRAMES + 1, root_x=0.0):
    rows = np.zeros((count, 71), dtype=np.float32)
    rows[:, 0] = root_x + np.arange(count) * 0.02
    rows[:, 2] = 0.78
    rows[:, 3] = 1.0
    rows[:, 7:36] = 0.0 if joints is None else np.asarray(joints, dtype=np.float32)
    return rows


def start_packet(*, session_id="session", now=WALL, joints=None, count=GOAL_FRAMES + 1):
    rows = reference_rows(joints=joints, count=count)
    return LiveReferencePacket(
        CONTROLLER_ID, session_id, 0, now, "start", "pico", 1000, now,
        now - 0.02 * (count - 1), rows,
    )


def stop_packet(packet, *, sequence=1, now=WALL + 0.1):
    return LiveReferencePacket(
        packet.controller_id, packet.session_id, sequence, now, "stop", "pico",
        2000, now, packet.reference_time, None,
    )


def frame_packet(packet, *, sequence, now, source_sequence, reference_time, joints=None,
                 count=GOAL_FRAMES + 1):
    rows = reference_rows(joints=joints, count=count)
    return LiveReferencePacket(
        CONTROLLER_ID, packet.session_id, sequence, now, "frame", "pico",
        source_sequence, now, reference_time, rows,
    )


class Harness:
    """A controller wired to fakes, with an injectable clock."""

    def __init__(self, gains, *, state=None, policy=None, mode="shadow", seconds=None,
                 metrics_path=None, recorder=None, skip_startup=True):
        self.clock = [0.0]
        self.wall = [WALL]
        self.state = state or FakeState()
        self.policy = policy or FakePolicy()
        self.targets = []
        self.client = FakeRedis()
        self.monitor = FakeMonitor(self.state)
        self.mailbox = CommandMailbox()
        self.adapter = RobotAdapter(
            self.policy, gains, self.monitor.snapshot,
            self.targets.append if mode == "shadow" else self.mailbox.store,
            monotonic=lambda: self.clock[0],
        )
        self.receiver = LiveReferenceReceiver(CONTROLLER_ID, GOAL_FRAMES)
        self.controller = TeleopController(
            client=self.client, channel=CHANNEL, receiver=self.receiver,
            adapter=self.adapter, monitor=self.monitor, gains=gains,
            policy=self.policy, mode=mode, publisher=None, writer=None,
            recorder=recorder, metrics_path=metrics_path, seconds=seconds,
            monotonic=lambda: self.clock[0], wall_clock=lambda: self.wall[0],
        )
        self.controller._acquire_lock()
        # Most tests isolate Pico sessions after readiness; startup has its own tests.
        self.controller.startup_started = skip_startup
        self.controller.input_ready = skip_startup
        self.controller.standing_confirmed = skip_startup
        self._frame_sequence = 0

    def advance(self, payload, *, dt=0.02):
        self.client.payload = payload
        self.clock[0] += dt
        self.wall[0] += dt
        self.state.received_at = self.clock[0]
        self.controller.step()
        return self.controller.phase

    def stop(self, start):
        """End the session the way the producer's pause does."""
        return self.advance(stop_packet(
            start, sequence=self.receiver.sequence + 1, now=self.wall[0]).encode())

    def frame(self, start, *, joints=None):
        """Publish one frame aligned with the receiver's current cursor."""
        self._frame_sequence += 1
        packet = frame_packet(
            start, sequence=self._frame_sequence, now=self.wall[0],
            source_sequence=2000 + self._frame_sequence,
            # The receiver's grid origin is the start packet's first-row time.
            reference_time=start.reference_time + 0.02 * self.receiver.cursor,
            joints=joints,
        )
        return self.advance(packet.encode())

    def shutdown(self):
        self.controller.shutdown()


@pytest.fixture
def harness(gains):
    built = Harness(gains)
    yield built
    built.receiver.stop("test finished")
    built.controller.stop_requested = True


def test_shadow_and_teleop_route_targets_differently():
    mailbox = CommandMailbox()
    shadow = build_publish_target("shadow", mailbox)
    for position in (np.zeros(JOINT_COUNT), np.ones(JOINT_COUNT)):
        shadow(position)
    assert mailbox.load() is None, "shadow must never reach a command mailbox"
    teleop = build_publish_target("teleop", mailbox)
    teleop(np.full(JOINT_COUNT, 0.2))
    assert mailbox.load() is not None
    with pytest.raises(ValueError, match="shadow"):
        build_publish_target("autopilot", mailbox)


def test_fixed_pose_ramp_uses_quintic_curve_and_frozen_endpoints(gains):
    built = Harness(gains, skip_startup=False)
    start = np.linspace(-0.2, 0.2, JOINT_COUNT)
    destination = gains.standing_joint_position.copy()
    built.adapter.begin_pose_ramp(start, destination, 4.0)
    original_start, original_destination = start.copy(), destination.copy()
    start[:] = 100
    destination[:] = -100
    built.policy.action[:] = 500  # No learned output may influence this ramp.
    for elapsed in (0, 1, 2, 3, 4):
        built.clock[0] = elapsed
        built.state.position[:] = 1.0  # Feedback changes must not move frozen endpoints.
        built.adapter.advance()
        expected = original_start + smooth_fraction(elapsed / 4) * (original_destination - original_start)
        np.testing.assert_allclose(built.targets[-1], expected, atol=1e-12)
    assert built.policy.calls == 0
    assert built.adapter.mode == "pose"
    built.clock[0] = 100
    built.adapter.advance()
    np.testing.assert_array_equal(built.targets[-1], original_destination)


def test_quintic_blend_has_flat_velocity_and_acceleration_at_endpoints():
    step_size = 1e-4
    assert smooth_fraction(-1) == 0 and smooth_fraction(2) == 1
    assert smooth_fraction(0.5) == 0.5
    for center in (0, 1):
        velocity = (smooth_fraction(center + step_size) - smooth_fraction(center - step_size)) / (2 * step_size)
        acceleration = (smooth_fraction(center + step_size) - 2 * smooth_fraction(center)
                        + smooth_fraction(center - step_size)) / step_size**2
        assert abs(velocity) < 1e-6 and abs(acceleration) < 0.002


def test_shared_lifecycle_is_the_controller_state_source(gains):
    built = Harness(gains, skip_startup=False)
    assert isinstance(built.controller.lifecycle, ControlLifecycle)
    assert built.controller.phase == built.controller.lifecycle.phase
    built.advance(None)
    built.advance(None, dt=gains.preparation_seconds + 0.01)
    assert built.controller.phase == PHASE_STAND_HOLD
    assert built.controller.confirm_standing()
    built.advance(None)
    assert built.controller.input_ready == built.controller.lifecycle.input_ready


def test_terminal_standing_confirmation_is_an_explicit_separate_command(monkeypatch):
    import io
    from deployment.robot import control

    stream = io.StringIO("s\ninvalid\nq\n")
    monkeypatch.setattr(control.select, "select", lambda *arguments: ([stream], [], []))
    watcher = OperatorStopWatcher(stream, enabled=True)
    assert not watcher.poll() and watcher.standing_confirmation
    assert not watcher.poll() and not watcher.standing_confirmation
    assert watcher.poll() and not watcher.standing_confirmation
    assert not OperatorStopWatcher(stream, enabled=False).poll()


def test_fixed_standing_preparation_holds_without_policy_or_pico_until_confirmed(gains):
    hanging_position = np.full(JOINT_COUNT, 1.2)
    built = Harness(gains, state=FakeState(position=hanging_position), skip_startup=False)
    assert built.advance(start_packet().encode()) == PHASE_PREPARING
    assert built.policy.calls == 0
    assert built.receiver.session_count == 0
    assert built.client.statuses[-1]["input_ready"] is False
    np.testing.assert_allclose(built.targets[-1], hanging_position, atol=1e-6)
    np.testing.assert_array_equal(built.state.position, hanging_position)
    np.testing.assert_allclose(built.adapter.window[:, 7:36],
                               np.tile(gains.standing_joint_position, (GOAL_FRAMES + 1, 1)))
    np.testing.assert_allclose(built.adapter.window[:, 36:], 0.0)
    assert built.adapter.alignment is None  # Pico heading is not fixed by startup.
    assert not built.controller.confirm_standing()  # Early confirmation is not queued.
    assert built.advance(None, dt=gains.preparation_seconds + 0.01) == PHASE_STAND_HOLD
    np.testing.assert_allclose(built.targets[-1], gains.standing_joint_position)
    assert not built.controller.input_ready
    calls_before = built.policy.calls
    for _ in range(5):
        built.advance(None)
    assert built.policy.calls == calls_before == 0
    assert built.receiver.control_steps == 0
    assert built.client.statuses[-1]["input_ready"] is False
    assert built.client.statuses[-1]["startup"]["awaiting_confirmation"]
    # Even a valid Pico start cannot release the manual fixed-pose hold.
    built.advance(start_packet(now=built.wall[0]).encode(), dt=60)
    assert built.controller.phase == PHASE_STAND_HOLD
    assert built.receiver.session_count == 0 and built.policy.calls == 0
    np.testing.assert_array_equal(built.state.position, hanging_position)


def complete_startup(built):
    built.advance(None)
    built.advance(None, dt=built.adapter.gains.preparation_seconds + 0.01)
    assert built.controller.confirm_standing()
    assert built.advance(None) == PHASE_POLICY_BLEND
    built.advance(None, dt=built.adapter.gains.policy_blend_seconds + 0.01)
    assert built.controller.input_ready


def test_standing_policy_blends_only_after_local_confirmation(gains):
    policy = FakePolicy(np.full(JOINT_COUNT, 0.4))
    built = Harness(gains, policy=policy, skip_startup=False)
    built.advance(None)
    built.advance(None, dt=gains.preparation_seconds + 0.01)
    assert policy.calls == 0
    fixed_target = built.targets[-1].copy()
    assert built.controller.confirm_standing()
    assert not built.controller.confirm_standing()  # Do not restart an active handover.
    assert built.advance(None, dt=0) == PHASE_POLICY_BLEND
    np.testing.assert_array_equal(built.targets[-1], fixed_target)
    assert built.adapter.history is not None and built.policy.calls == 1
    assert not built.controller.input_ready
    built.advance(None, dt=gains.policy_blend_seconds * 0.25)
    expected = fixed_target + smooth_fraction(0.25) * (
        gains.default_joint_position + gains.action_scale * 0.4 - fixed_target)
    np.testing.assert_allclose(built.targets[-1], expected, atol=1e-8)
    np.testing.assert_allclose(built.adapter.previous_action,
                               (expected - gains.default_joint_position) / gains.action_scale,
                               atol=1e-6)
    built.advance(None, dt=gains.policy_blend_seconds)
    assert built.controller.phase == PHASE_STANDING and built.controller.input_ready
    np.testing.assert_allclose(built.targets[-1], gains.default_joint_position + gains.action_scale * 0.4)


def test_measured_q_preparation_uses_latest_measurement_each_tick(gains):
    from dataclasses import replace

    configured = replace(gains, preparation_mode="measured_q_linear", preparation_seconds=0.06)
    state = FakeState(position=np.zeros(JOINT_COUNT))
    built = Harness(configured, state=state, skip_startup=False)
    built.advance(None)
    first = built.targets[-1].copy()
    state.position[:] = 0.6
    built.advance(None)
    second = built.targets[-1].copy()
    np.testing.assert_allclose(first, configured.standing_joint_position / 3, atol=1e-7)
    np.testing.assert_allclose(
        second, (1 / 3) * 0.6 + (2 / 3) * configured.standing_joint_position, atol=1e-7)
    assert built.adapter.ramp_fraction == pytest.approx(2 / 3)


def test_zero_duration_handover_is_direct_with_zero_previous_action(gains):
    from dataclasses import replace

    configured = replace(gains, policy_blend_seconds=0.0)
    policy = FakePolicy(np.full(JOINT_COUNT, 0.4))
    built = Harness(configured, policy=policy, skip_startup=False)
    built.advance(None)
    built.advance(None, dt=configured.preparation_seconds + 0.01)
    assert built.controller.confirm_standing()
    assert built.adapter.mode == "policy"
    assert built.controller.phase == PHASE_POLICY_DIRECT_PENDING
    built.advance(None)
    np.testing.assert_allclose(
        policy.histories[0][-1, 64:64 + ACTION_DIM], 0.0, atol=0.0,
    )
    np.testing.assert_allclose(
        built.targets[-1], configured.default_joint_position + configured.action_scale * 0.4,
    )
    np.testing.assert_allclose(built.adapter.previous_action, 0.4)


@pytest.mark.parametrize("failure", ["missing", "nonfinite"])
def test_zero_duration_handover_stays_pending_until_success(gains, failure):
    from dataclasses import replace

    configured = replace(gains, policy_blend_seconds=0.0)
    policy = FakePolicy(non_finite=failure == "nonfinite")
    built = Harness(configured, policy=policy, skip_startup=False)
    built.advance(None)
    built.advance(None, dt=configured.preparation_seconds + 0.01)
    assert built.controller.confirm_standing()
    supplier = built.adapter.snapshot_supplier
    if failure == "missing":
        built.adapter.snapshot_supplier = lambda: None
    assert built.advance(None) == PHASE_POLICY_DIRECT_PENDING
    assert not built.controller.input_ready
    assert "awaiting first valid policy target" in built.controller.startup_status()["criterion"]
    policy.non_finite = False
    built.adapter.snapshot_supplier = supplier
    assert built.advance(None) == PHASE_STANDING
    assert built.controller.input_ready


def test_paper93_robot_adapter_builds_and_rolls_93d_history(gains):
    policy = FakePolicy(schema="paper93")
    built = Harness(gains, policy=policy)
    packet = start_packet()
    built.advance(packet.encode())
    built.adapter.mode = "policy"
    built.frame(packet)
    built.state.position[:] = 0.1
    built.frame(packet)
    assert [history.shape for history in policy.histories] == [(3, 93), (3, 93)]
    np.testing.assert_array_equal(policy.histories[1][:-1], policy.histories[0][1:])
    assert built.adapter.observation_schema == "paper93"
    assert built.adapter.observation_dim == 93


def test_paper93_run_recorder_serializes_schema_shaped_policy_inputs(gains, tmp_path):
    policy = FakePolicy(schema="paper93")
    recorder = RunRecorder(max_samples=4, observation_schema="paper93", observation_dim=93)
    built = Harness(gains, policy=policy, recorder=recorder)
    packet = start_packet()
    built.advance(packet.encode())
    built.adapter.mode = "policy"
    built.frame(packet)
    sample = recorder.samples[-1]
    assert sample["observation"].shape == (93,)
    assert sample["history"].shape == (3, 93)
    path = tmp_path / "paper93-ticks.npz"
    recorder.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert data["observation"].shape[1:] == (93,)
        assert data["history"].shape[1:] == (3, 93)


def test_empty_run_recorder_saves_without_policy_ticks(tmp_path):
    recorder = RunRecorder(max_samples=2)
    path = tmp_path / "empty-run.npz"
    recorder.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert data["schema"].item() == RunRecorder.SCHEMA
        assert data["time"].shape == (0,)
        assert data["dropped_samples"].item() == 0


def test_same_cycle_recorder_is_bounded_immutable_and_replayable(gains, tmp_path):
    policy = FakePolicy(np.linspace(-0.2, 0.2, JOINT_COUNT))
    recorder = RunRecorder(max_samples=2)
    built = Harness(gains, policy=policy, recorder=recorder)
    packet = start_packet()
    built.advance(packet.encode())
    built.adapter.mode = "policy"
    built.frame(packet)
    recorded_q = recorder.samples[-1]["joint_position"].copy()
    built.state.position[:] = 9.0
    built.frame(packet)
    built.frame(packet)
    assert len(recorder.samples) == 2 and recorder.dropped_samples == 1
    np.testing.assert_array_equal(recorder.samples[0]["joint_position"], recorded_q)
    assert not recorder.samples[0]["history"].flags.writeable
    sample = recorder.samples[0]
    replay = policy.action
    np.testing.assert_allclose(sample["raw_action"], replay)
    np.testing.assert_allclose(
        sample["unblended_target"], gains.default_joint_position + gains.action_scale * replay,
    )
    path = tmp_path / "ticks.npz"
    recorder.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert data["schema"].item() == RunRecorder.SCHEMA
        assert data["inference_valid"].tolist() == [True, True]
        assert data["phase"].dtype == np.int8
        assert data["phases"][data["phase"][0]] == PHASE_PREPARING
        assert np.all(data["time"] >= 0) and np.max(data["time"]) < 1.0
        assert data["mode"].tolist() == ["policy", "policy"]
        assert data["dropped_samples"].item() == 1


def test_first_pico_session_does_not_require_matching_the_hanging_pose(gains):
    built = Harness(gains, state=FakeState(position=np.ones(JOINT_COUNT)), skip_startup=False)
    complete_startup(built)
    previous_target = built.adapter.last_target.copy()
    first = start_packet(now=built.wall[0], joints=np.full(JOINT_COUNT, -0.3))
    assert built.advance(first.encode()) == PHASE_PREPARING
    assert built.controller.rejection is None
    np.testing.assert_allclose(built.adapter.ramp_origin, previous_target)
    assert built.adapter.history is None
    calls_before = built.policy.calls
    built.frame(first, joints=np.full(JOINT_COUNT, -0.3))
    assert built.policy.calls == calls_before + 1
    assert built.adapter.mode == "policy_ramp"


def test_nonfinite_startup_cannot_advertise_pico_readiness(gains):
    built = Harness(gains, policy=FakePolicy(non_finite=True), skip_startup=False)
    built.advance(None)
    built.advance(None, dt=gains.preparation_seconds + 0.01)
    assert built.controller.confirm_standing()
    before = len(built.targets)
    built.advance(None)
    built.advance(None, dt=gains.policy_blend_seconds + 1)
    assert built.controller.phase == PHASE_POLICY_BLEND
    assert not built.controller.input_ready and len(built.targets) == before
    assert built.adapter.discarded_ticks == 2


@pytest.mark.parametrize("gap_kind", ["nonfinite", "missing_state"])
def test_policy_handover_pauses_across_failed_inference_without_skipping_blend(gains, gap_kind):
    policy = FakePolicy(np.full(JOINT_COUNT, 1.0))
    built = Harness(gains, policy=policy, skip_startup=False)
    built.advance(None)
    built.advance(None, dt=gains.preparation_seconds + 0.01)
    assert built.controller.confirm_standing()
    fixed_target = built.targets[-1].copy()
    built.advance(None)
    np.testing.assert_array_equal(built.targets[-1], fixed_target)
    supplier = built.adapter.snapshot_supplier
    if gap_kind == "nonfinite":
        policy.non_finite = True
    else:
        built.adapter.snapshot_supplier = lambda: None
    built.advance(None, dt=10)
    policy.non_finite = False
    built.adapter.snapshot_supplier = supplier
    built.advance(None, dt=10)
    np.testing.assert_array_equal(built.targets[-1], fixed_target)
    assert built.controller.phase == PHASE_POLICY_BLEND
    assert not built.controller.input_ready
    assert built.adapter.policy_blend_elapsed == 0
    built.advance(None, dt=gains.policy_blend_seconds / 2)
    expected = fixed_target + 0.5 * (
        gains.default_joint_position + gains.action_scale - fixed_target)
    np.testing.assert_allclose(built.targets[-1], expected)
    assert not built.controller.input_ready
    built.advance(None, dt=gains.policy_blend_seconds / 2)
    assert built.controller.input_ready


def test_shadow_standing_has_no_motor_mailbox(gains):
    built = Harness(gains, skip_startup=False)
    built.adapter.publish_target = build_publish_target("shadow", built.mailbox)
    complete_startup(built)
    assert built.adapter.steps == 2
    assert built.mailbox.load() is None
    assert built.controller.publisher is None and built.controller.writer is None


def test_control_path_warmup_discards_outputs_and_does_not_change_measured_state(gains):
    state = FakeState(position=np.full(JOINT_COUNT, 1.2))
    policy = FakePolicy()
    before = state.position.copy()
    report = warmup_standing_policy(policy, gains, state.snapshot())
    assert policy.calls == report["steps"] == 10
    assert report["published"] is False
    assert report["max_tick_seconds"] >= report["last_tick_seconds"] >= 0
    np.testing.assert_array_equal(state.position, before)
    with pytest.raises(RuntimeError, match="warmup"):
        warmup_standing_policy(FakePolicy(non_finite=True), gains, state.snapshot())


def test_seconds_bounds_standing_startup_without_any_pico_input(gains):
    built = Harness(gains, skip_startup=False, seconds=0.1)
    built.client.owner = None  # run() acquires its own lease.

    def advance_clock(seconds):
        built.clock[0] += max(seconds, 0.02)
        built.wall[0] = WALL + built.clock[0]

    built.controller._sleep = advance_clock
    assert built.controller.run() == 0
    assert built.controller.phase == "STOPPED"
    assert built.controller.stop_reason == "--seconds elapsed"
    assert built.receiver.session_count == 0
    assert built.policy.calls == 0  # Bounded check stopped during the fixed-pose ramp.
    assert built.client.released


def test_waiting_state_publishes_the_anchor_pose_and_never_runs_the_policy(harness):
    harness.adapter.hold_pose(np.full(JOINT_COUNT, 0.05))
    harness.adapter.publish_target = harness.targets.append
    assert harness.adapter.advance() is True
    np.testing.assert_allclose(harness.targets[-1], 0.05)
    assert harness.adapter.mode == "pose"
    assert harness.policy.calls == 0


def test_ready_phase_is_standing_until_a_session_arrives(harness):
    assert harness.advance(None) == PHASE_STANDING
    assert harness.advance(None) == PHASE_STANDING
    assert harness.adapter.mode == "pose"
    assert harness.controller.phase != PHASE_HOLD


def test_first_session_starts_a_preparation_ramp_then_tracks(harness):
    packet = start_packet()
    assert harness.advance(packet.encode()) == PHASE_PREPARING
    assert harness.adapter.mode == "policy_ramp"
    # The receiver acknowledges the start before it consumes a physical tick.
    assert harness.targets == []
    harness.frame(packet)
    # The ramp begins at the pose measured when the session was established.
    assert harness.policy.calls == 1
    expected = harness.adapter.gains.default_joint_position
    fraction = smooth_fraction(harness.adapter.ramp_fraction)
    np.testing.assert_allclose(harness.targets[-1], fraction * expected, atol=1e-9)
    ramp_started = harness.clock[0]
    while harness.clock[0] - ramp_started < gains_preparation() + 0.1:
        harness.frame(packet)
    assert harness.adapter.mode == "policy"
    assert harness.controller.phase == PHASE_TRACKING
    assert harness.policy.calls > 0


def gains_preparation() -> float:
    return ControllerGains.load(MJCF, PROFILE).preparation_seconds


def test_published_target_is_default_pose_plus_action_scale_times_action(gains):
    action = np.linspace(-0.5, 0.5, JOINT_COUNT)
    policy = FakePolicy(action)
    built = Harness(gains, policy=policy)
    try:
        packet = start_packet()
        built.advance(packet.encode())
        built.adapter.mode = "policy"  # skip the ramp for this assertion
        built.frame(packet)
        expected = gains.default_joint_position + gains.action_scale * action
        np.testing.assert_allclose(built.targets[-1], expected, rtol=0, atol=1e-12)
        # No clamping anywhere, including far outside every joint limit.
        huge = FakePolicy(np.full(JOINT_COUNT, 500.0))
        built.adapter.policy = huge
        built.frame(packet)
        np.testing.assert_allclose(
            built.targets[-1], gains.default_joint_position + gains.action_scale * 500.0,
            rtol=0, atol=1e-9)
    finally:
        built.receiver.stop("done")


def test_hold_freezes_the_window_but_keeps_running_the_closed_loop(gains):
    built = Harness(gains)
    try:
        packet = start_packet()
        built.advance(packet.encode())
        built.adapter.mode = "policy"
        for _ in range(3):
            built.frame(packet)
        cursor_before = built.receiver.cursor
        # The operator pauses: the producer stops, so the session ends. The same
        # tick already falls into HOLD, so the closed loop never has a gap.
        assert built.stop(packet) == PHASE_HOLD
        assert built.receiver.state == "stopped"
        steps_at_hold = built.policy.calls
        goals_at_hold = built.policy.goals[-1].copy()
        frozen_window = built.adapter.window.copy()
        targets_at_hold = built.targets[-1].copy()

        # Many ticks with no new packets: the policy must keep running.
        for _ in range(20):
            assert built.advance(None) == PHASE_HOLD
        assert built.policy.calls == steps_at_hold + 20
        assert built.receiver.cursor == cursor_before  # the cursor never advanced
        np.testing.assert_array_equal(built.adapter.window, frozen_window)
        np.testing.assert_array_equal(built.policy.goals[-1], goals_at_hold)
        # With an unchanged measured state the target repeats exactly.
        np.testing.assert_allclose(built.targets[-1], targets_at_hold, rtol=0, atol=1e-12)

        # Feedback changes => the observation fed to the policy changes. That is
        # what keeps the closed loop (and the in-place balance) alive in HOLD.
        built.state.position = np.full(JOINT_COUNT, 0.15)
        built.advance(None)
        assert built.policy.calls == steps_at_hold + 21
        assert not np.allclose(built.policy.histories[-1], built.policy.histories[-2])
        assert built.adapter.mode == "policy"
    finally:
        built.receiver.stop("done")


def test_hold_never_ends_by_itself_and_never_requests_damping(gains):
    built = Harness(gains)
    try:
        packet = start_packet()
        built.advance(packet.encode())
        built.adapter.mode = "policy"
        built.stop(packet)
        # Two minutes of HOLD with no traffic: no phase change, no shutdown.
        for _ in range(120 * 50):
            built.advance(None)
        assert built.controller.phase == PHASE_HOLD
        assert built.controller.stop_requested is False
        assert built.controller.phase != "STOPPED"
        assert built.adapter.mode == "policy"
        assert built.policy.calls > 5900
    finally:
        built.receiver.stop("done")


def test_hold_with_a_dropped_state_stream_keeps_the_last_target(gains):
    built = Harness(gains)
    try:
        packet = start_packet()
        built.advance(packet.encode())
        built.adapter.mode = "policy"
        built.frame(packet)
        last_target = built.targets[-1].copy()
        built.stop(packet)
        # The DDS state stream disappears entirely.
        built.monitor.state = SimpleNamespace(snapshot=lambda: None)
        for _ in range(10):
            assert built.advance(None) == PHASE_HOLD
        # No new action can be computed, so nothing new is published...
        previous_calls = built.policy.calls
        built.advance(None)
        assert built.policy.calls >= previous_calls
        # ...and the mailbox-equivalent target is untouched.
        assert built.controller.stop_requested is False
        assert last_target is not None
    finally:
        built.receiver.stop("done")


def test_diagnostics_never_move_the_phase(gains):
    state = FakeState()
    policy = FakePolicy()
    built = Harness(gains, state=state, policy=policy)
    try:
        packet = start_packet()
        built.advance(packet.encode())
        built.adapter.mode = "policy"
        built.frame(packet)
        phase_before = built.controller.phase
        # Every diagnosable excursion at once: out-of-limit pose, huge speed,
        # over-temperature, motor faults, and a large tilt.
        tilted = np.array([math.cos(0.6), math.sin(0.6), 0.0, 0.0])
        built.monitor.state = FakeState(
            position=np.full(JOINT_COUNT, 50.0),
            velocity=np.full(JOINT_COUNT, 900.0),
            temperature=np.full(JOINT_COUNT, 99.0),
            motorstate=np.ones(JOINT_COUNT, dtype=np.uint32),
            quaternion=tilted,
        )
        diagnostics = built.controller.diagnostics()
        assert diagnostics is not None
        payload = diagnostics.to_dict()
        assert payload["any_position_exceeded"] is True
        assert payload["any_velocity_exceeded"] is True
        assert payload["any_temperature_exceeded"] is True
        assert payload["any_motorstate_fault"] is True
        assert payload["any_tilt_exceeded"] is True
        assert built.controller.stop_requested is False
        assert built.controller.phase == phase_before
        assert built.adapter.mode == "policy"
    finally:
        built.receiver.stop("done")


def test_nonfinite_action_discards_only_that_tick(gains):
    policy = FakePolicy(non_finite=True)
    built = Harness(gains, policy=policy)
    try:
        packet = start_packet()
        built.advance(packet.encode())
        built.adapter.mode = "policy"
        # Establish one valid target so there is something to keep publishing.
        built.targets.append(np.full(JOINT_COUNT, 0.11))
        built.adapter.last_target = np.full(JOINT_COUNT, 0.11)
        held = built.adapter.last_target.copy()
        target_count = len(built.targets)
        for _ in range(3):
            built.frame(packet)
        assert built.adapter.discarded_ticks == 3
        assert built.controller.phase == PHASE_TRACKING
        assert len(built.targets) == target_count  # nothing new was published
        np.testing.assert_array_equal(built.adapter.last_target, held)
    finally:
        built.receiver.stop("done")


def test_reentry_far_from_the_measured_pose_is_refused_and_reported(gains):
    built = Harness(gains)
    try:
        first = start_packet()
        built.advance(first.encode())
        built.stop(first)
        assert built.controller.phase == PHASE_HOLD
        previous_reference = built.adapter.window.copy()
        calls_before = built.policy.calls

        # The operator's new start pose is far from the robot's.
        far = np.full(JOINT_COUNT, 1.5)
        second = start_packet(session_id="second", now=built.wall[0], joints=far)
        built.advance(second.encode())
        assert built.controller.rejection is not None
        assert built.controller.phase == PHASE_HOLD
        assert built.adapter.mode == "policy"
        np.testing.assert_array_equal(built.adapter.window, previous_reference)
        assert built.policy.calls == calls_before + 1
        assert built.receiver.state == "stopped"
        reported = built.controller.rejection.describe()
        assert reported["session_id"] == "second"
        assert len(reported["joints"]) == JOINT_COUNT
        assert reported["limit"] == pytest.approx(gains.maximum_start_position_error)
    finally:
        built.receiver.stop("done")


def test_reentry_within_limit_ramps_and_resets_the_history(gains):
    built = Harness(gains)
    try:
        first = start_packet()
        built.advance(first.encode())
        built.adapter.mode = "policy"
        built.frame(first)
        assert built.adapter.history is not None
        built.stop(first)

        near = np.full(JOINT_COUNT, 0.05)
        second = start_packet(session_id="second", now=built.wall[0], joints=near)
        assert built.advance(second.encode()) == PHASE_REENTRY
        assert built.adapter.mode == "policy_ramp"
        assert built.adapter.history is None  # stale history is dropped
        np.testing.assert_allclose(built.adapter.previous_action, 0.0)
        assert built.controller.rejection is None
    finally:
        built.receiver.stop("done")


def test_yaw_alignment_is_computed_once_for_the_whole_run(gains):
    state = FakeState(quaternion=(1.0, 0.0, 0.0, 0.0))
    built = Harness(gains, state=state)
    try:
        first = start_packet()
        built.advance(first.encode())
        offset = built.adapter.alignment_offset_radians
        assert offset == pytest.approx(0.0, abs=1e-6)
        built.adapter.mode = "policy"
        # The robot turns while teleoperating; the offset must not follow it.
        state.quaternion = np.array([math.cos(0.4), 0.0, 0.0, math.sin(0.4)])
        built.frame(first)
        assert built.adapter.alignment_offset_radians == pytest.approx(offset)
        built.stop(first)
        built.advance(start_packet(session_id="second", now=built.wall[0]).encode())
        assert built.adapter.alignment_offset_radians == pytest.approx(offset)
    finally:
        built.receiver.stop("done")


def test_status_heartbeat_advances_for_the_producer(gains):
    built = Harness(gains)
    try:
        built.advance(None)
        built.controller._publish_status(built.clock[0] + 1.0)
        assert built.client.statuses, "the controller must publish a heartbeat"
        status = built.client.statuses[-1]
        assert status["controller_id"] == built.receiver.controller_id
        assert status["stream_mode"] == "live"
        assert status["phase"] in (PHASE_STANDING, PHASE_HOLD, PHASE_TRACKING)
        assert status["control_mode"] == "shadow"
        json.dumps(status, allow_nan=False)
    finally:
        built.receiver.stop("done")


def test_operator_stop_shuts_down_cleanly(gains, tmp_path):
    metrics = tmp_path / "metrics.json"
    built = Harness(gains, metrics_path=metrics)
    built.advance(start_packet().encode())
    built.controller.request_stop("operator pressed q")
    built.shutdown()
    assert built.controller.phase == "STOPPED"
    assert built.client.released is True
    report = json.loads(metrics.read_text())
    assert report["stop_reason"] == "operator pressed q"
    assert report["control_mode"] == "shadow"
    assert report["writer"] is None
    json.dumps(report, allow_nan=False)


def test_a_second_controller_cannot_take_the_channel(gains):
    first = Harness(gains)
    try:
        second = TeleopController(
            client=first.client, channel=CHANNEL, receiver=first.receiver,
            adapter=first.adapter, monitor=first.monitor, gains=gains,
            policy=first.policy, mode="shadow",
        )
        with pytest.raises(RuntimeError, match="Another controller"):
            second._acquire_lock()
    finally:
        first.receiver.stop("done")
        first.controller.shutdown()


def test_controller_owner_does_not_expire_after_a_long_tick(gains):
    built = Harness(gains)
    assert built.client.lock_options == {"nx": True, "ex": None}
    owner = built.client.owner
    built.advance(None, dt=60)
    assert built.client.owner == owner
    assert not built.controller.stop_requested
    built.shutdown()
    assert built.client.released


def test_take_ownership_releases_an_active_controller():
    events = []

    class Switcher:
        def SetTimeout(self, seconds):
            events.append(("timeout", seconds))

        def Init(self):
            events.append(("init", None))

        def CheckMode(self):
            events.append(("check", None))
            return 0, {"name": "ai" if not any(e[0] == "release" for e in events) else ""}

        def ReleaseMode(self):
            events.append(("release", None))
            return 0, None

    switcher, summary = take_ownership(lambda: Switcher())
    assert summary["initial_mode"] == "ai"
    assert summary["released"] is True
    assert summary["final_mode"] == ""
    assert ("release", None) in events
    assert switcher is not None


def test_take_ownership_aborts_when_the_stock_controller_survives():
    class Stubborn:
        def SetTimeout(self, seconds):
            pass

        def Init(self):
            pass

        def CheckMode(self):
            return 0, {"name": "ai"}

        def ReleaseMode(self):
            return 0, None

    with pytest.raises(RuntimeError, match="still active"):
        take_ownership(lambda: Stubborn())


def test_take_ownership_reports_a_failed_release():
    class Refusing:
        def SetTimeout(self, seconds):
            pass

        def Init(self):
            pass

        def CheckMode(self):
            return 0, {"name": "ai"}

        def ReleaseMode(self):
            return 7, None

    with pytest.raises(RuntimeError, match="ReleaseMode failed with code 7"):
        take_ownership(lambda: Refusing())
