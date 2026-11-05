"""LowCmd field parity, verbatim target pass-through, and the writer loop."""

from types import SimpleNamespace
import signal
import threading

import numpy as np
import pytest

from deployment.robot.gains import ControllerGains, PreparationMode
from deployment.robot.lifecycle import defer_sigint
from deployment.robot.lowcmd import (
    CommandMailbox, LowCommandWriter, build_low_command,
)
from deployment.robot.lowstate import JOINT_COUNT, MOTOR_SLOT_COUNT, message_crc
from deployment.robot.safety import damping_gains
from deployment.tests.fake_messages import make_low_cmd

PROFILE = "deployment/config/g1_gains.json"
MJCF = "data/g1_description/g1_29dof.xml"


@pytest.fixture(scope="module")
def gains() -> ControllerGains:
    return ControllerGains.load(MJCF, PROFILE)


def test_command_fields_match_the_native_writer(gains):
    position = np.linspace(-0.4, 0.4, JOINT_COUNT)
    message = build_low_command(position=position, mode_machine=5,
                                kp=gains.kp, kd=gains.kd, factory=make_low_cmd)
    assert message.mode_pr == 0
    assert message.mode_machine == 5
    for index in range(JOINT_COUNT):
        motor = message.motor_cmd[index]
        assert motor.mode == 1
        assert motor.q == pytest.approx(float(position[index]))
        assert motor.dq == 0.0
        assert motor.tau == 0.0
        assert motor.kp == pytest.approx(float(gains.kp[index]))
        assert motor.kd == pytest.approx(float(gains.kd[index]))
    # Slots 29..34 must stay untouched so no hand motor is ever commanded.
    for index in range(JOINT_COUNT, MOTOR_SLOT_COUNT):
        motor = message.motor_cmd[index]
        assert motor.mode == 0
        assert motor.q == 0.0 and motor.kp == 0.0 and motor.kd == 0.0
    assert message.crc == message_crc(message)


@pytest.mark.parametrize("positions", [
    np.full(JOINT_COUNT, 100.0),                      # far outside every joint limit
    np.full(JOINT_COUNT, -100.0),
    np.linspace(-3.0, 3.0, JOINT_COUNT),              # a single-step jump everywhere
])
def test_target_is_published_verbatim_with_no_clamping(gains, positions):
    message = build_low_command(position=positions, mode_machine=5,
                                kp=gains.kp, kd=gains.kd, factory=make_low_cmd)
    for index in range(JOINT_COUNT):
        assert message.motor_cmd[index].q == pytest.approx(positions[index])


def test_profile_uses_sonic_hip_pitch_gains_and_preserves_baseline_elsewhere(gains):
    from deployment.common.contract import robot_parameters

    parameters = robot_parameters(MJCF)
    expected_kp = np.asarray(parameters["kp"], dtype=np.float64)
    expected_kd = np.asarray(parameters["kd"], dtype=np.float64)
    sonic_hip_kp = 99.098427782326
    sonic_hip_kd = 6.308801853677
    expected_kp[[0, 6]] = sonic_hip_kp
    expected_kd[[0, 6]] = sonic_hip_kd
    np.testing.assert_allclose(gains.kp, expected_kp)
    np.testing.assert_allclose(gains.kd, expected_kd)
    np.testing.assert_allclose(gains.torque_limit, parameters["effort_limit"])
    np.testing.assert_allclose(gains.action_scale, parameters["action_scale"])
    assert gains.lowstate_base_imu == "lowstate_base_imu"
    assert gains.preparation_mode is PreparationMode.MEASURED_Q_LINEAR
    assert gains.provenance["gain_overrides"] == ["kd", "kp"]
    assert gains.provenance["profile_migrations"] == []


def test_profile_must_declare_torso_as_pelvis(tmp_path):
    profile = tmp_path / "bad.json"
    profile.write_text('{"schema_version": 1, "lowstate_base_imu": "pelvis"}', encoding="utf-8")
    with pytest.raises(ValueError, match="lowstate_base_imu"):
        ControllerGains.load(MJCF, profile)


def test_legacy_imu_aliases_report_migrations_and_conflicts(tmp_path):
    profile = tmp_path / "legacy.json"
    profile.write_text(
        '{"imu_frame": "torso_as_pelvis", "sensor_to_pelvis_wxyz": [1, 0, 0, 0]}',
        encoding="utf-8",
    )
    loaded = ControllerGains.load(MJCF, profile)
    assert loaded.provenance["profile_migrations"] == [
        {"from": "imu_frame", "to": "lowstate_base_imu"},
        {"from": "torso_as_pelvis", "to": "lowstate_base_imu"},
        {"from": "sensor_to_pelvis_wxyz", "to": "sensor_to_policy_base_wxyz"},
    ]

    profile.write_text(
        '{"lowstate_base_imu": "torso_as_pelvis", "imu_frame": "torso_as_pelvis"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting profile keys"):
        ControllerGains.load(MJCF, profile)


def test_preparation_mode_is_finite_and_policy_blend_may_be_zero(tmp_path):
    profile = tmp_path / "preparation.json"
    profile.write_text(
        '{"preparation_mode": "frozen_origin_smoothstep", "policy_blend_seconds": 0}',
        encoding="utf-8",
    )
    loaded = ControllerGains.load(MJCF, profile)
    assert loaded.preparation_mode is PreparationMode.FROZEN_ORIGIN_SMOOTHSTEP
    assert loaded.policy_blend_seconds == 0

    profile.write_text('{"preparation_mode": "unbounded"}', encoding="utf-8")
    with pytest.raises(ValueError, match="preparation_mode"):
        ControllerGains.load(MJCF, profile)
    profile.write_text('{"policy_blend_seconds": -0.1}', encoding="utf-8")
    with pytest.raises(ValueError, match="nonnegative"):
        ControllerGains.load(MJCF, profile)


def test_profile_rejects_a_mismatched_policy_pin(tmp_path):
    profile = tmp_path / "pinned.json"
    profile.write_text('{"schema_version": 1, "policy_sha256": "' + "0" * 64 + '"}',
                       encoding="utf-8")
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"not the pinned file")
    with pytest.raises(ValueError, match="policy_sha256 mismatch"):
        ControllerGains.load(MJCF, profile, policy_path=policy)
    with pytest.raises(ValueError, match="requires --policy"):
        ControllerGains.load(MJCF, profile)


def test_profile_scalar_override_broadcasts_to_every_joint(tmp_path):
    profile = tmp_path / "scalar.json"
    profile.write_text('{"schema_version": 1, "damping_kd": 3.5}', encoding="utf-8")
    loaded = ControllerGains.load(MJCF, profile)
    np.testing.assert_allclose(loaded.damping_kd, 3.5)
    assert loaded.provenance["gain_overrides"] == ["damping_kd"]


def test_damping_gains_saturate_against_speed_and_torque_limit(gains):
    velocity = np.full(JOINT_COUNT, 0.0)
    kp, kd = damping_gains(velocity, gains)
    np.testing.assert_allclose(kp, 0.0)
    np.testing.assert_allclose(kd, gains.damping_kd)

    fast = np.full(JOINT_COUNT, 1e6)
    _, kd_fast = damping_gains(fast, gains)
    np.testing.assert_allclose(kd_fast, gains.torque_limit / 1e6, atol=1e-12)
    assert np.all(kd_fast <= gains.damping_kd)


class FakeClock:
    """Deterministic time source; ``sleep`` can stop the writer on cue."""

    def __init__(self, on_sleep=None):
        self.elapsed = 0.0
        self.sleeps = 0
        self.on_sleep = on_sleep

    def monotonic(self):
        return self.elapsed

    def sleep(self, seconds):
        self.sleeps += 1
        self.elapsed += max(0.0, seconds)
        if self.on_sleep is not None:
            self.on_sleep(self)


def run_writer(gains, *, periods: int, command=None):
    published = []
    clock = FakeClock()
    writer = LowCommandWriter(
        lambda message: published.append(message) or True, gains,
        snapshot_supplier=lambda: None, factory=make_low_cmd,
        clock=clock.monotonic, sleep=clock.sleep,
    )
    if command is not None:
        writer.mailbox.store(command, now=0.0)
    clock.on_sleep = lambda state: writer._stop.set() if state.sleeps >= periods else None
    writer._thread = None
    writer._run()
    return writer, published


def test_writer_publishes_the_mailbox_target_every_period(gains):
    writer, published = run_writer(gains, periods=5, command=np.zeros(JOINT_COUNT))
    assert writer.sends == 5
    assert len(published) == 5
    assert all(message.motor_cmd[0].q == 0.0 for message in published)


def test_writer_publishes_nothing_before_a_target_exists(gains):
    writer, published = run_writer(gains, periods=3)
    assert writer.sends == 0
    assert published == []
    assert writer.damping_skipped is False


def test_writer_keeps_publishing_when_the_state_stops_arriving(gains):
    """A missing state does not stop publication; only operator stop adds damping."""
    writer, published = run_writer(gains, periods=4, command=np.full(JOINT_COUNT, 0.25))
    assert writer.sends == 4
    assert all(message.mode_machine == 0 for message in published)  # no state available
    np.testing.assert_allclose([m.motor_cmd[7].q for m in published], 0.25)


def test_writer_resynchronises_instead_of_replaying_missed_periods(gains):
    state = {"jumped": False}
    published = []

    def sleep(seconds):
        state["elapsed"] += max(0.0, seconds)
        if not state["jumped"]:
            # Simulate one long stall of 5 s; the loop must not emit a burst.
            state["jumped"] = True
            state["elapsed"] += 5.0
            return
        if len(published) >= 3:
            writer._stop.set()

    state["elapsed"] = 0.0
    clock = SimpleNamespace(monotonic=lambda: state["elapsed"])
    writer = LowCommandWriter(
        lambda message: published.append(message) or True, gains,
        snapshot_supplier=lambda: None, factory=make_low_cmd,
        period=0.002, max_lateness=0.02, clock=clock.monotonic, sleep=sleep,
    )
    writer.mailbox.store(np.zeros(JOINT_COUNT), now=0.0)
    writer._run()
    assert writer.periods_late >= 1
    assert writer.sends == len(published)
    assert writer.sends < 20  # a burst would have produced hundreds


def test_operator_stop_sends_bounded_damping_and_then_goes_quiet(gains):
    published = []
    clock = FakeClock()
    snapshot = SimpleNamespace(
        joint_velocity=np.full(JOINT_COUNT, 0.5),
        joint_position=np.zeros(JOINT_COUNT),
        mode_machine=5,
        age_seconds=lambda now=None: 0.0,
    )
    writer = LowCommandWriter(
        lambda message: published.append(message) or True, gains,
        snapshot_supplier=lambda: snapshot, factory=make_low_cmd,
        clock=clock.monotonic, sleep=clock.sleep,
    )
    writer.mailbox.store(np.zeros(JOINT_COUNT), now=0.0)
    clock.on_sleep = lambda state: writer._stop.set() if state.sleeps >= 2 else None
    writer._run()
    damping = [message for message in published if message.motor_cmd[0].kp == 0.0]
    assert damping, "operator stop must emit damping"
    assert writer.damping_sends == len(damping)
    assert all(message.motor_cmd[0].kd > 0 for message in damping)
    assert all(message.motor_cmd[0].q == 0.0 for message in damping)
    assert writer.damping_skipped is False
    # Damping is bounded by shutdown_seconds, not open-ended.
    assert clock.elapsed < gains.shutdown_seconds + 0.5


def test_damping_is_skipped_without_fresh_feedback(gains):
    published = []
    clock = FakeClock()
    stale = SimpleNamespace(
        joint_velocity=np.zeros(JOINT_COUNT), joint_position=np.zeros(JOINT_COUNT),
        mode_machine=5, age_seconds=lambda now=None: 10.0,
    )
    writer = LowCommandWriter(
        lambda message: published.append(message) or True, gains,
        snapshot_supplier=lambda: stale, factory=make_low_cmd,
        clock=clock.monotonic, sleep=clock.sleep,
    )
    writer.mailbox.store(np.zeros(JOINT_COUNT), now=0.0)
    clock.on_sleep = lambda state: writer._stop.set()
    writer._run()
    assert writer.damping_sends == 0
    assert writer.damping_skipped is True


def test_mailbox_hands_off_copies_not_references():
    mailbox = CommandMailbox()
    source = np.zeros(JOINT_COUNT)
    mailbox.store(source, now=1.0)
    source[:] = 5.0
    command = mailbox.load()
    assert command is not None
    np.testing.assert_allclose(command.position, 0.0)
    assert command.age_seconds(now=1.5) == pytest.approx(0.5)
    assert mailbox.stores == 1


def make_fresh_snapshot():
    return SimpleNamespace(
        joint_velocity=np.full(JOINT_COUNT, 0.5),
        joint_position=np.zeros(JOINT_COUNT),
        mode_machine=5,
        age_seconds=lambda now=None: 0.0,
    )


@pytest.mark.parametrize("blocked_phase", ["publishing", "damping"])
def test_stop_timeout_retains_live_writer_until_released(gains, blocked_phase):
    entered_publish = threading.Event()
    release_publish = threading.Event()
    clock = FakeClock()
    snapshot = make_fresh_snapshot()

    def publish(message):
        phase = "damping" if message.motor_cmd[0].kp == 0.0 else "publishing"
        if phase == blocked_phase:
            entered_publish.set()
            assert release_publish.wait(timeout=2.0), "test did not release publisher"
        if blocked_phase == "damping" and phase == "publishing":
            writer._stop.set()

    writer = LowCommandWriter(
        publish, gains, snapshot_supplier=lambda: snapshot, factory=make_low_cmd,
        clock=clock.monotonic, sleep=clock.sleep,
    )
    writer.mailbox.store(np.zeros(JOINT_COUNT))
    writer.start()
    original_thread = writer._thread
    try:
        assert entered_publish.wait(timeout=1.0)
        with pytest.raises(RuntimeError, match="publisher must remain open"):
            writer.stop(timeout=0.0)
        assert writer._thread is original_thread
        assert writer.is_running
        assert not writer.finished
        assert not writer.is_joined
        statistics = writer.statistics()
        assert statistics["active"] is True
        assert statistics["finished"] is False
        assert statistics["joined"] is False
        assert statistics["error"] is None
    finally:
        release_publish.set()
        writer.stop(timeout=1.0)
    assert writer._thread is None
    assert not writer.is_running
    assert writer.finished
    assert writer.is_joined
    sends_after_join = writer.sends + writer.damping_sends
    writer.stop(timeout=0.0)
    assert writer.sends + writer.damping_sends == sends_after_join
    assert writer.statistics()["active"] is False
    assert writer.statistics()["finished"] is True
    assert writer.statistics()["joined"] is True
    with pytest.raises(RuntimeError, match="cannot be restarted"):
        writer.start()


@pytest.mark.parametrize("damping_fails", [False, True])
def test_publish_failure_attempts_damping_and_records_both_errors(
        gains, damping_fails, monkeypatch):
    thread_failures = []
    monkeypatch.setattr(threading, "excepthook", thread_failures.append)
    clock = FakeClock()
    published = []
    snapshot = make_fresh_snapshot()

    def publish(message):
        if message.motor_cmd[0].kp != 0.0:
            raise RuntimeError("primary publish failure")
        if damping_fails:
            raise ValueError("damping publish failure")
        published.append(message)

    writer = LowCommandWriter(
        publish, gains, snapshot_supplier=lambda: snapshot, factory=make_low_cmd,
        clock=clock.monotonic, sleep=clock.sleep,
    )
    writer.mailbox.store(np.zeros(JOINT_COUNT))
    writer.start()
    try:
        assert writer._finished.wait(timeout=1.0)
        assert writer.finished
        assert not writer.is_joined  # Completion alone does not release the handle.
    finally:
        writer.stop(timeout=1.0)
    assert thread_failures == []
    assert writer.finished and writer.is_joined
    assert "publishing failed: RuntimeError: primary publish failure" in writer.error
    assert writer.statistics()["error"] == writer.error
    if damping_fails:
        assert "damping failed: ValueError: damping publish failure" in writer.error
        assert writer.damping_sends == 0
    else:
        assert published
        assert writer.damping_sends == len(published)
        assert "damping failed" not in writer.error
        assert clock.elapsed < gains.shutdown_seconds + writer.period


@pytest.mark.parametrize("phase", ["publishing", "damping"])
def test_writer_does_not_swallow_base_exceptions(gains, phase):
    def publish(message):
        raise KeyboardInterrupt("not a normal writer failure")

    writer = LowCommandWriter(
        publish, gains, snapshot_supplier=make_fresh_snapshot, factory=make_low_cmd,
    )
    writer.mailbox.store(np.zeros(JOINT_COUNT))
    if phase == "damping":
        writer._stop.set()
    with pytest.raises(KeyboardInterrupt, match="not a normal writer failure"):
        writer._run()
    assert writer.finished
    assert writer.error is None


def test_stop_before_start_is_idempotent_and_prevents_start(gains):
    writer = LowCommandWriter(lambda message: None, gains, factory=make_low_cmd)
    writer.stop()
    writer.stop()
    assert writer.is_joined
    assert not writer.finished
    assert not writer.is_running
    with pytest.raises(RuntimeError, match="cannot be restarted"):
        writer.start()


def test_stop_shields_sigint_through_the_default_join(gains, capsys):
    previous_handler = signal.getsignal(signal.SIGINT)
    delivered_signals = []
    join_timeouts = []

    def custom_handler(signum, frame):
        delivered_signals.append(signum)

    def join(*, timeout):
        join_timeouts.append(timeout)
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)

    writer = LowCommandWriter(lambda message: None, gains, factory=make_low_cmd)
    writer._thread = SimpleNamespace(join=join, is_alive=lambda: False)
    signal.signal(signal.SIGINT, custom_handler)
    try:
        writer.stop()
        assert signal.getsignal(signal.SIGINT) is custom_handler
        assert delivered_signals == []
        assert join_timeouts == [2.0 + gains.shutdown_seconds]
        assert writer.is_joined
        assert capsys.readouterr().err.count("Shutdown in progress") == 1
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def test_defer_sigint_nests_and_restores_handler_after_exception(capsys):
    previous_handler = signal.getsignal(signal.SIGINT)
    delivered_signals = []

    def custom_handler(signum, frame):
        delivered_signals.append(signum)

    signal.signal(signal.SIGINT, custom_handler)
    try:
        with pytest.raises(ValueError, match="cleanup error"):
            with defer_sigint():
                signal.raise_signal(signal.SIGINT)
                outer_handler = signal.getsignal(signal.SIGINT)
                with defer_sigint():
                    signal.raise_signal(signal.SIGINT)
                assert signal.getsignal(signal.SIGINT) is outer_handler
                signal.raise_signal(signal.SIGINT)
                raise ValueError("cleanup error")
        assert signal.getsignal(signal.SIGINT) is custom_handler
        assert delivered_signals == []
        assert capsys.readouterr().err.count("Shutdown in progress") == 1
        signal.raise_signal(signal.SIGINT)
        assert delivered_signals == [signal.SIGINT]
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def test_defer_sigint_does_not_change_handlers_on_worker_threads(monkeypatch):
    original_handler = signal.getsignal(signal.SIGINT)
    completed = []

    def unexpected_signal_change(*arguments):
        raise AssertionError("worker must not install a signal handler")

    def run_worker():
        with defer_sigint():
            completed.append(signal.getsignal(signal.SIGINT))

    monkeypatch.setattr(signal, "signal", unexpected_signal_change)
    worker = threading.Thread(target=run_worker)
    worker.start()
    worker.join(timeout=1.0)
    assert not worker.is_alive()
    assert completed == [original_handler]
    assert signal.getsignal(signal.SIGINT) is original_handler
