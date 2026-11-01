"""Hardware-free resource ordering across interrupted and failed shutdowns."""

from dataclasses import replace
import signal
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from deployment.robot.control import cleanup_runtime
from deployment.robot.lowcmd import LowCommandWriter, WriterJoinTimeout
from deployment.tests.fake_messages import make_low_cmd
from deployment.tests.test_robot_control import Harness


@pytest.fixture
def gains():
    from deployment.robot.gains import ControllerGains

    return ControllerGains.load("data/g1_description/g1_29dof.xml",
                                "deployment/config/g1_gains.json")


def test_controller_keeps_publisher_open_until_damping_thread_is_joined(gains, tmp_path):
    entered_damping = threading.Event()
    release_damping = threading.Event()
    publisher_closed = threading.Event()
    writes_after_close = []
    built = Harness(gains, metrics_path=tmp_path / "metrics.json")

    def publish(message):
        if publisher_closed.is_set():
            writes_after_close.append(message)
        if message.motor_cmd[0].kp == 0:
            entered_damping.set()
            assert release_damping.wait(2), "test damping barrier was not released"
        return True

    writer = LowCommandWriter(
        publish, replace(gains, shutdown_seconds=0.01),
        snapshot_supplier=built.monitor.snapshot, factory=make_low_cmd,
    )
    writer.mailbox.store(np.zeros(29))
    writer.start()
    stop_calls = []
    original_stop = writer.stop

    def stop_with_short_wait():
        stop_calls.append(1)
        if len(stop_calls) == 1:
            with pytest.raises(RuntimeError, match="publisher must remain open"):
                original_stop(timeout=0)
            assert entered_damping.wait(1)
            assert writer.is_running and not writer.is_joined
            assert not publisher_closed.is_set()
            # Reproduce repeated Ctrl-C while shutdown owns all resources.
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGINT)
            release_damping.set()
            raise WriterJoinTimeout("Writer did not stop before timeout")
        original_stop(timeout=1)

    def close_publisher():
        assert writer.finished and writer.is_joined and not writer.is_running
        publisher_closed.set()

    writer.stop = stop_with_short_wait
    built.controller.writer = writer
    built.controller.publisher = SimpleNamespace(Close=close_publisher)
    try:
        built.shutdown()
        assert len(stop_calls) == 2
        assert publisher_closed.is_set()
        assert built.client.released
        assert not writes_after_close
        built.shutdown()  # Does not re-close the publisher or recreate metrics.
        assert len(stop_calls) == 2
    finally:
        release_damping.set()
        original_stop(timeout=1)


@pytest.mark.parametrize("has_controller", [False, True])
def test_partial_and_complete_runtime_cleanup_have_the_same_dependency_order(gains, has_controller):
    events = []
    writer = SimpleNamespace(is_joined=False, error=None)

    def stop():
        events.append("writer.join")
        writer.is_joined = True

    writer.stop = stop
    publisher = SimpleNamespace(Close=lambda: events.append("publisher.close"))
    monitor = SimpleNamespace(close=lambda: events.append("monitor.close"))
    client = SimpleNamespace(close=lambda: events.append("redis.close"))
    recorder = SimpleNamespace(save=lambda path: events.append("recording.save"))
    controller = None
    if has_controller:
        built = Harness(gains)
        controller = built.controller
        controller.writer, controller.publisher = writer, publisher
    cleanup_runtime(controller=controller, writer=writer, publisher=publisher,
                    monitor=monitor, client=client, recorder=recorder, record_path="unused.npz")
    assert events == ["writer.join", "publisher.close", "monitor.close",
                      "redis.close", "recording.save"]


def test_cleanup_never_closes_state_or_publisher_if_join_is_not_proven(gains):
    built = Harness(gains)
    events = []
    writer = SimpleNamespace(stop=lambda: None, is_joined=False, error=None)
    publisher = SimpleNamespace(Close=lambda: events.append("publisher"))
    built.controller.writer, built.controller.publisher = writer, publisher
    with pytest.raises(RuntimeError, match="refusing publisher close"):
        cleanup_runtime(controller=built.controller, writer=writer, publisher=publisher,
                        monitor=SimpleNamespace(close=lambda: events.append("monitor")),
                        client=SimpleNamespace(close=lambda: events.append("redis")))
    assert not events
    assert built.controller.publisher is publisher
    assert not built.controller._shutdown_complete
    assert not built.client.released


def test_startup_error_after_writer_start_still_joins_before_closing(gains):
    built = Harness(gains)
    built.client.owner = None
    built.controller.mode = "teleop"
    events = []
    writer = SimpleNamespace(is_joined=True, error=None)

    def start():
        events.append("start")
        writer.is_joined = False
        raise RuntimeError("failed after starting thread")

    def stop():
        events.append("join")
        writer.is_joined = True

    writer.start, writer.stop = start, stop
    built.controller.writer = writer
    built.controller.publisher = SimpleNamespace(Close=lambda: events.append("close"))
    with pytest.raises(RuntimeError, match="failed after starting thread"):
        built.controller.run()
    assert events == ["start", "join", "close"]
    assert built.client.released


def test_writer_failure_is_not_reported_as_successful_controller_exit(gains):
    built = Harness(gains)
    built.client.owner = None
    events = []
    writer = SimpleNamespace(error="publishing failed", is_joined=False)

    def stop():
        events.append("join")
        writer.is_joined = True

    writer.stop = stop
    built.controller.writer = writer
    built.controller.publisher = SimpleNamespace(Close=lambda: events.append("close"))
    with pytest.raises(RuntimeError, match="Motor writer failed"):
        built.controller.run()
    assert events == ["join", "close"]
    assert built.client.released


def test_false_sdk_write_result_is_recorded_as_failure(gains):
    writer = LowCommandWriter(
        lambda message: False, gains, snapshot_supplier=lambda: None, factory=make_low_cmd,
    )
    writer.mailbox.store(np.zeros(29))
    writer.start()
    assert writer._finished.wait(1)
    writer.stop(timeout=1)
    assert writer.sends == 0
    assert "DDS publisher returned failure" in writer.error


def test_standing_profile_is_validated_and_default_matches_trained_pose(gains, tmp_path):
    import json
    from deployment.robot.gains import ControllerGains

    np.testing.assert_array_equal(gains.standing_joint_position, gains.default_joint_position)
    profile = tmp_path / "standing.json"
    profile.write_text(json.dumps({"standing_joint_position": [100] * 29}))
    with pytest.raises(ValueError, match="standing_joint_position"):
        ControllerGains.load("data/g1_description/g1_29dof.xml", profile)
    profile.write_text(json.dumps({"policy_blend_seconds": 0}))
    with pytest.raises(ValueError, match="policy_blend_seconds"):
        ControllerGains.load("data/g1_description/g1_29dof.xml", profile)


def test_failed_thread_launch_does_not_leave_an_unjoinable_handle(gains, monkeypatch):
    def fail_launch(thread):
        raise RuntimeError("cannot start new thread")

    monkeypatch.setattr(threading.Thread, "start", fail_launch)
    writer = LowCommandWriter(lambda message: True, gains, factory=make_low_cmd)
    with pytest.raises(RuntimeError, match="cannot start new thread"):
        writer.start()
    assert writer.is_joined and not writer.is_running
    events = []
    cleanup_runtime(controller=None, writer=writer,
                    publisher=SimpleNamespace(Close=lambda: events.append("publisher")),
                    monitor=SimpleNamespace(close=lambda: events.append("monitor")), client=None)
    assert events == ["publisher", "monitor"]
