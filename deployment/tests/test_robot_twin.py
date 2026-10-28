"""Read-only kinematic twin: no physics stepping, no DDS, no display."""

from types import SimpleNamespace
import http.client
import json
import math
import urllib.error
import urllib.request

import numpy as np
import pytest

from deployment.robot.lowstate import JOINT_COUNT, LowCommandObserver
from deployment.robot.twin import (
    FrameSlot, KinematicTwin, ReferencePreview, TwinRunner, TwinStore,
    nominal_reference, start_http_server,
)
from deployment.streaming.live import LiveReferencePacket

MJCF = "data/g1_description/g1_29dof.xml"


def snapshot(*, position=None, quaternion=(1.0, 0.0, 0.0, 0.0), received_at=0.0,
             index=1):
    return SimpleNamespace(
        joint_position=(np.zeros(JOINT_COUNT) if position is None
                        else np.asarray(position, dtype=np.float32)),
        joint_velocity=np.zeros(JOINT_COUNT, dtype=np.float32),
        measured_torque=np.zeros(JOINT_COUNT, dtype=np.float32),
        temperature=np.full(JOINT_COUNT, 30.0, dtype=np.float32),
        motorstate=np.zeros(JOINT_COUNT, dtype=np.uint32),
        root_quaternion_wxyz=np.asarray(quaternion, dtype=np.float32),
        angular_velocity_body=np.zeros(3, dtype=np.float32),
        mode_pr=0, mode_machine=5, tick=index,
        received_at=received_at, accepted_index=index,
        age_seconds=lambda now=None: 0.0,
    )


def reference_row(*, yaw=0.0, joints=None) -> np.ndarray:
    row = np.zeros(71)
    row[2] = 0.78
    row[3] = math.cos(yaw / 2)
    row[6] = math.sin(yaw / 2)
    row[7:36] = np.zeros(JOINT_COUNT) if joints is None else joints
    return row


def test_nominal_reference_is_a_finite_standing_row():
    from deployment.common.contract import robot_parameters

    parameters = robot_parameters(MJCF)
    row = nominal_reference(parameters, 0.78)
    assert row.shape == (2, 71)
    assert np.isfinite(row).all()
    np.testing.assert_allclose(row[:, 2], 0.78)
    np.testing.assert_allclose(row[:, 3], 1.0)
    np.testing.assert_allclose(row[:, 7:36],
                               np.tile(parameters["default_joint_position"], (2, 1)))


@pytest.fixture(scope="module")
def twin() -> KinematicTwin:
    return KinematicTwin(MJCF, root_height=0.78, width=64, height=48)


def test_measured_state_is_applied_without_stepping_physics(twin):
    position = np.linspace(-0.3, 0.3, JOINT_COUNT)
    twin.apply_measured(snapshot(position=position, quaternion=(1.0, 0.0, 0.0, 0.0)))
    np.testing.assert_allclose(twin.data.qpos[twin.mapping.qpos_addresses], position,
                               atol=1e-6)
    root = twin.mapping.root_qpos_address
    np.testing.assert_allclose(twin.data.qpos[root:root + 3], [0.0, 0.0, 0.78])
    np.testing.assert_allclose(twin.data.qpos[root + 3:root + 7], [1, 0, 0, 0], atol=1e-6)
    # A display model must own neither velocity nor generalised force.
    np.testing.assert_allclose(twin.data.qvel, 0.0)
    np.testing.assert_allclose(twin.data.qfrc_applied, 0.0)
    assert float(twin.data.time) == 0.0  # mj_step never ran


def test_ghost_never_touches_the_measured_state(twin):
    twin.apply_measured(snapshot(position=np.zeros(JOINT_COUNT)))
    measured_before = twin.data.qpos.copy()
    row = reference_row(yaw=0.5, joints=np.full(JOINT_COUNT, 0.2))
    assert twin.apply_ghost("reference", row, anchor_xy=True) is True
    np.testing.assert_array_equal(twin.data.qpos, measured_before)
    ghost = twin.extra_poses["reference"]
    np.testing.assert_allclose(ghost.qpos[twin.mapping.qpos_addresses], 0.2, atol=1e-6)
    # XY is anchored to the measured body, so only the reference's z and yaw differ.
    root = twin.mapping.root_qpos_address
    np.testing.assert_allclose(ghost.qpos[root:root + 2],
                               measured_before[root:root + 2], atol=1e-6)
    assert twin.apply_ghost("reference", None) is False
    assert twin.apply_ghost("reference", np.zeros(70)) is False


def test_ghost_yaw_offset_matches_a_manual_rotation(twin):
    twin.apply_measured(snapshot(position=np.zeros(JOINT_COUNT)))
    twin.apply_ghost("reference", reference_row(yaw=0.0), yaw_offset_radians=0.4)
    ghost = twin.extra_poses["reference"]
    root = twin.mapping.root_qpos_address
    quaternion = ghost.qpos[root + 3:root + 7]
    assert float(quaternion[0]) == pytest.approx(math.cos(0.2), abs=1e-6)
    assert float(quaternion[3]) == pytest.approx(math.sin(0.2), abs=1e-6)


def test_command_ghost_uses_the_measured_root(twin):
    twin.apply_measured(snapshot(position=np.zeros(JOINT_COUNT)))
    target = np.full(JOINT_COUNT, 0.35)
    assert twin.apply_pose_target("command", target) is True
    ghost = twin.extra_poses["command"]
    np.testing.assert_allclose(ghost.qpos[twin.mapping.qpos_addresses], 0.35, atol=1e-6)
    np.testing.assert_allclose(ghost.qvel, 0.0)
    assert twin.apply_pose_target("command", None) is False


def test_reference_preview_keeps_the_first_row_of_the_latest_window():
    preview = ReferencePreview()
    rows = np.zeros((4, 71), dtype=np.float32)
    rows[:, 3] = 1.0
    rows[:, 0] = [10.0, 11.0, 12.0, 13.0]
    packet = LiveReferencePacket("controller", "session", 0, 1000.0, "start", "pico",
                                 1, 1000.0, 999.94, rows)
    preview.ingest(packet.encode())
    assert preview.messages == 1
    assert preview.row is not None and preview.row[0] == pytest.approx(10.0)
    assert preview.age_seconds() is not None
    preview.ingest(b"not json")
    assert preview.invalid == 1
    assert preview.last_error
    preview.ingest(None)
    assert preview.messages == 1


def test_frame_slot_and_store_are_thread_safe_handoffs():
    frames = FrameSlot()
    assert frames.has_frame is False
    frames.publish(b"one")
    sequence, frame = frames.wait(0)
    assert sequence == 1 and frame == b"one"
    # Waiting on the current sequence yields the same frame after the timeout.
    sequence, frame = frames.wait(sequence, timeout=0.01)
    assert sequence == 1 and frame == b"one"

    store = TwinStore()
    assert store.get() == b"{}"
    store.set({"phase": "HOLD", "n": 1})
    assert json.loads(store.get()) == {"phase": "HOLD", "n": 1}


class StubTwin:
    """Minimal stand-in so the runner and HTTP layer need no OpenGL context."""

    joint_names = tuple(f"joint_{index}" for index in range(JOINT_COUNT))
    width, height = 64, 48

    def __init__(self):
        self.measured = 0
        self.ghosts = 0
        self.closed = False

    def apply_measured(self, snapshot):
        self.measured += 1

    def apply_ghost(self, name, row, *, anchor_xy=True, yaw_offset_radians=None):
        self.ghosts += 1
        return row is not None

    def apply_pose_target(self, name, joint_position):
        return joint_position is not None

    def render(self, *, show_ghosts=True):
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def close(self):
        self.closed = True


class StubMonitor:
    def __init__(self, value=None):
        self.value = value
        self._counters = {
            "messages": 0, "accepted": 0, "crc_failures": 0, "non_pr_frames": 0,
            "invalid_values": 0, "tick_repeats": 0, "tick_regressions": 0,
            "tick_resets": 0, "machine_mode_changes": 0, "last_tick": None,
            "last_mode_machine": None, "crc_backend": "python",
        }

    def snapshot(self):
        return self.value

    def counters(self):
        return dict(self._counters)


class StubClient:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key):
        return self.values.get(key)


def build_runner(twin=None, monitor=None, client=None, **overrides):
    from deployment.robot.gains import ControllerGains

    runner = TwinRunner(
        monitor=monitor or StubMonitor(),
        gains=ControllerGains.load(MJCF, "deployment/config/g1_gains.json"),
        twin=twin or StubTwin(),
        reference=ReferencePreview(),
        client=client or StubClient(),
        channel="supermimic:pico",
        render_fps=1000.0,
        **overrides,
    )
    runner.render_enabled = False
    return runner


def test_status_reports_no_data_before_any_measurement():
    runner = build_runner()
    runner.step()
    status = json.loads(runner.store.get())
    assert status["phase"] == "NO CONTROLLER"
    assert status["joints"]["measured"] is None
    assert status["diagnostics"] is None
    assert status["state_age_seconds"] is None
    assert status["state_rate_hz"] == 0.0
    json.dumps(status, allow_nan=False)


def test_status_carries_measured_reference_and_command_columns():
    monitor = StubMonitor(snapshot(position=np.full(JOINT_COUNT, 0.1)))
    observer = LowCommandObserver()
    observer.position = np.full(JOINT_COUNT, 0.2, dtype=np.float32)
    controller_status = {
        "phase": "TRACKING", "state": "playing", "control_mode": "teleop",
        "control_frequency_hz": 50.0,
        "adapter": {"inference_seconds": 0.004, "discarded_ticks": 0,
                    "alignment_offset_radians": 0.0},
        "reference_delay_seconds": 0.21, "clock_offset_seconds": 12.5,
    }
    client = StubClient({"supermimic:pico:status": json.dumps(controller_status).encode()})
    runner = build_runner(monitor=monitor, command_observer=observer, client=client)
    rows = np.zeros((4, 71), dtype=np.float32)
    rows[:, 3] = 1.0
    rows[:, 7:36] = 0.3
    runner.reference.ingest(
        LiveReferencePacket("controller", "session", 0, 1000.0, "start", "pico",
                            1, 1000.0, 999.94, rows).encode())
    runner.step()
    status = json.loads(runner.store.get())
    assert status["phase"] == "TRACKING"
    np.testing.assert_allclose(status["joints"]["measured"], 0.1, atol=1e-6)
    np.testing.assert_allclose(status["joints"]["reference"], 0.3, atol=1e-6)
    np.testing.assert_allclose(status["joints"]["commanded"], 0.2, atol=1e-5)
    np.testing.assert_allclose(status["joints"]["tracking"], -0.1, atol=1e-6)
    assert status["reference"]["controller_delay"] == pytest.approx(0.21)
    assert status["reference"]["clock_offset"] == pytest.approx(12.5)
    assert status["reference"]["yaw_alignment_source"] == "controller"
    assert status["diagnostics"]["maximum_torque_ratio"] is not None
    assert status["imu_convention"]["frame"] == "torso_as_pelvis"
    json.dumps(status, allow_nan=False)


def test_hold_seconds_accumulate_only_in_hold():
    clock = [0.0]
    runner = build_runner(monotonic=lambda: clock[0])
    runner.controller_status = {"phase": "TRACKING"}
    assert runner.remaining_hold("TRACKING") == 0.0
    runner.controller_status = {"phase": "HOLD"}
    assert runner.remaining_hold("HOLD") == 0.0
    clock[0] = 12.5
    assert runner.remaining_hold("HOLD") == pytest.approx(12.5)
    assert runner.remaining_hold("TRACKING") == 0.0  # leaving HOLD resets the timer
    clock[0] = 20.0
    assert runner.remaining_hold("HOLD") == 0.0


def test_shutdown_is_idempotent(tmp_path):
    twin = StubTwin()
    metrics = tmp_path / "twin.json"
    runner = build_runner(twin=twin, metrics_path=metrics)
    runner.shutdown()
    runner.shutdown()
    assert twin.closed is True
    assert json.loads(metrics.read_text())["schema"] == "supermimic.twin"


def request(port: int, path: str):
    url = f"http://127.0.0.1:{port}{path}"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.headers.get("Content-Type"), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("Content-Type"), error.read()


def test_read_only_http_surface_has_no_control_routes():
    frames = FrameSlot()
    store = TwinStore()
    store.set({"phase": "WAITING"})
    server = start_http_server(store, frames, host="127.0.0.1", port=0)
    port = server.server_address[1]
    try:
        status, content_type, body = request(port, "/")
        assert status == 200 and "text/html" in content_type
        assert b"read-only" in body.lower()
        status, content_type, body = request(port, "/status.json")
        assert status == 200 and content_type == "application/json"
        assert json.loads(body) == {"phase": "WAITING"}
        status, _, body = request(port, "/stream.mjpg")
        assert status == 503 and b"no frame" in body
        for path in ("/control", "/cmd", "/motors", "/api/start"):
            status, _, _ = request(port, path)
            assert status == 404
    finally:
        server.shutdown()
        server.server_close()


def test_http_stream_is_multipart_once_a_frame_exists():
    frames = FrameSlot()
    server = start_http_server(TwinStore(), frames, host="127.0.0.1", port=0)
    port = server.server_address[1]
    frames.publish(b"\xff\xd8jpegbytes\xff\xd9")
    # Read only the response headers: the body is an open-ended multipart stream,
    # so reading it to completion would block forever by design.
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", "/stream.mjpg")
        response = connection.getresponse()
        assert response.status == 200
        assert "multipart/x-mixed-replace" in response.getheader("Content-Type")
        assert response.read(64).startswith(b"--frame")
    finally:
        connection.close()
        frames.close()
        server.shutdown()
        server.server_close()
