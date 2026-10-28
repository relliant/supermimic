"""Cross-host freshness must not depend on the two clocks agreeing."""

import json
from types import SimpleNamespace

import pytest

from deployment.streaming.clock import ClockOffsetBaseline, HeartbeatFreshness
from deployment.streaming import live as live_reference
from deployment.streaming.live import LiveReferencePacket, LiveReferenceReceiver

LOCAL = 1_000_000.0


class FeedbackSimulation:
    def __init__(self):
        self.resets = 0
        self.steps = 0
        self.references = []

    def accept_reference(self, reference, name, *, reset):
        if reset:
            self.resets += 1
        self.reference = reference.copy()

    def advance(self):
        self.steps += 1
        self.references.append(self.reference.copy())


def make_packet(*, offset: float, sequence: int = 0, state: str = "start",
                session_id: str = "session", frames: int = 16,
                source_time: float | None = None):
    """Packet timestamps live in the producer's domain: local time minus offset."""
    now = LOCAL - offset
    rows = make_rows(frames, start=now - 0.02 * (frames - 1))
    return LiveReferencePacket(
        "controller", session_id, sequence, now, state, "pico",
        1000 + sequence, now if source_time is None else source_time,
        now - 0.02 * (frames - 1), rows,
    )


def make_rows(frames: int, *, start: float):
    rows = __import__("numpy").zeros((frames, 71), dtype="float32")
    rows[:, 3] = 1
    rows[:, 0] = start + __import__("numpy").arange(frames) * 0.02
    return rows


def test_offset_baseline_absorbs_any_constant_clock_difference():
    baseline = ClockOffsetBaseline()
    assert not baseline.established
    assert baseline.translate(LOCAL) == LOCAL
    offset = baseline.observe(LOCAL - 37.5, local_time=LOCAL)
    assert offset == pytest.approx(37.5)
    assert baseline.established
    # Translated local time lands in the producer's domain.
    assert baseline.translate(LOCAL + 1.0) == pytest.approx(LOCAL - 37.5 + 1.0)
    assert baseline.describe()["anchors"] == 1


@pytest.mark.parametrize("clock_offset", [0.0, 5.0, -5.0, 300.0, -300.0])
def test_receiver_freshness_and_hold_are_identical_for_any_clock_offset(clock_offset):
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver("controller", 10)
    packet = make_packet(offset=clock_offset)
    receiver.ingest(packet.encode(), simulation, wall_time=LOCAL)
    assert simulation.resets == 1
    assert receiver.clock.offset == pytest.approx(clock_offset)
    assert not receiver.tick(simulation, wall_time=LOCAL, monotonic_time=0)
    for index in range(5):
        now = LOCAL + index * 0.02
        assert receiver.tick(simulation, wall_time=now, monotonic_time=index * 0.02)
    assert simulation.steps == 5
    # A stalled producer must still be detected on the translated time.
    assert not receiver.tick(simulation, wall_time=LOCAL + 0.9, monotonic_time=0.9)
    assert receiver.state == "stale"


@pytest.mark.parametrize("clock_offset", [0.0, -300.0])
def test_late_packet_is_rejected_in_either_clock_domain(clock_offset):
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver("controller", 10)
    packet = make_packet(offset=clock_offset)
    receiver.ingest(packet.encode(), simulation, wall_time=LOCAL)
    remote_now = LOCAL - clock_offset - 3.0
    stale = LiveReferencePacket(
        "controller", "late-session", 0, remote_now, "start", "pico",
        1000, remote_now, remote_now - 0.02 * 15,
        make_rows(16, start=remote_now - 0.02 * 15),
    )
    # A different session arriving very late is rejected, not silently anchored.
    receiver.ingest(stale.encode(), simulation, wall_time=LOCAL)
    assert receiver.session_count == 1
    assert receiver.state == "stale"


def test_receiver_reanchors_once_per_session_and_never_per_packet():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver("controller", 10)
    receiver.ingest(make_packet(offset=100.0).encode(), simulation, wall_time=LOCAL)
    assert receiver.clock.anchors == 1
    second = make_packet(offset=100.0, sequence=1, state="frame",
                         source_time=LOCAL - 100.0 + 0.02)
    receiver.ingest(second.encode(), simulation, wall_time=LOCAL + 0.02)
    assert receiver.clock.anchors == 1  # a frame packet never becomes an anchor
    receiver.ingest(make_packet(offset=100.0, session_id="other").encode(),
                    simulation, wall_time=LOCAL + 0.04)
    assert receiver.clock.anchors == 2
    assert receiver.session_count == 2
    # The anchor is arrival time minus that packet's stamp, so it carries the
    # 40 ms that elapsed locally since the fixture's reference instant.
    assert receiver.clock.offset == pytest.approx(100.04, abs=1e-6)


def test_a_session_whose_clock_jumps_implausibly_is_refused():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver("controller", 10)
    receiver.ingest(make_packet(offset=100.0).encode(), simulation, wall_time=LOCAL)
    # The same producer would keep its offset; a 150 s jump is a clock step or an
    # old packet, and must not silently become the new baseline.
    receiver.ingest(make_packet(offset=250.0, session_id="jumped").encode(),
                    simulation, wall_time=LOCAL + 0.04)
    assert receiver.session_count == 1
    assert receiver.state == "stale"
    assert receiver.clock.anchors == 1


def test_status_reports_the_anchored_offset_and_local_heartbeat():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver("controller", 10)
    receiver.ingest(make_packet(offset=42.0).encode(), simulation, wall_time=LOCAL)
    status = receiver.status(paused=False)
    assert status["clock_offset_seconds"] == pytest.approx(42.0)
    assert status["updated_at"] > 1_000_000_000  # local wall clock, not translated
    json.dumps(status)


def test_heartbeat_requires_progress_not_agreement():
    heartbeat = HeartbeatFreshness(timeout=0.05)
    assert heartbeat.observe(-9_000.0)  # any absolute value is acceptable at first
    assert heartbeat.observe(-9_000.0)
    assert heartbeat.observe(-8_999.0)  # progress refreshes it
    assert not heartbeat.observe(float("nan"))


def test_heartbeat_expires_when_the_remote_value_stops_advancing(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(live_reference.time, "monotonic", lambda: now[0])
    heartbeat = HeartbeatFreshness(timeout=2.0)
    assert heartbeat.observe(500.0)
    now[0] = 1.9
    assert heartbeat.observe(500.0)
    now[0] = 2.1
    assert not heartbeat.observe(500.0)
    now[0] = 2.2
    assert heartbeat.observe(501.0)


def test_publisher_rejects_a_frozen_controller_status(monkeypatch):
    from deployment.streaming.live import LivePublisher

    clock = [0.0]
    monkeypatch.setattr(live_reference.time, "monotonic", lambda: clock[0])
    status = {
        "stream_mode": "live", "control_dt": 0.02, "goal_frames": 10,
        "controller_id": "abc", "updated_at": -50_000.0, "state": "waiting",
    }
    client = SimpleNamespace(
        get=lambda key: json.dumps(status).encode(),
        set=lambda *args, **kwargs: True,
        eval=lambda *args: 1,
    )
    publisher = LivePublisher(client, "channel", timeout=0.05)
    publisher.acquire()
    assert publisher.read_status()["state"] == "waiting"
    clock[0] = 3.0  # the remote value never moved, so the heartbeat is dead
    with pytest.raises(RuntimeError, match="--stream-mode live"):
        publisher.read_status()
