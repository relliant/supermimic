"""Live references use acquisition time and control ticks, not packet count."""

from dataclasses import replace

import numpy as np
import pytest

from deployment.streaming.live import LivePublisher, LiveReferencePacket, LiveReferenceReceiver, decode_live
from deployment.streaming.protocol import decode


class FeedbackSimulation:
    def __init__(self):
        self.resets = 0
        self.steps = 0
        self.history = []
        self.references = []

    def accept_reference(self, reference, name, *, reset):
        if reset:
            self.resets += 1
            self.history = []
        self.reference = reference.copy()

    def advance(self):
        self.steps += 1
        self.history.append(self.steps)
        self.references.append(self.reference.copy())


def make_packet(*, frame_count=16, now=100.0):
    rows = np.zeros((frame_count, 71), dtype=np.float32)
    rows[:, 3] = 1
    rows[:, 0] = np.arange(frame_count) * 0.02
    return LiveReferencePacket('controller', 'session', 0, now, 'start', 'pico',
                               1000, now, now - 0.02 * (frame_count - 1), rows)


def test_codec_separates_all_clocks_and_preserves_v1_boundary():
    packet = make_packet()
    restored = decode_live(packet.encode(), 10)
    assert restored.source_time == 100
    assert restored.reference_time == pytest.approx(99.7)
    np.testing.assert_array_equal(restored.reference, packet.reference)
    with pytest.raises(ValueError):
        decode(packet.encode(), 10, now=100.01, max_age=0.5)
    assert decode_live(replace(packet, sent_at=10000).encode(), 10).source_time == 100
    with pytest.raises(ValueError, match='unobserved future'):
        replace(packet, reference_time=100).encode()
    with pytest.raises(ValueError, match=r'K\+1'):
        decode_live(replace(packet, reference=packet.reference[:5]).encode(), 10)


def test_producer_waits_for_standing_readiness_not_just_heartbeat(monkeypatch):
    publisher = LivePublisher(None, "test")
    statuses = iter([
        {"controller_id": "controller"},  # Legacy/missing readiness fails closed.
        {"controller_id": "controller", "input_ready": False},
        {"controller_id": "controller", "input_ready": True},
    ])
    monkeypatch.setattr(publisher, "read_status", lambda: next(statuses))
    assert publisher.wait_ready()["input_ready"] is True
    assert publisher.controller_id == "controller"


def test_readiness_and_start_ack_do_not_have_elapsed_time_deadlines(monkeypatch):
    from deployment.streaming import live

    clock = [0.0]
    def advance_wait(duration):
        clock[0] += 60

    monkeypatch.setattr(live.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(live.time, 'sleep', advance_wait)
    publisher = LivePublisher(None, 'test')
    readiness = iter([None, {'controller_id': 'controller', 'input_ready': True}])
    monkeypatch.setattr(publisher, 'read_status', lambda: next(readiness))
    assert publisher.wait_ready()['input_ready']
    assert clock[0] == 60
    packet = make_packet()
    acknowledgements = iter([None, {'session_id': packet.session_id, 'sequence': 0,
                                    'state': 'playing', 'paused': False}])
    monkeypatch.setattr(publisher, 'publish', lambda packet: None)
    monkeypatch.setattr(publisher, 'read_status', lambda: next(acknowledgements))
    publisher.start(packet)
    assert clock[0] == 120


def test_receiver_holds_without_source_age_or_underrun_deadline():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver("controller", 10)
    receiver.ingest(make_packet().encode(), simulation, wall_time=100)
    receiver.tick(simulation, wall_time=100, monotonic_time=0)
    for tick_index in range(6):
        assert receiver.tick(simulation, wall_time=100 + tick_index * 0.02,
                             monotonic_time=tick_index * 0.02)
    assert receiver.tick(simulation, wall_time=100.4, monotonic_time=0.4)
    assert receiver.state == "holding"
    held_reference = simulation.reference.copy()
    for elapsed in (1.01, 10, 3600):
        assert receiver.tick(simulation, wall_time=100 + elapsed, monotonic_time=elapsed)
        assert receiver.state == "holding"
        np.testing.assert_array_equal(simulation.reference, held_reference)


def test_ingestion_does_not_step_and_control_continues_without_new_packets():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver('controller', 10)
    packet = make_packet()
    receiver.ingest(packet.encode(), simulation, wall_time=100)
    assert simulation.resets == 1
    assert simulation.steps == 0
    assert receiver.state == 'buffering'
    assert not receiver.tick(simulation, wall_time=100, monotonic_time=0)
    for index in range(6):
        assert receiver.tick(simulation, wall_time=100 + index * .02, monotonic_time=index * .02)
    assert simulation.steps == 6
    assert receiver.cursor == 6
    # No new complete future window: retain the last window, NOT an action.
    assert receiver.tick(simulation, wall_time=100.12, monotonic_time=.12)
    assert receiver.state == 'holding'
    assert receiver.reference_time == pytest.approx(packet.reference_time + 5 * .02)
    assert receiver.cursor == 6
    assert receiver.tick(simulation, wall_time=100.14, monotonic_time=.14)
    assert len(simulation.history) == 8
    np.testing.assert_array_equal(simulation.references[-1], simulation.references[-2])
    assert receiver.tick(simulation, wall_time=100.26, monotonic_time=.26)
    assert receiver.state == 'holding'
    assert simulation.steps == 9


@pytest.mark.parametrize('arrival_stride', [1, 2, 3])
def test_overlapping_chunks_merge_without_clocking_control_on_arrival(arrival_stride):
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver('controller', 10)
    packet = make_packet(frame_count=30)
    receiver.ingest(packet.encode(), simulation, wall_time=100)
    receiver.tick(simulation, wall_time=100, monotonic_time=0)
    for tick in range(15):
        now = 100 + (tick + 1) * .02
        if tick % arrival_stride == 0:
            updated = replace(packet, state='frame', sequence=10 + tick, source_sequence=1001 + tick,
                              source_time=now, sent_at=now)
            receiver.ingest(updated.encode(), simulation, wall_time=now)
            receiver.ingest(updated.encode(), simulation, wall_time=now)  # duplicate has no extra tick
        assert receiver.tick(simulation, wall_time=now, monotonic_time=tick * .02)
    assert simulation.steps == 15
    assert simulation.resets == 1
    assert receiver.cursor == 15


def test_same_sdk_sample_cannot_be_refreshed_by_new_publication_time():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver('controller', 10)
    packet = make_packet()
    receiver.ingest(packet.encode(), simulation, wall_time=100)
    invalid = replace(packet, state='frame', sequence=1, source_time=100.1, sent_at=100.1)
    receiver.ingest(invalid.encode(), simulation, wall_time=100.1)
    assert receiver.state == 'stale'
    assert simulation.steps == 0
    receiver.ingest(replace(invalid, sequence=2).encode(), simulation, wall_time=100.1)
    assert receiver.state == 'stale'


def test_late_source_and_large_reference_delay_do_not_end_session():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver('controller', 10)
    packet = make_packet(frame_count=30)
    receiver.ingest(packet.encode(), simulation, wall_time=100)
    receiver.tick(simulation, wall_time=100, monotonic_time=0)
    assert receiver.tick(simulation, wall_time=1000, monotonic_time=900)
    assert receiver.state == 'playing'
    assert simulation.steps == 1
    restart = replace(packet, session_id='fresh', source_sequence=2000, source_time=100.6,
                      reference_time=100.02, sent_at=100.6)
    receiver.ingest(restart.encode(), simulation, wall_time=100.6)
    assert receiver.state == 'buffering'
    assert simulation.resets == 2


def test_expired_foreign_and_consumed_packets_do_not_disarm_active_session():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver('controller', 10)
    packet = make_packet()
    receiver.ingest(packet.encode(), simulation, wall_time=100)
    foreign = replace(make_packet(now=90), controller_id='previous-controller')
    receiver.ingest(foreign.encode(), simulation, wall_time=100.1)
    assert receiver.state == 'buffering'
    receiver.ingest(packet.encode(), simulation, wall_time=100.6)
    assert receiver.state == 'buffering'  # consumed packet ignored; tick owns the source watchdog
    assert not receiver.tick(simulation, wall_time=100.6, monotonic_time=0.6)  # start ACK
    assert receiver.tick(simulation, wall_time=100.62, monotonic_time=0.62)
    assert receiver.state == 'playing'


def test_wall_clock_adjustment_is_diagnostic_not_a_reference_deadline():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver('controller', 10)
    receiver.ingest(make_packet().encode(), simulation, wall_time=100)
    receiver.tick(simulation, wall_time=100, monotonic_time=0)
    assert receiver.tick(simulation, wall_time=99.99, monotonic_time=.6)
    assert receiver.state == 'playing'


def test_pause_stop_rejects_cached_session_and_reset_failure_is_contained():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver('controller', 10)
    packet = make_packet()
    receiver.ingest(packet.encode(), simulation, wall_time=100)
    receiver.stop('viewer paused')
    receiver.ingest(replace(packet, state='frame', sequence=1).encode(), simulation, wall_time=100)
    assert not receiver.tick(simulation, wall_time=100, monotonic_time=0)
    assert simulation.steps == 0
    def failed_reset(*arguments, **keywords):
        raise ValueError('bad reset')
    simulation.accept_reference = failed_reset
    receiver.ingest(replace(packet, session_id='other').encode(), simulation, wall_time=100)
    assert receiver.state == 'stale'


def test_late_chunk_resumes_at_observed_rows_without_rearming():
    simulation = FeedbackSimulation()
    receiver = LiveReferenceReceiver('controller', 10)
    packet = make_packet()
    receiver.ingest(packet.encode(), simulation, wall_time=100)
    assert not receiver.tick(simulation, wall_time=100, monotonic_time=0)
    assert receiver.state == 'buffering'
    gap = replace(packet, state='frame', sequence=3, source_sequence=1002,
                  sent_at=1000.4, source_time=1000.4, reference_time=1000.02)
    receiver.ingest(gap.encode(), simulation, wall_time=1000.4)
    assert receiver.tick(simulation, wall_time=1000.4, monotonic_time=900.4)
    assert receiver.state == 'playing' and receiver.session_count == 1
    assert receiver.reference_time == pytest.approx(1000.02)


def test_publisher_owner_and_reference_have_no_expiry_and_release_is_owner_checked():
    import json
    from types import SimpleNamespace

    values, options = {}, {}
    def store(key, value, **keywords):
        if keywords.get('nx') and key in values:
            return False
        values[key] = value
        options[key] = keywords
        return True

    def evaluate(script, count, *arguments):
        if values.get(arguments[0]) != arguments[count]:
            return 0
        if count == 3:
            assert "'EX'" not in script and 'expire' not in script
            values[arguments[2]] = arguments[-1]
        else:
            values.pop(arguments[0])
        return 1

    client = SimpleNamespace(set=store, eval=evaluate)
    publisher = LivePublisher(client, 'test')
    publisher.acquire()
    assert options['test:publisher'] == {'nx': True}
    publisher.controller_id = 'controller'
    publisher.publish(make_packet())
    assert json.loads(values['test:reference'])['sequence'] == 0
    values['test:publisher'] = 'replacement'
    publisher.close()
    assert values['test:publisher'] == 'replacement'
