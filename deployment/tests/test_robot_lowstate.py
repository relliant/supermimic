"""HG LowState decode, CRC and transport diagnostics without a DDS stack."""

import math

import numpy as np
import pytest

from deployment.robot.lowstate import (
    JOINT_COUNT, LowCommandObserver, LowCommandSubscriber, LowStateMonitor,
    apply_imu_calibration, message_crc,
)
from deployment.tests.fake_messages import make_low_cmd, make_low_state


def monitor_with_calibration(calibration=None) -> LowStateMonitor:
    return LowStateMonitor(sensor_to_policy_base_wxyz=calibration)


def test_lowstate_calibration_alias_rejects_ambiguous_configuration():
    calibration = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="conflicts"):
        LowStateMonitor(sensor_to_policy_base_wxyz=calibration, calibration_wxyz=calibration)


def test_crc_excludes_only_the_trailing_field_and_is_stable():
    message = make_low_state(tick=17)
    signed = message.crc
    assert signed == message_crc(message)
    # The CRC field itself is outside the covered range.
    message.crc = 0
    assert message_crc(message) == signed
    message.crc = signed
    # Any covered byte changes the checksum.
    message.tick = 18
    assert message_crc(message) != signed
    message.tick = 17
    assert message_crc(message) == signed


def test_crc_rejects_an_unsupported_message_type():
    class Stranger:
        __idl_typename__ = "unitree_go.msg.dds_.LowState_"

    with pytest.raises(TypeError, match="Unsupported message type"):
        message_crc(Stranger())


def test_crc_matches_the_vendor_implementation_when_it_is_installed():
    sdk_crc = pytest.importorskip("unitree_sdk2py.utils.crc")
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_

    real = unitree_hg_msg_dds__LowState_()
    real.tick = 1234
    real.mode_machine = 5
    real.motor_state[3].q = 0.5
    real.imu_state.quaternion[:] = [1.0, 0.0, 0.0, 0.0]
    assert message_crc(real) == int(sdk_crc.CRC().Crc(real))


def test_valid_state_produces_a_snapshot_with_both_temperature_channels_maxed():
    # One thermometer per motor, stored as integers in the message.
    temperature = np.arange(20, 20 + JOINT_COUNT)
    monitor = monitor_with_calibration()
    monitor.ingest_message(
        make_low_state(tick=1, joint_position=np.arange(JOINT_COUNT) * 0.01,
                       joint_velocity=np.full(JOINT_COUNT, 0.2),
                       tau_est=np.full(JOINT_COUNT, 0.3),
                       temperature=temperature),
        received_at=10.0,
    )
    snapshot = monitor.snapshot()
    assert snapshot is not None
    assert snapshot.accepted_index == 1
    assert snapshot.tick == 1
    assert snapshot.received_at == 10.0
    assert snapshot.age_seconds(now=10.25) == pytest.approx(0.25)
    np.testing.assert_allclose(snapshot.joint_position, np.arange(JOINT_COUNT) * 0.01, atol=1e-6)
    np.testing.assert_allclose(snapshot.joint_velocity, 0.2, atol=1e-6)
    np.testing.assert_allclose(snapshot.measured_torque, 0.3, atol=1e-6)
    # fake_messages puts (t-5, t) in the two channels; the hotter channel wins.
    np.testing.assert_allclose(snapshot.temperature, temperature, atol=1e-6)
    assert monitor.counters()["accepted"] == 1


def test_bad_crc_is_counted_and_never_becomes_a_snapshot():
    monitor = monitor_with_calibration()
    monitor.ingest_message(make_low_state(sign=False))
    assert monitor.snapshot() is None
    counters = monitor.counters()
    assert counters["messages"] == 1
    assert counters["crc_failures"] == 1
    assert counters["accepted"] == 0


def test_non_pr_mode_is_marked_not_dropped():
    monitor = monitor_with_calibration()
    monitor.ingest_message(make_low_state(mode_pr=1))
    assert monitor.snapshot().mode_pr == 1
    assert monitor.counters()["non_pr_frames"] == 1


@pytest.mark.parametrize("quaternion", [(0.0, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0),
                                       (1.0, 0.0, 0.0, float("nan"))])
def test_degenerate_imu_is_rejected_as_invalid_values(quaternion):
    monitor = monitor_with_calibration()
    monitor.ingest_message(make_low_state(quaternion=quaternion))
    assert monitor.snapshot() is None
    assert monitor.counters()["invalid_values"] == 1


def test_nonfinite_motor_values_are_rejected():
    position = np.zeros(JOINT_COUNT)
    position[4] = float("nan")
    monitor = monitor_with_calibration()
    monitor.ingest_message(make_low_state(joint_position=position))
    assert monitor.snapshot() is None
    assert monitor.counters()["invalid_values"] == 1


def test_tick_repeat_regression_and_reset_are_distinguished():
    monitor = monitor_with_calibration()
    for tick in (100, 100, 99, 101):
        monitor.ingest_message(make_low_state(tick=tick))
    counters = monitor.counters()
    assert counters["tick_repeats"] == 1
    assert counters["tick_regressions"] == 1
    assert counters["tick_resets"] == 0
    monitor.ingest_message(make_low_state(tick=5000))
    assert monitor.counters()["tick_resets"] == 1


def test_tick_wrap_around_is_not_a_reset():
    monitor = monitor_with_calibration()
    monitor.ingest_message(make_low_state(tick=0xFFFFFFFF))
    monitor.ingest_message(make_low_state(tick=3))
    counters = monitor.counters()
    assert counters["tick_regressions"] == 0
    assert counters["tick_resets"] == 0


def test_machine_mode_change_is_counted():
    monitor = monitor_with_calibration()
    monitor.ingest_message(make_low_state(mode_machine=5))
    monitor.ingest_message(make_low_state(mode_machine=7))
    assert monitor.counters()["machine_mode_changes"] == 1


def test_no_message_yet_reports_no_age_and_empty_counters():
    monitor = monitor_with_calibration()
    assert monitor.snapshot() is None
    assert monitor.age_seconds() is None
    assert monitor.counters()["messages"] == 0


def test_identity_calibration_leaves_the_measurement_untouched():
    quaternion, gyro = apply_imu_calibration(
        np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.1, 0.2, 0.3]),
        np.array([1.0, 0.0, 0.0, 0.0]),
    )
    np.testing.assert_allclose(quaternion, [1, 0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(gyro, [0.1, 0.2, 0.3], atol=1e-6)


def test_a_quarter_turn_calibration_rotates_gyro_and_orientation():
    half = math.pi / 4
    calibration = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
    quaternion, gyro = apply_imu_calibration(
        np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), calibration,
    )
    # A yaw of +90 degrees maps the sensor x axis onto the base y axis.
    np.testing.assert_allclose(gyro, [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(quaternion), 1.0, atol=1e-6)
    np.testing.assert_allclose(quaternion, [math.cos(-half), 0.0, 0.0, math.sin(-half)],
                               atol=1e-6)


def test_command_observer_decodes_only_crc_valid_commands():
    observer = LowCommandObserver()
    subscriber = LowCommandSubscriber(observer)
    command = make_low_cmd()
    command.mode_machine = 5
    for index in range(JOINT_COUNT):
        command.motor_cmd[index].q = 0.01 * index
    command.crc = message_crc(command)
    subscriber.ingest_message(command)
    position = observer.position_copy()
    assert position is not None
    np.testing.assert_allclose(position, np.arange(JOINT_COUNT) * 0.01, atol=1e-6)
    assert observer.to_dict()["has_command"] is True

    broken = make_low_cmd()
    broken.crc = 0x1234
    subscriber.ingest_message(broken)
    assert observer.crc_failures == 1
    # The last valid command is kept, not replaced with the rejected one.
    np.testing.assert_allclose(observer.position_copy(), np.arange(JOINT_COUNT) * 0.01,
                               atol=1e-6)
