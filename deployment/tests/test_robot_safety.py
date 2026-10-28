"""The diagnostics module must measure and never act."""

import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from deployment.robot.alignment import (
    ReferenceAlignment, align_reference_yaw, tilt_angle_radians, yaw_radians,
)
from deployment.robot.lowstate import JOINT_COUNT
from deployment.robot.safety import diagnose, summarize


def fake_gains(**overrides):
    values = dict(
        position_lower=np.full(JOINT_COUNT, -2.0),
        position_upper=np.full(JOINT_COUNT, 2.0),
        velocity_limit=np.full(JOINT_COUNT, 10.0),
        kp=np.full(JOINT_COUNT, 100.0),
        kd=np.full(JOINT_COUNT, 2.0),
        torque_limit=np.full(JOINT_COUNT, 50.0),
        damping_kd=np.full(JOINT_COUNT, 2.0),
        maximum_temperature=70.0,
        maximum_tilt_error=0.6,
        state_timeout_ms=100.0,
        inference_timeout_ms=20.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def blank_inputs(**overrides):
    values = dict(
        joint_position=np.zeros(JOINT_COUNT),
        joint_velocity=np.zeros(JOINT_COUNT),
        temperature=np.full(JOINT_COUNT, 30.0),
        motorstate=np.zeros(JOINT_COUNT, dtype=np.uint32),
    )
    values.update(overrides)
    return values


def test_nominal_state_reports_no_excursions():
    diagnostics = diagnose(gains=fake_gains(), **blank_inputs())
    assert diagnostics.position_exceeded_joints == ()
    assert diagnostics.velocity_exceeded_joints == ()
    assert diagnostics.torque_exceeded_joints == ()
    assert diagnostics.temperature_exceeded_joints == ()
    assert diagnostics.motorstate_fault_joints == ()
    assert diagnostics.tilt_error_radians is None
    assert diagnostics.maximum_position_exceeded == 0.0
    assert diagnostics.maximum_torque_ratio == 0.0


def test_position_excursions_are_reported_per_joint_in_both_directions():
    position = np.zeros(JOINT_COUNT)
    position[3] = 2.4
    position[11] = -2.75
    diagnostics = diagnose(gains=fake_gains(), **blank_inputs(joint_position=position))
    assert diagnostics.position_exceeded_joints == (3, 11)
    assert diagnostics.position_exceeded[3] == pytest.approx(0.4)
    assert diagnostics.position_exceeded[11] == pytest.approx(0.75)
    assert diagnostics.maximum_position_exceeded == pytest.approx(0.75)


def test_torque_envelope_uses_the_predicted_pd_torque():
    gains = fake_gains()
    target = np.zeros(JOINT_COUNT)
    target[0] = 1.0  # 100 Nm at kp=100, above the 50 Nm limit
    target[1] = -1.0
    diagnostics = diagnose(gains=gains, target_position=target, **blank_inputs())
    assert diagnostics.torque_exceeded_joints == (0, 1)
    assert diagnostics.maximum_torque_ratio == pytest.approx(2.0)
    assert diagnostics.tracking_error[0] == pytest.approx(-1.0)

    damped = np.zeros(JOINT_COUNT)
    damped[2] = 10.0  # 2 * 10 = 20 Nm from damping alone, still inside the limit
    diagnostics = diagnose(gains=gains, target_position=np.zeros(JOINT_COUNT),
                           **blank_inputs(joint_velocity=damped))
    assert diagnostics.torque_exceeded_joints == ()
    assert diagnostics.maximum_torque_ratio == pytest.approx(0.4)


def test_temperature_uses_the_configured_threshold():
    temperature = np.full(JOINT_COUNT, 30.0)
    temperature[[2, 7]] = [70.0, 88.0]
    diagnostics = diagnose(gains=fake_gains(), **blank_inputs(temperature=temperature))
    assert diagnostics.temperature_exceeded_joints == (2, 7)
    assert diagnostics.maximum_temperature == pytest.approx(88.0)


def test_motorstate_and_velocity_ratios_are_reported():
    velocity = np.zeros(JOINT_COUNT)
    velocity[5] = 25.0
    faults = np.zeros(JOINT_COUNT, dtype=np.uint32)
    faults[[1, 2]] = 1
    diagnostics = diagnose(gains=fake_gains(),
                           **blank_inputs(joint_velocity=velocity, motorstate=faults))
    assert diagnostics.velocity_exceeded_joints == (5,)
    assert diagnostics.maximum_velocity_ratio == pytest.approx(2.5)
    assert diagnostics.motorstate_fault_joints == (1, 2)


def test_tilt_needs_both_quaternions_and_crosses_the_limit():
    angle = 0.9
    pitched = np.array([math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0])
    nominal = np.array([1.0, 0.0, 0.0, 0.0])
    diagnostics = diagnose(gains=fake_gains(), root_quaternion_wxyz=pitched,
                           reference_quaternion_wxyz=nominal, **blank_inputs())
    assert diagnostics.tilt_error_radians == pytest.approx(angle, abs=1e-6)
    assert diagnostics.to_dict()["any_tilt_exceeded"] is True


def test_age_and_inference_are_compared_with_the_configured_budgets():
    diagnostics = diagnose(gains=fake_gains(), state_age_seconds=0.5,
                           inference_seconds=0.05, discarded_ticks=4, **blank_inputs())
    payload = diagnostics.to_dict()
    assert payload["state_age_exceeded"] is True
    assert payload["inference_over_budget"] is True
    assert payload["discarded_ticks"] == 4


def test_module_is_pure_across_repeated_calls_and_never_mutates_inputs():
    position = np.linspace(-2.5, 2.5, JOINT_COUNT)
    velocity = np.linspace(-12, 12, JOINT_COUNT)
    target = np.zeros(JOINT_COUNT)
    inputs = dict(
        joint_position=position, joint_velocity=velocity,
        temperature=np.full(JOINT_COUNT, 80.0),
        motorstate=np.ones(JOINT_COUNT, dtype=np.uint32),
        gains=fake_gains(), target_position=target,
        root_quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        reference_quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    snapshot = copy.deepcopy({key: value for key, value in inputs.items() if key != "gains"})
    first = diagnose(**inputs)
    second = diagnose(**inputs)
    assert first.to_dict() == second.to_dict()
    for key, value in snapshot.items():
        np.testing.assert_array_equal(inputs[key], value)
        assert not np.shares_memory(first.position_exceeded, inputs[key])


@pytest.mark.parametrize("value", [0.0, -1e9, 1e9, float("nan"), float("inf")])
def test_extreme_values_report_instead_of_raising(value):
    position = np.full(JOINT_COUNT, value)
    velocity = np.full(JOINT_COUNT, value)
    diagnostics = diagnose(gains=fake_gains(), target_position=position,
                           **blank_inputs(joint_position=position, joint_velocity=velocity))
    # The structure is always complete and JSON-safe, whatever the numbers are.
    json.dumps(diagnostics.to_dict(), allow_nan=False)
    summarize(diagnostics)


def test_summary_is_a_single_ascii_line():
    diagnostics = diagnose(gains=fake_gains(), **blank_inputs())
    text = summarize(diagnostics)
    assert "\n" not in text
    text.encode("ascii")
    assert "discarded=0" in text


def test_yaw_and_alignment_follow_the_native_convention():
    quarter = np.array([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)])
    assert yaw_radians(np.array([1.0, 0.0, 0.0, 0.0])) == pytest.approx(0.0)
    assert yaw_radians(quarter) == pytest.approx(math.pi / 2, abs=1e-6)

    alignment = ReferenceAlignment(np.array([1.0, 0.0, 0.0, 0.0]), quarter)
    assert alignment.offset_radians == pytest.approx(math.pi / 2, abs=1e-6)
    aligned = alignment.align(np.array([1.0, 0.0, 0.0, 0.0]))
    assert yaw_radians(aligned) == pytest.approx(math.pi / 2, abs=1e-6)
    np.testing.assert_allclose(np.linalg.norm(aligned), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        align_reference_yaw(np.array([1.0, 0.0, 0.0, 0.0]), quarter), aligned, atol=1e-6)


def test_alignment_removes_heading_but_never_hides_a_real_tilt():
    roll = 0.4
    robot = np.array([math.cos(roll / 2), math.sin(roll / 2), 0.0, 0.0])
    alignment = ReferenceAlignment(np.array([1.0, 0.0, 0.0, 0.0]), robot)
    # Both share yaw 0, so the offset is zero and the roll survives as tilt.
    assert alignment.offset_radians == pytest.approx(0.0, abs=1e-6)
    aligned_reference = alignment.align(np.array([1.0, 0.0, 0.0, 0.0]))
    assert tilt_angle_radians(robot, aligned_reference) == pytest.approx(roll, abs=1e-6)


def test_alignment_removes_a_pure_heading_difference():
    yaw = 0.35
    robot = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    alignment = ReferenceAlignment(np.array([1.0, 0.0, 0.0, 0.0]), robot)
    aligned_reference = alignment.align(np.array([1.0, 0.0, 0.0, 0.0]))
    assert tilt_angle_radians(robot, aligned_reference) == pytest.approx(0.0, abs=1e-6)


def test_tilt_is_independent_of_a_common_heading():
    yaw = np.array([math.cos(0.3), 0.0, 0.0, math.sin(0.3)])
    assert tilt_angle_radians(yaw, yaw) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("width", [28, 30, 0])
def test_wrong_vector_width_is_a_programming_error(width):
    with pytest.raises(ValueError, match=str(JOINT_COUNT)):
        diagnose(gains=fake_gains(),
                 **blank_inputs(joint_position=np.zeros(width)))
