"""Attribute-compatible HG message stand-ins for tests without the Unitree SDK.

They carry only the fields the project reads plus the ``__idl_typename__`` marker
that ``deployment.robot.lowstate.message_crc`` dispatches on, so the pure-Python
packer is exercised on exactly the layout the vendor controller validates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from deployment.robot.lowstate import (
    JOINT_COUNT, MOTOR_SLOT_COUNT, message_crc,
)


@dataclass
class IMUState:
    quaternion: list = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    gyroscope: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    accelerometer: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rpy: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    temperature: int = 0


@dataclass
class MotorState:
    mode: int = 1
    q: float = 0.0
    dq: float = 0.0
    ddq: float = 0.0
    tau_est: float = 0.0
    temperature: list = field(default_factory=lambda: [21, 30])
    vol: float = 0.0
    sensor: list = field(default_factory=lambda: [0, 0])
    motorstate: int = 0
    reserve: list = field(default_factory=lambda: [0, 0, 0, 0])


@dataclass
class LowState:
    __idl_typename__ = "unitree_hg.msg.dds_.LowState_"

    version: list = field(default_factory=lambda: [0, 0])
    mode_pr: int = 0
    mode_machine: int = 5
    tick: int = 0
    imu_state: IMUState = field(default_factory=IMUState)
    motor_state: list = field(default_factory=list)
    wireless_remote: list = field(default_factory=lambda: [0] * 40)
    reserve: list = field(default_factory=lambda: [0, 0, 0, 0])
    crc: int = 0


@dataclass
class MotorCmd:
    mode: int = 0
    q: float = 0.0
    dq: float = 0.0
    tau: float = 0.0
    kp: float = 0.0
    kd: float = 0.0
    reserve: int = 0


@dataclass
class LowCmd:
    __idl_typename__ = "unitree_hg.msg.dds_.LowCmd_"

    mode_pr: int = 0
    mode_machine: int = 0
    motor_cmd: list = field(default_factory=list)
    reserve: list = field(default_factory=lambda: [0, 0, 0, 0])
    crc: int = 0


def make_low_state(*, tick: int = 0, mode_pr: int = 0, mode_machine: int = 5,
                   joint_position=None, joint_velocity=None, tau_est=None,
                   temperature=None, motorstate=None,
                   quaternion=(1.0, 0.0, 0.0, 0.0), gyroscope=(0.0, 0.0, 0.0),
                   sign: bool = True) -> LowState:
    """Build one synthetic state; ``sign=False`` leaves a deliberately wrong CRC."""
    position = (np.zeros(JOINT_COUNT) if joint_position is None
                else np.asarray(joint_position, dtype=float))
    velocity = (np.zeros(JOINT_COUNT) if joint_velocity is None
                else np.asarray(joint_velocity, dtype=float))
    torque = (np.zeros(JOINT_COUNT) if tau_est is None
              else np.asarray(tau_est, dtype=float))
    warm = np.full(JOINT_COUNT, 30) if temperature is None else np.asarray(temperature)
    faults = np.zeros(JOINT_COUNT, dtype=int) if motorstate is None else np.asarray(motorstate)

    motors = []
    for index in range(MOTOR_SLOT_COUNT):
        if index < JOINT_COUNT:
            motors.append(MotorState(
                q=float(position[index]), dq=float(velocity[index]),
                tau_est=float(torque[index]),
                temperature=[int(warm[index]) - 5, int(warm[index])],
                motorstate=int(faults[index]),
            ))
        else:
            motors.append(MotorState(mode=0, temperature=[0, 0]))
    message = LowState(
        mode_pr=mode_pr, mode_machine=mode_machine, tick=tick,
        imu_state=IMUState(quaternion=list(quaternion), gyroscope=list(gyroscope)),
        motor_state=motors,
    )
    message.crc = message_crc(message) if sign else 0xDEADBEEF
    return message


def make_low_cmd(size: int = MOTOR_SLOT_COUNT) -> LowCmd:
    return LowCmd(motor_cmd=[MotorCmd() for _ in range(size)])
