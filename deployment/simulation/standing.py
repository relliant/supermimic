"""Transport-free headless standing diagnostics for the deployment controller."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from deployment.common.contract import ACTION_DIM, CONTROL_DT, sha256_file
from deployment.robot.control import RobotAdapter
from deployment.robot.gains import ControllerGains
from deployment.robot.lowstate import RobotSnapshot
from deployment.simulation.dds_bridge import PHYSICS_DT


class SimulatedClock:
    def __init__(self) -> None:
        self.time = 0.0

    def __call__(self) -> float:
        return self.time


@dataclass
class PhaseMetrics:
    start_xy: np.ndarray | None = None
    start_feet: np.ndarray | None = None
    ticks: int = 0
    inference_ticks: int = 0
    physics_steps: int = 0
    torque_saturations: int = 0
    maximum_xy_drift: float = 0.0
    maximum_tilt_radians: float = 0.0
    minimum_root_height: float = math.inf
    maximum_foot_movement: float | None = None
    left_foot_contact_samples: int | None = None
    right_foot_contact_samples: int | None = None

    def to_dict(self) -> dict:
        return {
            "ticks": self.ticks,
            "inference_ticks": self.inference_ticks,
            "physics_steps": self.physics_steps,
            "torque_saturations": self.torque_saturations,
            "maximum_root_xy_drift": self.maximum_xy_drift,
            "maximum_tilt_radians": self.maximum_tilt_radians,
            "minimum_root_height": None if math.isinf(self.minimum_root_height) else self.minimum_root_height,
            "maximum_foot_movement": self.maximum_foot_movement,
            "left_foot_contact_samples": self.left_foot_contact_samples,
            "right_foot_contact_samples": self.right_foot_contact_samples,
        }


class StandingDiagnostic:
    """Run RobotAdapter against continuously advancing MuJoCo physics."""

    def __init__(self, simulation, gains: ControllerGains, mode: str, seconds: float,
                 *, max_record_samples: int = 4096) -> None:
        if mode not in ("direct-policy", "robot-startup"):
            raise ValueError(f"Unsupported standing diagnostic mode: {mode}")
        self.simulation = simulation
        self.gains = gains
        self.mode = mode
        self.seconds = seconds
        self.max_record_samples = max_record_samples
        self.clock = SimulatedClock()
        self.target = gains.standing_joint_position.copy()
        self.tick = 0
        self.records: list[dict] = []
        self.record_truncated = False
        self.phase_metrics: dict[str, PhaseMetrics] = {}
        self.foot_body_ids = self._foot_body_ids()
        self.adapter = RobotAdapter(
            simulation.policy, gains, self.snapshot, self.set_target,
            monotonic=self.clock, perf_counter=self.clock,
        )

    def _foot_body_ids(self) -> tuple[int, int] | None:
        names = (("left_ankle_roll_link", "left_foot"), ("right_ankle_roll_link", "right_foot"))
        found = []
        import mujoco

        for candidates in names:
            body_id = next((identifier for name in candidates
                            if (identifier := mujoco.mj_name2id(
                                self.simulation.model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0), None)
            if body_id is None:
                return None
            found.append(body_id)
        return tuple(found)

    def snapshot(self) -> RobotSnapshot:
        import mujoco

        simulation, mapping = self.simulation, self.simulation.mapping
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(simulation.model, simulation.data, mujoco.mjtObj.mjOBJ_XBODY,
                                 mapping.root_body_id, velocity, 1)
        return RobotSnapshot(
            joint_position=simulation.data.qpos[mapping.qpos_addresses].copy(),
            joint_velocity=simulation.data.qvel[mapping.dof_addresses].copy(),
            measured_torque=np.zeros(ACTION_DIM), temperature=np.zeros(ACTION_DIM),
            motorstate=np.zeros(ACTION_DIM, dtype=np.int64),
            root_quaternion_wxyz=simulation.data.xquat[mapping.root_body_id].copy(),
            angular_velocity_body=velocity[:3].copy(), mode_pr=0, mode_machine=0,
            tick=self.tick, received_at=self.clock.time, accepted_index=self.tick,
        )

    def set_target(self, target) -> None:
        self.target = np.asarray(target, dtype=np.float64).copy()

    def _standing_reference(self) -> np.ndarray:
        reference = np.zeros((self.simulation.policy.goal_frames + 1, 71), dtype=np.float32)
        reference[:, 2] = 0.8
        reference[:, 3] = 1.0
        reference[:, 7:36] = self.gains.standing_joint_position
        return reference

    def _start(self) -> None:
        snapshot = self.snapshot()
        if self.mode == "robot-startup":
            self.adapter.prepare_standing(snapshot)
        else:
            self.adapter.accept_reference(self._standing_reference(), "standing", reset=True)
            self.adapter.mode = "policy"

    def _phase(self) -> str:
        if self.mode == "direct-policy":
            return "standing"
        if self.adapter.mode in ("pose_ramp", "pose"):
            return "prepare"
        if self.adapter.mode == "policy_ramp":
            return "blend"
        return "standing"

    def _step_physics(self, metrics: PhaseMetrics) -> None:
        import mujoco

        simulation, mapping = self.simulation, self.simulation.mapping
        for _ in range(simulation.substeps):
            torque = (self.gains.kp * (self.target - simulation.data.qpos[mapping.qpos_addresses])
                      - self.gains.kd * simulation.data.qvel[mapping.dof_addresses])
            metrics.torque_saturations += int(np.count_nonzero(np.abs(torque) > self.gains.torque_limit))
            simulation.data.qfrc_applied[:] = 0
            simulation.data.qfrc_applied[mapping.dof_addresses] = np.clip(
                torque, -self.gains.torque_limit, self.gains.torque_limit)
            previous_time = float(simulation.data.time)
            mujoco.mj_step(simulation.model, simulation.data)
            metrics.physics_steps += 1
            if (simulation.data.time <= previous_time
                    or simulation.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number):
                raise RuntimeError("MuJoCo reset or reported unstable standing dynamics")
        mujoco.mj_forward(simulation.model, simulation.data)
        if not np.isfinite(simulation.data.qpos).all() or not np.isfinite(simulation.data.qvel).all():
            raise RuntimeError("MuJoCo reported nonfinite standing dynamics")

    def _measure(self, metrics: PhaseMetrics, *, count_contacts: bool = True) -> None:
        data, mapping = self.simulation.data, self.simulation.mapping
        xyz = data.xpos[mapping.root_body_id]
        if metrics.start_xy is None:
            metrics.start_xy = xyz[:2].copy()
        metrics.maximum_xy_drift = max(metrics.maximum_xy_drift,
                                       float(np.linalg.norm(xyz[:2] - metrics.start_xy)))
        quaternion = data.xquat[mapping.root_body_id]
        metrics.maximum_tilt_radians = max(metrics.maximum_tilt_radians,
            math.acos(float(np.clip(1.0 - 2.0 * (quaternion[1] ** 2 + quaternion[2] ** 2), -1.0, 1.0))))
        metrics.minimum_root_height = min(metrics.minimum_root_height, float(xyz[2]))
        if self.foot_body_ids is not None:
            feet = data.xpos[list(self.foot_body_ids)].copy()
            if metrics.start_feet is None:
                metrics.start_feet = feet
                metrics.left_foot_contact_samples = 0
                metrics.right_foot_contact_samples = 0
            metrics.maximum_foot_movement = max(metrics.maximum_foot_movement or 0.0,
                float(np.max(np.linalg.norm(feet - metrics.start_feet, axis=1))))
            if count_contacts:
                ground = self.simulation.model.geom("supermimic_bridge_ground").id
                contacts = [set() for _ in self.foot_body_ids]
                for contact in data.contact[:data.ncon]:
                    geoms = (contact.geom1, contact.geom2)
                    if ground not in geoms:
                        continue
                    other = geoms[1] if geoms[0] == ground else geoms[0]
                    body = int(self.simulation.model.geom_bodyid[other])
                    for index, foot_body in enumerate(self.foot_body_ids):
                        if body == foot_body:
                            contacts[index].add(other)
                metrics.left_foot_contact_samples += int(bool(contacts[0]))
                metrics.right_foot_contact_samples += int(bool(contacts[1]))

    def _record(self, phase: str, *, inference_valid: bool, input_previous_action: np.ndarray) -> None:
        if len(self.records) >= self.max_record_samples:
            self.record_truncated = True
            return
        goal = self.adapter._goal().copy() if self.adapter.window is not None else np.empty(0, dtype=np.float32)
        snapshot = self.snapshot()
        self.records.append({
            "phase": phase, "time": self.clock.time,
            "joint_position": snapshot.joint_position,
            "joint_velocity": snapshot.joint_velocity,
            "root_quaternion_wxyz": snapshot.root_quaternion_wxyz,
            "root_position": self.simulation.data.xpos[self.simulation.mapping.root_body_id].copy(),
            "angular_velocity_body": snapshot.angular_velocity_body,
            "input_previous_action": input_previous_action.copy(),
            "blend_fraction": self.adapter.ramp_fraction,
            "inference_valid": inference_valid,
            "history": None if self.adapter.history is None else self.adapter.history.copy(),
            "goal": goal,
            "action": None if self.adapter.last_action is None else self.adapter.last_action.copy(),
            "target": self.target.copy(),
        })

    def run(self) -> dict:
        self._start()
        postblend_ticks = round(self.seconds / CONTROL_DT)
        standing_ticks = 0
        confirmed = self.mode == "direct-policy"
        while standing_ticks < postblend_ticks:
            phase = self._phase()
            created = phase not in self.phase_metrics
            metrics = self.phase_metrics.setdefault(phase, PhaseMetrics())
            if created:
                self._measure(metrics, count_contacts=False)
            previous_steps = self.adapter.steps
            previous_discards = self.adapter.discarded_ticks
            input_previous_action = self.adapter.previous_action.copy()
            advanced = self.adapter.advance()
            if phase in ("blend", "standing") and (not advanced or self.adapter.discarded_ticks > previous_discards):
                raise RuntimeError(f"Standing policy inference failed during {phase}")
            fresh_inference = phase in ("blend", "standing") and self.adapter.steps > previous_steps
            inference_valid = fresh_inference and self.adapter.discarded_ticks == previous_discards
            metrics.ticks += 1
            metrics.inference_ticks += self.adapter.steps - previous_steps
            self._record(phase, inference_valid=inference_valid,
                         input_previous_action=input_previous_action)
            self._step_physics(metrics)
            self.clock.time += CONTROL_DT
            self.tick += 1
            self._measure(metrics)
            if self.mode == "robot-startup" and not confirmed and self.adapter.mode == "pose":
                self.adapter.begin_standing_policy()
                confirmed = True
            if phase == "standing":
                standing_ticks += 1
        return {
            "schema": "supermimic.standing_diagnostic.v1",
            "mode": self.mode, "postblend_seconds_requested": self.seconds,
            "simulation_seconds": self.clock.time,
            "policy": str(self.simulation.policy.path),
            "policy_sha256": sha256_file(self.simulation.policy.path),
            "mjcf": str(self.simulation.mjcf), "mjcf_sha256": sha256_file(self.simulation.mjcf),
            "gains": self.gains.describe(),
            "control_dt": CONTROL_DT, "physics_dt": PHYSICS_DT,
            "phases": {name: values.to_dict() for name, values in self.phase_metrics.items()},
            "total_control_ticks": self.tick,
            "total_inference_ticks": self.adapter.steps,
            "discarded_inference_ticks": self.adapter.discarded_ticks,
            "record_samples": len(self.records), "record_truncated": self.record_truncated,
            "success_evaluated": False,
        }

    def save_record(self, path: Path) -> None:
        arrays = {
            "phase": np.asarray([record["phase"] for record in self.records]),
            "time": np.asarray([record["time"] for record in self.records]),
            "joint_position": np.asarray([record["joint_position"] for record in self.records]),
            "joint_velocity": np.asarray([record["joint_velocity"] for record in self.records]),
            "root_position": np.asarray([record["root_position"] for record in self.records]),
            "root_quaternion_wxyz": np.asarray([record["root_quaternion_wxyz"] for record in self.records]),
            "angular_velocity_body": np.asarray([record["angular_velocity_body"] for record in self.records]),
            "input_previous_action": np.asarray([record["input_previous_action"] for record in self.records]),
            "blend_fraction": np.asarray([record["blend_fraction"] for record in self.records]),
            "inference_valid": np.asarray([record["inference_valid"] for record in self.records]),
            "goal": np.asarray([record["goal"] for record in self.records]),
            "target": np.asarray([record["target"] for record in self.records]),
            "action": np.asarray([np.full(ACTION_DIM, np.nan) if record["action"] is None else record["action"]
                                  for record in self.records]),
            "history_valid": np.asarray([record["history"] is not None for record in self.records]),
            "history": np.asarray([np.zeros((self.simulation.policy.history_length, 99), dtype=np.float32)
                                   if record["history"] is None else record["history"] for record in self.records]),
        }
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)


def run_standing_diagnostic(simulation, gains: ControllerGains, mode: str, seconds: float,
                            record: Path | None, metrics: Path | None) -> dict:
    diagnostic = StandingDiagnostic(simulation, gains, mode, seconds)
    report = diagnostic.run()
    if record is not None:
        diagnostic.save_record(record)
    if metrics is not None:
        with metrics.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return report
