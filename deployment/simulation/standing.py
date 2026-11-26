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

    def advance(self) -> None:
        self.time += CONTROL_DT


def ground_g1_feet(simulation, *, tolerance: float = 1e-6) -> dict:
    """Lower the free root once so both G1 foot collision spheres touch the plane."""
    import mujoco

    model, data, mapping = simulation.model, simulation.data, simulation.mapping
    ground_id = model.geom("supermimic_bridge_ground").id
    ground_z = float(data.geom_xpos[ground_id, 2])
    foot_joints = ("left_ankle_roll_joint", "right_ankle_roll_joint")
    bottoms = []
    for name in foot_joints:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise RuntimeError(f"G1 foot joint is missing: {name}")
        body_id = int(model.jnt_bodyid[joint_id])
        spheres = [geom_id for geom_id in range(model.ngeom)
                   if int(model.geom_bodyid[geom_id]) == body_id
                   and int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_SPHERE)
                   and model.geom_contype[geom_id] != 0]
        if not spheres:
            raise RuntimeError(f"G1 foot collision spheres are missing below joint: {name}")
        bottoms.append(min(float(data.geom_xpos[geom_id, 2] - model.geom_size[geom_id, 0])
                           for geom_id in spheres))
    correction = ground_z - min(bottoms)
    root_z = mapping.root_qpos_address + 2
    data.qpos[root_z] += correction
    mujoco.mj_forward(model, data)
    corrected = [bottom + correction for bottom in bottoms]
    if any(abs(bottom - ground_z) > tolerance for bottom in corrected):
        raise RuntimeError(
            f"G1 feet are not level enough to ground together: bottoms={corrected}, ground={ground_z}"
        )
    return {"root_z_correction": correction, "ground_z": ground_z,
            "foot_bottom_z": corrected}


class MujocoStandingPlant:
    """Measured-state and effort-clipped PD plant for one 50 Hz controller.

    Physics is initialized by ``PolicySimulation`` exactly once.  Reference
    acceptance and session changes never touch qpos, qvel, or MuJoCo time.
    """

    def __init__(self, simulation, gains: ControllerGains,
                 clock: SimulatedClock | None = None) -> None:
        self.simulation = simulation
        self.gains = gains
        self.clock = clock or SimulatedClock()
        self.target = gains.standing_joint_position.copy()
        self.tick = 0
        self.physics_steps = 0
        self.torque_saturations = 0
        self.minimum_root_height = math.inf

    def snapshot(self) -> RobotSnapshot:
        import mujoco

        simulation, mapping = self.simulation, self.simulation.mapping
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(simulation.model, simulation.data,
                                 mujoco.mjtObj.mjOBJ_XBODY,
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
        position = np.asarray(target, dtype=np.float64)
        if position.shape != (ACTION_DIM,) or not np.isfinite(position).all():
            raise ValueError("Simulation target must contain 29 finite joint positions")
        self.target = position.copy()

    def step(self) -> None:
        import mujoco

        simulation, mapping = self.simulation, self.simulation.mapping
        for _ in range(simulation.substeps):
            torque = (self.gains.kp * (self.target - simulation.data.qpos[mapping.qpos_addresses])
                      - self.gains.kd * simulation.data.qvel[mapping.dof_addresses])
            self.torque_saturations += int(np.count_nonzero(
                np.abs(torque) > self.gains.torque_limit))
            simulation.data.qfrc_applied[:] = 0
            simulation.data.xfrc_applied[:] = 0
            simulation.data.qfrc_applied[mapping.dof_addresses] = np.clip(
                torque, -self.gains.torque_limit, self.gains.torque_limit)
            previous_time = float(simulation.data.time)
            mujoco.mj_step(simulation.model, simulation.data)
            self.physics_steps += 1
            if (simulation.data.time <= previous_time
                    or simulation.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number):
                raise RuntimeError("MuJoCo reset or reported unstable standing dynamics")
        mujoco.mj_forward(simulation.model, simulation.data)
        if not np.isfinite(simulation.data.qpos).all() or not np.isfinite(simulation.data.qvel).all():
            raise RuntimeError("MuJoCo reported nonfinite standing dynamics")
        self.minimum_root_height = min(
            self.minimum_root_height,
            float(simulation.data.xpos[mapping.root_body_id, 2]),
        )
        self.tick += 1
        self.clock.advance()


@dataclass(frozen=True)
class RootSupport:
    """Bounded Cartesian spring/damper used only while preparing in simulation."""

    linear_stiffness: float = 1500.0
    linear_damping: float = 200.0
    angular_stiffness: float = 300.0
    angular_damping: float = 40.0
    maximum_force: float = 1000.0
    maximum_torque: float = 300.0

    def __post_init__(self) -> None:
        values = tuple(self.to_dict().values())
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Root support parameters must be finite and nonnegative")

    def to_dict(self) -> dict[str, float]:
        return {
            "linear_stiffness": self.linear_stiffness,
            "linear_damping": self.linear_damping,
            "angular_stiffness": self.angular_stiffness,
            "angular_damping": self.angular_damping,
            "maximum_force": self.maximum_force,
            "maximum_torque": self.maximum_torque,
        }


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
    maximum_root_linear_speed: float = 0.0
    maximum_root_angular_speed: float = 0.0
    maximum_foot_movement: float | None = None
    left_foot_contact_samples: int | None = None
    right_foot_contact_samples: int | None = None
    maximum_ground_contact_force: float | None = None

    def to_dict(self) -> dict:
        return {
            "ticks": self.ticks,
            "inference_ticks": self.inference_ticks,
            "physics_steps": self.physics_steps,
            "torque_saturations": self.torque_saturations,
            "maximum_root_xy_drift": self.maximum_xy_drift,
            "maximum_tilt_radians": self.maximum_tilt_radians,
            "minimum_root_height": None if math.isinf(self.minimum_root_height) else self.minimum_root_height,
            "maximum_root_linear_speed": self.maximum_root_linear_speed,
            "maximum_root_angular_speed": self.maximum_root_angular_speed,
            "maximum_foot_movement": self.maximum_foot_movement,
            "left_foot_contact_samples": self.left_foot_contact_samples,
            "right_foot_contact_samples": self.right_foot_contact_samples,
            "maximum_ground_contact_force": self.maximum_ground_contact_force,
        }


class StandingDiagnostic:
    """Run RobotAdapter against continuously advancing MuJoCo physics."""

    def __init__(self, simulation, gains: ControllerGains, mode: str, seconds: float,
                 *, max_record_samples: int = 4096,
                 root_support: RootSupport | None = None) -> None:
        if mode not in ("direct-policy", "robot-startup"):
            raise ValueError(f"Unsupported standing diagnostic mode: {mode}")
        self.simulation = simulation
        self.gains = gains
        self.mode = mode
        self.seconds = seconds
        self.max_record_samples = max_record_samples
        self.root_support = root_support
        self.clock = SimulatedClock()
        self.target = gains.standing_joint_position.copy()
        self.tick = 0
        self.records: list[dict] = []
        self.record_truncated = False
        self.phase_metrics: dict[str, PhaseMetrics] = {}
        self.postrelease_metrics = PhaseMetrics()
        self.foot_body_ids = self._foot_body_ids()
        self.support_anchor_position: np.ndarray | None = None
        self.support_anchor_quaternion: np.ndarray | None = None
        self.support_release_time: float | None = None
        self.release_baseline: dict | None = None
        self.maximum_support_force = 0.0
        self.maximum_support_torque = 0.0
        self.last_support_wrench = np.zeros(6)
        self.previous_target: np.ndarray | None = None
        self.maximum_target_jump = 0.0
        self.first_release_target_jump: float | None = None
        self.postrelease_wrench_violations = 0
        self.maximum_postrelease_wrench = 0.0
        self.current_policy_sample: dict | None = None
        self.adapter = RobotAdapter(
            simulation.policy, gains, self.snapshot, self.set_target,
            monotonic=self.clock, perf_counter=self.clock,
            record_callback=self._capture_policy_sample,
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

    def _capture_policy_sample(self, sample: dict) -> None:
        """Keep the adapter's exact same-cycle inputs until simulation fields join it."""
        self.current_policy_sample = sample

    def _standing_reference(self) -> np.ndarray:
        reference = np.zeros((self.simulation.policy.goal_frames + 1, 71), dtype=np.float32)
        reference[:, 2] = 0.8
        reference[:, 3] = 1.0
        reference[:, 7:36] = self.gains.standing_joint_position
        return reference

    def _start(self) -> None:
        snapshot = self.snapshot()
        if self.mode == "robot-startup":
            if self.root_support is not None:
                root = self.simulation.mapping.root_body_id
                self.support_anchor_position = self.simulation.data.xpos[root].copy()
                self.support_anchor_quaternion = self.simulation.data.xquat[root].copy()
            self.adapter.prepare_standing(snapshot)
        else:
            self.adapter.accept_reference(self._standing_reference(), "standing", reset=True)
            self.adapter.mode = "policy"

    def _phase(self) -> str:
        if self.mode == "direct-policy":
            return "standing"
        if self.adapter.mode in ("pose_ramp", "measured_pose_ramp", "pose"):
            return "prepare"
        if self.adapter.mode == "policy_ramp":
            return "blend"
        return "standing"

    @staticmethod
    def _bounded(vector: np.ndarray, limit: float) -> np.ndarray:
        magnitude = float(np.linalg.norm(vector))
        if magnitude > limit and magnitude > 0:
            return vector * (limit / magnitude)
        return vector

    def _apply_root_support(self) -> tuple[np.ndarray, np.ndarray]:
        import mujoco

        simulation, mapping = self.simulation, self.simulation.mapping
        simulation.data.xfrc_applied[:] = 0
        self.last_support_wrench[:] = 0
        if self.root_support is None or self.support_release_time is not None:
            return np.zeros(3), np.zeros(3)
        root = mapping.root_body_id
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(simulation.model, simulation.data, mujoco.mjtObj.mjOBJ_XBODY,
                                 root, velocity, 0)
        orientation_error_local = np.zeros(3)
        mujoco.mju_subQuat(orientation_error_local, self.support_anchor_quaternion,
                           simulation.data.xquat[root])
        orientation_error = simulation.data.xmat[root].reshape(3, 3) @ orientation_error_local
        force = (self.root_support.linear_stiffness
                 * (self.support_anchor_position - simulation.data.xpos[root])
                 - self.root_support.linear_damping * velocity[3:])
        torque = (self.root_support.angular_stiffness * orientation_error
                  - self.root_support.angular_damping * velocity[:3])
        force = self._bounded(force, self.root_support.maximum_force)
        torque = self._bounded(torque, self.root_support.maximum_torque)
        simulation.data.xfrc_applied[root, :3] = force
        simulation.data.xfrc_applied[root, 3:] = torque
        self.last_support_wrench[:] = simulation.data.xfrc_applied[root]
        self.maximum_support_force = max(self.maximum_support_force, float(np.linalg.norm(force)))
        self.maximum_support_torque = max(self.maximum_support_torque, float(np.linalg.norm(torque)))
        return force, torque

    def _release_support(self) -> None:
        self.simulation.data.xfrc_applied[:] = 0
        self.last_support_wrench[:] = 0
        if self.support_release_time is not None or self.root_support is None:
            return
        root = self.simulation.mapping.root_body_id
        self.support_release_time = self.clock.time
        velocity = np.zeros(6)
        import mujoco
        mujoco.mj_objectVelocity(self.simulation.model, self.simulation.data,
                                 mujoco.mjtObj.mjOBJ_XBODY, root, velocity, 0)
        contacts = self._foot_contacts()
        self.release_baseline = {
            "time": self.clock.time,
            "root_position": self.simulation.data.xpos[root].copy(),
            "root_quaternion_wxyz": self.simulation.data.xquat[root].copy(),
            "root_angular_velocity": velocity[:3].copy(),
            "root_linear_velocity": velocity[3:].copy(),
            "feet_position": (None if self.foot_body_ids is None else
                              self.simulation.data.xpos[list(self.foot_body_ids)].copy()),
            "foot_contacts": contacts,
            "suspended_release": contacts is not None and contacts == [False, False],
        }
        self._measure(self.postrelease_metrics, count_contacts=False)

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
            self._apply_root_support()
            if self.support_release_time is not None:
                root_wrench = float(np.linalg.norm(
                    simulation.data.xfrc_applied[mapping.root_body_id]))
                self.maximum_postrelease_wrench = max(self.maximum_postrelease_wrench, root_wrench)
                self.postrelease_wrench_violations += int(root_wrench != 0.0)
            previous_time = float(simulation.data.time)
            mujoco.mj_step(simulation.model, simulation.data)
            metrics.physics_steps += 1
            if (simulation.data.time <= previous_time
                    or simulation.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number):
                raise RuntimeError("MuJoCo reset or reported unstable standing dynamics")
        simulation.data.xfrc_applied[:] = 0
        mujoco.mj_forward(simulation.model, simulation.data)
        if not np.isfinite(simulation.data.qpos).all() or not np.isfinite(simulation.data.qvel).all():
            raise RuntimeError("MuJoCo reported nonfinite standing dynamics")

    def _foot_contacts(self) -> list[bool] | None:
        if self.foot_body_ids is None:
            return None
        data = self.simulation.data
        ground = self.simulation.model.geom("supermimic_bridge_ground").id
        contacts = [False, False]
        for contact in data.contact[:data.ncon]:
            geoms = (contact.geom1, contact.geom2)
            if ground not in geoms:
                continue
            other = geoms[1] if geoms[0] == ground else geoms[0]
            body = int(self.simulation.model.geom_bodyid[other])
            for index, foot_body in enumerate(self.foot_body_ids):
                contacts[index] |= body == foot_body
        return contacts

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
        root_velocity = np.zeros(6)
        import mujoco
        mujoco.mj_objectVelocity(self.simulation.model, data, mujoco.mjtObj.mjOBJ_XBODY,
                                 mapping.root_body_id, root_velocity, 0)
        metrics.maximum_root_angular_speed = max(
            metrics.maximum_root_angular_speed, float(np.linalg.norm(root_velocity[:3])))
        metrics.maximum_root_linear_speed = max(
            metrics.maximum_root_linear_speed, float(np.linalg.norm(root_velocity[3:])))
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
                maximum_force = 0.0
                contact_force = np.zeros(6)
                for contact_index, contact in enumerate(data.contact[:data.ncon]):
                    geoms = (contact.geom1, contact.geom2)
                    if ground not in geoms:
                        continue
                    mujoco.mj_contactForce(self.simulation.model, data, contact_index, contact_force)
                    maximum_force = max(maximum_force, float(np.linalg.norm(contact_force[:3])))
                    other = geoms[1] if geoms[0] == ground else geoms[0]
                    body = int(self.simulation.model.geom_bodyid[other])
                    for index, foot_body in enumerate(self.foot_body_ids):
                        if body == foot_body:
                            contacts[index].add(other)
                metrics.maximum_ground_contact_force = max(
                    metrics.maximum_ground_contact_force or 0.0, maximum_force)
                metrics.left_foot_contact_samples += int(bool(contacts[0]))
                metrics.right_foot_contact_samples += int(bool(contacts[1]))

    def _record(self, phase: str, *, inference_valid: bool, input_previous_action: np.ndarray) -> None:
        if len(self.records) >= self.max_record_samples:
            self.record_truncated = True
            return
        sample = self.current_policy_sample or {}
        snapshot = sample.get("snapshot")
        goal = sample.get("goal", np.empty(0, dtype=np.float32))
        self.records.append({
            "phase": phase, "time": self.clock.time,
            "joint_position": (self.snapshot().joint_position if snapshot is None
                               else snapshot.joint_position.copy()),
            "joint_velocity": (self.snapshot().joint_velocity if snapshot is None
                               else snapshot.joint_velocity.copy()),
            "root_quaternion_wxyz": (self.snapshot().root_quaternion_wxyz if snapshot is None
                                     else snapshot.root_quaternion_wxyz.copy()),
            "root_position": self.simulation.data.xpos[self.simulation.mapping.root_body_id].copy(),
            "angular_velocity_body": (self.snapshot().angular_velocity_body if snapshot is None
                                      else snapshot.angular_velocity_body.copy()),
            "input_previous_action": np.asarray(
                sample.get("input_previous_action", input_previous_action)).copy(),
            "blend_fraction": sample.get("blend_fraction", self.adapter.ramp_fraction),
            "inference_valid": inference_valid and sample.get("status") == "success",
            "history": None if sample.get("history") is None else sample["history"].copy(),
            "goal": np.asarray(goal).copy(),
            "action": None if sample.get("raw_action") is None else sample["raw_action"].copy(),
            "target": np.asarray(sample.get("final_target", self.target)).copy(),
            "support_active": self.root_support is not None and self.support_release_time is None,
            "external_root_wrench": self.last_support_wrench.copy(),
            "foot_contacts": self._foot_contacts(),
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
            self.current_policy_sample = None
            advanced = self.adapter.advance()
            if phase in ("blend", "standing") and (not advanced or self.adapter.discarded_ticks > previous_discards):
                raise RuntimeError(f"Standing policy inference failed during {phase}")
            fresh_inference = phase in ("blend", "standing") and self.adapter.steps > previous_steps
            inference_valid = fresh_inference and self.adapter.discarded_ticks == previous_discards
            target_jump = (0.0 if self.previous_target is None else float(np.max(
                np.abs(self.target - self.previous_target))))
            self.maximum_target_jump = max(self.maximum_target_jump, target_jump)
            if inference_valid and self.root_support is not None and self.support_release_time is None:
                # The target exists, but no physics step has consumed it yet.
                self.first_release_target_jump = target_jump
                self._release_support()
            self.previous_target = self.target.copy()
            metrics.ticks += 1
            metrics.inference_ticks += self.adapter.steps - previous_steps
            self._record(phase, inference_valid=inference_valid,
                         input_previous_action=input_previous_action)
            saturation_before = metrics.torque_saturations
            self._step_physics(metrics)
            saturation_delta = metrics.torque_saturations - saturation_before
            self.clock.time += CONTROL_DT
            self.tick += 1
            self._measure(metrics)
            if self.support_release_time is not None:
                self.postrelease_metrics.ticks += 1
                self.postrelease_metrics.physics_steps += self.simulation.substeps
                self.postrelease_metrics.inference_ticks += int(inference_valid)
                self.postrelease_metrics.torque_saturations += saturation_delta
                self._measure(self.postrelease_metrics)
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
            "mujoco_version": __import__("mujoco").__version__,
            "support": {
                "enabled": self.root_support is not None,
                "parameters": None if self.root_support is None else self.root_support.to_dict(),
                "anchor_position": (None if self.support_anchor_position is None else
                                    self.support_anchor_position.tolist()),
                "anchor_quaternion_wxyz": (None if self.support_anchor_quaternion is None else
                                            self.support_anchor_quaternion.tolist()),
                "release_time": self.support_release_time,
                "maximum_applied_force": self.maximum_support_force,
                "maximum_applied_torque": self.maximum_support_torque,
                "postrelease_wrench_always_zero": self.postrelease_wrench_violations == 0,
                "postrelease_wrench_violations": self.postrelease_wrench_violations,
                "maximum_postrelease_wrench": self.maximum_postrelease_wrench,
            },
            "release_baseline": (None if self.release_baseline is None else {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in self.release_baseline.items()
            }),
            "target_change": {
                "maximum_per_tick_radians": self.maximum_target_jump,
                "first_release_target_jump_radians": self.first_release_target_jump,
            },
            "postrelease_overall": (None if self.release_baseline is None
                                    else self.postrelease_metrics.to_dict()),
            "phases": {name: values.to_dict() for name, values in self.phase_metrics.items()},
            "total_control_ticks": self.tick,
            "total_inference_ticks": self.adapter.steps,
            "discarded_inference_ticks": self.adapter.discarded_ticks,
            "record_samples": len(self.records), "record_truncated": self.record_truncated,
            "success_evaluated": False,
        }

    def save_record(self, path: Path) -> None:
        goal_shape = next((record["goal"].shape for record in self.records
                           if record["goal"].size), (0,))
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
            "goal": np.asarray([
                (np.zeros(goal_shape, dtype=np.float32)
                 if record["goal"].size == 0 else record["goal"])
                for record in self.records]),
            "target": np.asarray([record["target"] for record in self.records]),
            "action": np.asarray([np.full(ACTION_DIM, np.nan) if record["action"] is None else record["action"]
                                  for record in self.records]),
            "support_active": np.asarray([record["support_active"] for record in self.records]),
            "external_root_wrench": np.asarray([record["external_root_wrench"] for record in self.records]),
            "foot_contacts": np.asarray([
                ([False, False] if record["foot_contacts"] is None else record["foot_contacts"])
                for record in self.records], dtype=bool),
            "history_valid": np.asarray([record["history"] is not None for record in self.records]),
            "observation_schema": np.asarray(self.simulation.policy.observation_schema),
            "observation_dim": np.asarray(self.simulation.policy.observation_dim, dtype=np.int64),
            "history": np.asarray([np.zeros((self.simulation.policy.history_length,
                                             self.simulation.policy.observation_dim), dtype=np.float32)
                                   if record["history"] is None else record["history"] for record in self.records]),
        }
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)


def run_standing_diagnostic(simulation, gains: ControllerGains, mode: str, seconds: float,
                            record: Path | None, metrics: Path | None, *,
                            root_support: RootSupport | None = None) -> dict:
    diagnostic = StandingDiagnostic(simulation, gains, mode, seconds,
                                    root_support=root_support)
    report = diagnostic.run()
    if record is not None:
        diagnostic.save_record(record)
    if metrics is not None:
        with metrics.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return report
