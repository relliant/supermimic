"""Standalone ONNX control timing/reset tests; no DDS or robot connections."""

from pathlib import Path
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from deployment.simulation import sim2sim
from deployment.common.contract import DEFAULT_JOINT_POSITION, G1_JOINT_NAMES, build_goals
from deployment.streaming.receiver import ReferenceReceiver
from deployment.streaming.protocol import ReferencePacket
from deployment.robot.control import (
    ControlLifecycle, PHASE_HOLD, PHASE_POLICY_DIRECT_PENDING, PHASE_PREPARING,
    PHASE_REENTRY, PHASE_STANDING, PHASE_STAND_HOLD, RobotAdapter,
)
from deployment.robot.gains import ControllerGains, PreparationMode
from deployment.robot.lowstate import RobotSnapshot
from deployment.simulation.standing import (
    MujocoStandingPlant, RootSupport, SimulatedClock, StandingDiagnostic, ground_g1_feet,
)
from deployment.streaming.live import LiveReferencePacket, LiveReferenceReceiver


class RecordingPolicy:
    history_length = 3
    goal_frames = 2
    observation_schema = "legacy99"
    observation_dim = 99

    def __init__(self, path):
        self.path = Path(path)
        self.calls = []

    def infer(self, history, goal):
        self.calls.append((history.copy(), goal.copy()))
        return np.full(29, 0.25, dtype=np.float32)


@pytest.fixture
def simulation(tmp_path):
    joint_bodies = ''.join(
        f'<body name="body_{index}" pos="0 0 {0.01 * index}">'
        f'<joint name="{joint_name}" type="hinge" limited="true" range="-3 3"/>'
        '<geom type="sphere" size="0.01" mass="0.01"/></body>'
        for index, joint_name in reversed(list(enumerate(G1_JOINT_NAMES)))
    )
    model_path = tmp_path / 'robot.xml'
    model_path.write_text(
        '<mujoco><compiler angle="radian"/><worldbody><body name="pelvis" pos="0 0 1">'
        '<freejoint/><geom type="sphere" size="0.1" mass="10"/>'
        '<geom name="visual_only" type="sphere" size="0.2" contype="0" conaffinity="0" mass="0"/>'
        + joint_bodies + '</body></worldbody></mujoco>'
    )
    policy_path = tmp_path / 'policy.onnx'
    policy_path.write_bytes(b'fake policy for controlled stepping, no inference file loaded')
    motion_path = tmp_path / 'reference.csv'
    motion_path.write_text('fixture provenance')
    reference = np.zeros((6, 71), dtype=np.float32)
    reference[:, 2] = 1.0
    reference[:, 3] = 1.0
    reference[:, 7:36] = DEFAULT_JOINT_POSITION
    reference[:, 65] = 0.1
    clip = sim2sim.MotionClip(motion_path, reference, build_goals(reference, 2))
    return sim2sim.PolicySimulation(RecordingPolicy(policy_path), model_path, clip)


def test_control_timing_history_and_applied_action(simulation):
    simulation.advance()
    history, goal = simulation.policy.calls[0]
    np.testing.assert_array_equal(history[0], history[-1])
    np.testing.assert_array_equal(goal, simulation.clip.goals[0])
    np.testing.assert_allclose(simulation.target, simulation.physics.default_joint_position + 0.25 * simulation.physics.action_scale)
    assert simulation.data.time == pytest.approx(0.02)
    assert simulation.frame == 1
    first_observation = history[-1].copy()
    simulation.advance()
    history, goal = simulation.policy.calls[1]
    np.testing.assert_array_equal(history[-2], first_observation)
    # Previous action occupies features 64..92 in the unscaled 99D contract.
    np.testing.assert_array_equal(history[-1, 64:93], np.full(29, 0.25))
    np.testing.assert_array_equal(goal, simulation.clip.goals[1])
    assert simulation.data.time == pytest.approx(0.04)
    assert simulation.sample_count == 2


def test_reset_changes_reference_and_resets_controller_transaction(simulation, tmp_path):
    simulation.advance()
    reference = simulation.clip.reference.copy()
    reference[:, 0] += 2
    reference[:, 7] += 0.1
    other_path = tmp_path / 'other.csv'
    other_path.write_text('another clip')
    simulation.reset(sim2sim.MotionClip(other_path, reference, build_goals(reference, 2)))
    assert simulation.frame == 0
    assert simulation.data.time == 0
    assert simulation.history is None
    assert simulation.sample_count == 0
    np.testing.assert_array_equal(simulation.previous_action, np.zeros(29))
    np.testing.assert_allclose(simulation.data.qpos[simulation.mapping.qpos_addresses], reference[0, 7:36])
    np.testing.assert_allclose(simulation.data.qvel[simulation.mapping.root_dof_address], 0.1)
    simulation.advance()
    np.testing.assert_array_equal(simulation.policy.calls[-1][1], simulation.clip.goals[0])


def test_ghost_does_not_modify_physics_or_add_collisions(simulation):
    import mujoco

    simulation.advance()
    actual_position = simulation.data.qpos.copy()
    actual_velocity = simulation.data.qvel.copy()
    geometry_count = simulation.model.ngeom
    simulation.update_ghost(anchor_xy=True)
    scene = mujoco.MjvScene(simulation.model, maxgeom=200)
    simulation.add_ghost(scene, mujoco.MjvOption())
    assert scene.ngeom > 0
    assert scene.ngeom <= geometry_count
    assert simulation.model.ngeom == geometry_count
    visual_id = simulation.model.geom('visual_only').id
    assert simulation.model.geom_contype[visual_id] == 0
    assert simulation.model.geom_conaffinity[visual_id] == 0
    assert scene.geoms[0].rgba[3] == pytest.approx(0.3)
    np.testing.assert_array_equal(simulation.data.qpos, actual_position)
    np.testing.assert_array_equal(simulation.data.qvel, actual_velocity)


def test_goal_tail_keeps_recorded_velocity_but_zeros_synthetic_hold(simulation):
    reference = simulation.clip.reference.copy()
    reference[:, 36:65] = 2.0
    reference[:, 65:71] = 3.0
    goals = build_goals(reference, 2).reshape(len(reference), 2, 73)
    legacy_goals = build_goals(reference, 2, hold_final_velocity=True).reshape(len(reference), 2, 73)
    np.testing.assert_array_equal(goals[-2, 0], legacy_goals[-2, 0])
    np.testing.assert_array_equal(goals[-2, 1, 9:15], np.zeros(6))
    np.testing.assert_array_equal(goals[-2, 1, 44:], np.zeros(29))
    np.testing.assert_array_equal(legacy_goals[-2, 1, 9:15], np.full(6, 3.0))
    np.testing.assert_allclose(legacy_goals[-2, 1, 44:], 0.2)


def test_end_of_clip_does_not_silently_loop(simulation):
    for _ in range(5):
        simulation.advance()
    assert simulation.finished
    assert simulation.data.time == pytest.approx(0.1)
    with pytest.raises(RuntimeError, match='Clip ended'):
        simulation.advance()


def test_stream_starts_without_clip_then_waits_for_valid_session(simulation):
    waiting = sim2sim.PolicySimulation(simulation.policy, simulation.mjcf)
    receiver = ReferenceReceiver('controller', 2, 0.5)
    assert waiting.data.time == 0
    assert waiting.history is None
    assert receiver.accept(None, waiting, wall_time=100, monotonic_time=0) is False
    reference = simulation.clip.reference[:3]
    packet = ReferencePacket('controller', 'session', 0, 100, 'start', 'remote_walk', 'recorded', reference)
    assert receiver.accept(packet.encode(), waiting, wall_time=100, monotonic_time=0)
    assert waiting.data.time == pytest.approx(0.02)
    assert waiting.clip.name == 'remote_walk'
    assert receiver.status(paused=False)['sequence'] == 0
    assert not receiver.accept(packet.encode(), waiting, wall_time=100.1, monotonic_time=0.1)
    assert waiting.data.time == pytest.approx(0.02)


def test_stream_frames_preserve_physics_and_history_and_stop_does_not_step(simulation):
    receiver = ReferenceReceiver('controller', 2, 0.5)
    reference = simulation.clip.reference[:3].copy()
    packet = ReferencePacket('controller', 'session', 0, 100, 'start', 'remote', 'recorded', reference)
    assert receiver.accept(packet.encode(), simulation, wall_time=100, monotonic_time=0)
    original_history = simulation.history.copy()
    reference[:, 0] = 100  # A new reference root must not teleport the physical root.
    update = replace(packet, state='frame', sequence=1, reference=reference)
    assert receiver.accept(update.encode(), simulation, wall_time=100.02, monotonic_time=0.02)
    assert simulation.data.time == pytest.approx(0.04)
    assert simulation.data.qpos[0] < 1
    np.testing.assert_array_equal(simulation.history[-2], original_history[-1])
    stop = replace(packet, state='stop', sequence=2, reference=None)
    assert not receiver.accept(stop.encode(), simulation, wall_time=100.04, monotonic_time=0.04)
    assert receiver.state == 'stopped'
    assert receiver.sequence == 2
    assert simulation.data.time == pytest.approx(0.04)
    assert not receiver.accept(replace(update, sequence=3).encode(), simulation, wall_time=100.05, monotonic_time=0.05)
    assert simulation.data.time == pytest.approx(0.04)


def test_stream_timeout_rejects_replay_and_requires_new_session(simulation):
    receiver = ReferenceReceiver('controller', 2, 0.5)
    packet = ReferencePacket('controller', 'session', 0, 100, 'start', 'walk', 'recorded', simulation.clip.reference[:3])
    receiver.accept(packet.encode(), simulation, wall_time=100, monotonic_time=0)
    receiver.accept(None, simulation, wall_time=100.6, monotonic_time=0.6)
    assert receiver.state == 'stale'
    replay = replace(packet, state='frame', sequence=1, sent_at=100.6)
    assert not receiver.accept(replay.encode(), simulation, wall_time=100.6, monotonic_time=0.6)
    assert simulation.data.time == pytest.approx(0.02)
    restart = replace(packet, session_id='new_session', sent_at=100.6)
    assert receiver.accept(restart.encode(), simulation, wall_time=100.6, monotonic_time=0.6)
    assert receiver.state == 'playing'
    assert simulation.data.time == pytest.approx(0.02)  # explicit simulation reset


def test_stream_invalid_or_wrong_controller_cannot_run_physics(simulation):
    receiver = ReferenceReceiver('controller', 2, 0.5)
    packet = ReferencePacket('old_controller', 'session', 0, 100, 'start', 'walk', 'recorded', simulation.clip.reference[:3])
    assert not receiver.accept(packet.encode(), simulation, wall_time=100, monotonic_time=0)
    assert simulation.data.time == 0
    assert receiver.session_id is None
    assert not receiver.accept(b'{"malformed":true}', simulation, wall_time=100, monotonic_time=0)
    assert receiver.state == 'error'
    assert simulation.data.time == 0


def test_fresh_packet_after_elapsed_idle_timeout_requires_new_start(simulation):
    receiver = ReferenceReceiver('controller', 2, 0.5)
    packet = ReferencePacket('controller', 'session', 0, 100, 'start', 'walk', 'recorded', simulation.clip.reference[:3])
    assert receiver.accept(packet.encode(), simulation, wall_time=100, monotonic_time=0)
    fresh_but_late = replace(packet, state='frame', sequence=1, sent_at=101)
    assert not receiver.accept(fresh_but_late.encode(), simulation, wall_time=101, monotonic_time=1)
    assert receiver.state == 'stale'
    assert simulation.data.time == pytest.approx(0.02)


def test_headless_cli_records_actual_state_and_exact_time(simulation, monkeypatch, tmp_path):
    monkeypatch.setattr(sim2sim, 'OnnxPolicy', lambda path, **kwargs: simulation.policy)
    monkeypatch.setattr(sim2sim.MotionClip, 'load', lambda *arguments: simulation.clip)
    trajectory_path = tmp_path / 'states.npz'
    metrics_path = tmp_path / 'metrics.json'
    assert sim2sim.main([
        '--policy', str(simulation.policy.path), '--motion', str(simulation.clip.path),
        '--mjcf', str(simulation.mjcf), '--headless', '--no-realtime', '--seconds', '0.06',
        '--record', str(trajectory_path), '--metrics', str(metrics_path), '--visual-hands', 'none',
    ]) == 0
    with np.load(trajectory_path, allow_pickle=False) as trajectory:
        np.testing.assert_allclose(trajectory['time'], [0, 0.02, 0.04, 0.06])
        assert trajectory['joint_position'].shape == (4, 29)
        assert trajectory['reference'].shape == (4, 71)
        assert not np.array_equal(trajectory['joint_position'][-1], trajectory['reference'][-1, 7:36])
    with pytest.raises(ValueError, match='must not exist'):
        sim2sim.validate_output(trajectory_path)


class LifecyclePolicy:
    history_length = 3
    goal_frames = 2

    def __init__(self, schema):
        self.observation_schema = schema
        self.observation_dim = 93 if schema == "paper93" else 99
        self.calls = 0

    def infer(self, history, goal):
        self.calls += 1
        assert history.shape == (self.history_length, self.observation_dim)
        assert goal.shape == (self.goal_frames * 73,)
        return np.zeros(29, dtype=np.float32)


class FakeLifecyclePlant:
    def __init__(self, position):
        self.position = np.asarray(position, dtype=np.float64).copy()
        self.velocity = np.zeros(29, dtype=np.float64)
        self.time = 0.0
        self.physics_steps = 0
        self.target = self.position.copy()

    def snapshot(self):
        return RobotSnapshot(
            joint_position=self.position.copy(), joint_velocity=self.velocity.copy(),
            measured_torque=np.zeros(29), temperature=np.zeros(29),
            motorstate=np.zeros(29, dtype=np.int64),
            root_quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            angular_velocity_body=np.zeros(3), mode_pr=0, mode_machine=0,
            tick=self.physics_steps // 10, received_at=self.time,
            accepted_index=self.physics_steps // 10,
        )

    def set_target(self, target):
        self.target = np.asarray(target, dtype=np.float64).copy()

    def step(self):
        self.physics_steps += 10
        self.time += 0.02


def live_packet(controller_id, session_id, joints, *, sequence=0, state="start", now=1000.0):
    reference = np.zeros((3, 71), dtype=np.float32)
    reference[:, 2] = 0.8
    reference[:, 3] = 1.0
    reference[:, 7:36] = joints
    return LiveReferencePacket(
        controller_id, session_id, sequence, now, state, "pico", sequence + 1,
        now, now - 0.04, None if state == "stop" else reference,
    ).encode()


def build_lifecycle(gains, schema):
    clock = SimulatedClock()
    plant = FakeLifecyclePlant(gains.standing_joint_position)
    policy = LifecyclePolicy(schema)
    receiver = LiveReferenceReceiver("controller", policy.goal_frames)
    adapter = RobotAdapter(policy, gains, plant.snapshot, plant.set_target,
                           monotonic=clock, perf_counter=clock)
    lifecycle = ControlLifecycle(receiver, adapter, plant.snapshot, gains)
    return clock, plant, policy, receiver, adapter, lifecycle


@pytest.mark.parametrize("schema,dimension", [("paper93", 93), ("legacy99", 99)])
def test_sim_live_starts_policy_and_ready_follows_physics(simulation, schema, dimension):
    base = ControllerGains.load(simulation.mjcf)
    gains = replace(base, policy_blend_seconds=0.0)
    clock, plant, policy, receiver, adapter, lifecycle = build_lifecycle(gains, schema)
    lifecycle.simulation_direct_policy = True
    early = live_packet("controller", "early", gains.standing_joint_position)

    lifecycle.advance(early, wall_time=1000.0, monotonic_time=clock.time)
    assert policy.calls == 1
    assert adapter.history.shape == (3, dimension)
    assert receiver.session_count == 0
    assert not lifecycle.input_ready
    plant.step()
    lifecycle.complete_physics_tick()
    assert lifecycle.input_ready
    assert lifecycle.phase == PHASE_STANDING
    assert plant.physics_steps == 10

    for _ in range(4):
        lifecycle.advance(None, wall_time=1000.0, monotonic_time=clock.time)
        plant.step()
        lifecycle.complete_physics_tick()
    assert policy.calls == 5
    assert plant.physics_steps == 50


@pytest.mark.parametrize("schema", ["paper93", "legacy99"])
def test_live_sessions_preserve_physical_state_and_use_profile_ramps(simulation, schema):
    base = ControllerGains.load(simulation.mjcf)
    gains = replace(base, preparation_seconds=3.0, reentry_seconds=2.0,
                    policy_blend_seconds=0.0, maximum_start_position_error=0.35)
    clock, plant, policy, receiver, adapter, lifecycle = build_lifecycle(gains, schema)
    plant.position[:] = 0.0
    lifecycle.startup_started = lifecycle.standing_confirmed = lifecycle.input_ready = True
    adapter.prepare_standing(plant.snapshot())
    adapter.mode = "policy"
    adapter.last_target = plant.position.copy()

    before = (plant.position.copy(), plant.velocity.copy(), plant.time, plant.physics_steps)
    first = live_packet("controller", "first", gains.standing_joint_position)
    lifecycle.advance(first, wall_time=1000.0, monotonic_time=clock.time)
    assert adapter.ramp_seconds == pytest.approx(3.0)
    np.testing.assert_array_equal(plant.position, before[0])
    np.testing.assert_array_equal(plant.velocity, before[1])
    assert (plant.time, plant.physics_steps) == before[2:]
    plant.step()

    receiver.stop("session ended")
    hold_calls = policy.calls
    lifecycle.advance(None, wall_time=1000.1, monotonic_time=clock.time)
    plant.step()
    assert lifecycle.phase == PHASE_HOLD
    assert policy.calls == hold_calls + 1
    assert plant.physics_steps == 20

    at_limit = live_packet("controller", "second", np.full(29, 0.35), now=1001.0)
    lifecycle.advance(at_limit, wall_time=1001.0, monotonic_time=clock.time)
    assert lifecycle.rejection is None
    assert lifecycle.phase == PHASE_REENTRY
    assert adapter.ramp_seconds == pytest.approx(2.0)

    receiver.stop("session ended")
    over_limit = live_packet("controller", "third", np.full(29, 0.351), now=1002.0)
    lifecycle.advance(over_limit, wall_time=1002.0, monotonic_time=clock.time)
    assert lifecycle.rejection is not None
    assert receiver.state == "stopped"
    assert lifecycle.phase == PHASE_HOLD


def test_paused_live_driver_does_not_advance_lifecycle_or_physics(simulation):
    base = ControllerGains.load(simulation.mjcf)
    gains = replace(base, policy_blend_seconds=0.0)
    clock, plant, policy, receiver, adapter, lifecycle = build_lifecycle(gains, "paper93")
    lifecycle.startup_started = lifecycle.standing_confirmed = lifecycle.input_ready = True
    adapter.prepare_standing(plant.snapshot())
    adapter.mode = "policy"
    packet = live_packet("controller", "old", gains.standing_joint_position)
    lifecycle.advance(packet, wall_time=1000.0, monotonic_time=clock.time)
    plant.step()
    receiver.stop("viewer pause/resume requires a new Pico session")
    frozen = (clock.time, plant.time, plant.physics_steps, policy.calls,
              receiver.control_steps, adapter.ramp_fraction)

    # The receiver loop's paused branch invokes neither lifecycle.advance nor plant.step.
    for _ in range(5):
        pass
    assert (clock.time, plant.time, plant.physics_steps, policy.calls,
            receiver.control_steps, adapter.ramp_fraction) == frozen
    lifecycle.advance(packet, wall_time=1001.0, monotonic_time=clock.time)
    assert receiver.state == "stopped"  # closed old session cannot be resumed
    fresh = live_packet("controller", "new", gains.standing_joint_position, now=1001.0)
    lifecycle.advance(fresh, wall_time=1001.0, monotonic_time=clock.time)
    assert receiver.session_id == "new"


def test_live_grounding_uses_actual_foot_spheres_and_plane(simulation):
    import mujoco

    # The compact test MJCF nests all joints; align its synthetic right foot so
    # this test isolates the production grounding calculation.
    left = int(simulation.model.jnt_bodyid[simulation.model.joint("left_ankle_roll_joint").id])
    right = int(simulation.model.jnt_bodyid[simulation.model.joint("right_ankle_roll_joint").id])
    left_bottom = min(simulation.data.geom_xpos[i, 2] - simulation.model.geom_size[i, 0]
                      for i in range(simulation.model.ngeom)
                      if simulation.model.geom_bodyid[i] == left and simulation.model.geom_contype[i])
    right_geoms = [i for i in range(simulation.model.ngeom)
                   if simulation.model.geom_bodyid[i] == right and simulation.model.geom_contype[i]]
    right_bottom = min(simulation.data.geom_xpos[i, 2] - simulation.model.geom_size[i, 0]
                       for i in right_geoms)
    for geom_id in right_geoms:
        simulation.model.geom_pos[geom_id, 2] += left_bottom - right_bottom
    mujoco.mj_forward(simulation.model, simulation.data)
    expected = -min(simulation.data.geom_xpos[i, 2] - simulation.model.geom_size[i, 0]
                    for i in (*[j for j in range(simulation.model.ngeom)
                                if simulation.model.geom_bodyid[j] == left and simulation.model.geom_contype[j]],
                              *right_geoms))
    before = simulation.data.qpos.copy()
    result = ground_g1_feet(simulation, tolerance=0.061)
    assert result["root_z_correction"] == pytest.approx(expected)
    assert min(result["foot_bottom_z"]) == pytest.approx(0.0, abs=1e-6)
    root = simulation.mapping.root_qpos_address
    np.testing.assert_array_equal(simulation.data.qpos[:root + 2], before[:root + 2])
    assert simulation.data.qpos[root + 2] == pytest.approx(before[root + 2] + result["root_z_correction"])
    np.testing.assert_array_equal(simulation.data.qpos[root + 3:], before[root + 3:])
    assert simulation.data.time == 0.0
    assert simulation.data.ncon > 0
    ground = simulation.model.geom("supermimic_bridge_ground").id
    contact_bodies = {int(simulation.model.geom_bodyid[
        contact.geom2 if contact.geom1 == ground else contact.geom1])
        for contact in simulation.data.contact[:simulation.data.ncon]
        if ground in (contact.geom1, contact.geom2)}
    assert contact_bodies


def test_live_standing_plant_has_one_step_owner_and_never_teleports(simulation):
    gains = ControllerGains.load(simulation.mjcf)
    clock = SimulatedClock()
    plant = MujocoStandingPlant(simulation, gains, clock)
    qpos = simulation.data.qpos.copy()
    qvel = simulation.data.qvel.copy()
    plant.set_target(gains.standing_joint_position)
    plant.step()
    physical_root_height = float(simulation.data.xpos[simulation.mapping.root_body_id, 2])
    assert plant.physics_steps == simulation.substeps == 10
    assert plant.tick == 1 and clock.time == pytest.approx(0.02)
    assert plant.minimum_root_height == pytest.approx(physical_root_height)
    assert simulation.data.time == pytest.approx(0.02)
    assert np.isfinite(simulation.data.qpos).all()
    # A target update is logical state only; it cannot rewrite physical state/time.
    after_qpos, after_qvel, after_time = (simulation.data.qpos.copy(),
                                         simulation.data.qvel.copy(),
                                         simulation.data.time)
    plant.set_target(np.full(29, 0.1))
    np.testing.assert_array_equal(simulation.data.qpos, after_qpos)
    np.testing.assert_array_equal(simulation.data.qvel, after_qvel)
    assert simulation.data.time == after_time
    assert not np.array_equal(qpos, simulation.data.qpos) or not np.array_equal(qvel, simulation.data.qvel)


@pytest.mark.parametrize('mode', ['direct-policy', 'robot-startup'])
def test_standing_diagnostic_advances_physics_and_records_exact_inputs(simulation, mode):
    gains = ControllerGains.load(simulation.mjcf)
    gains = replace(gains, preparation_seconds=0.02, policy_blend_seconds=0.02)
    diagnostic = StandingDiagnostic(simulation, gains, mode, 0.04)
    report = diagnostic.run()
    assert report['phases']['standing']['ticks'] == 2
    assert report['phases']['standing']['physics_steps'] == 20
    assert report['total_inference_ticks'] >= 2
    assert report['discarded_inference_ticks'] == 0
    assert simulation.data.time == pytest.approx(report['simulation_seconds'])
    valid = [record for record in diagnostic.records if record['inference_valid']]
    assert len(valid) >= 2
    np.testing.assert_array_equal(valid[-1]['history'], simulation.policy.calls[-1][0])
    np.testing.assert_array_equal(valid[-1]['goal'], simulation.policy.calls[-1][1])
    assert report['success_evaluated'] is False


@pytest.mark.parametrize('mode,phase', [('direct-policy', 'standing'), ('robot-startup', 'blend')])
def test_standing_diagnostic_fails_fast_on_bad_policy(simulation, mode, phase):
    gains = replace(ControllerGains.load(simulation.mjcf),
                    preparation_seconds=0.02, policy_blend_seconds=0.02)
    simulation.policy.infer = lambda history, goal: (_ for _ in ()).throw(ValueError('nonfinite'))
    diagnostic = StandingDiagnostic(simulation, gains, mode, 0.04)
    with pytest.raises(RuntimeError, match=f'inference failed during {phase}'):
        diagnostic.run()
    assert diagnostic.tick <= 2


def test_startup_support_is_bounded_released_before_policy_and_recorded(simulation):
    import mujoco

    gains = replace(ControllerGains.load(simulation.mjcf),
                    preparation_seconds=0.02, policy_blend_seconds=0.02)
    support = RootSupport(linear_stiffness=1e6, linear_damping=1e6,
                          angular_stiffness=1e6, angular_damping=1e6,
                          maximum_force=7.0, maximum_torque=3.0)
    root = simulation.mapping.root_body_id
    simulation.data.qpos[:3] += [0.1, -0.1, 0.05]
    simulation.data.qvel[:6] = 10
    mujoco.mj_forward(simulation.model, simulation.data)
    diagnostic = StandingDiagnostic(simulation, gains, 'robot-startup', 0.04,
                                    root_support=support)
    report = diagnostic.run()

    assert report['support']['enabled']
    assert report['support']['release_time'] == pytest.approx(0.04)
    assert report['support']['maximum_applied_force'] <= 7.0 + 1e-12
    assert report['support']['maximum_applied_torque'] <= 3.0 + 1e-12
    assert report['support']['postrelease_wrench_always_zero']
    assert report['release_baseline']['time'] == report['support']['release_time']
    assert report['mujoco_version'] == mujoco.__version__
    policy_records = [record for record in diagnostic.records
                      if record['phase'] in ('blend', 'standing')]
    assert policy_records and not any(record['support_active'] for record in policy_records)
    assert all(np.count_nonzero(record['external_root_wrench']) == 0
               for record in policy_records)
    np.testing.assert_array_equal(simulation.data.xfrc_applied[root], np.zeros(6))


def test_direct_policy_has_no_support_or_release(simulation):
    gains = ControllerGains.load(simulation.mjcf)
    report = StandingDiagnostic(simulation, gains, 'direct-policy', 0.04).run()
    assert report['support']['enabled'] is False
    assert report['support']['release_time'] is None
    assert report['release_baseline'] is None
    assert report['phases']['standing']['ticks'] == 2
    assert report['phases']['standing']['maximum_root_linear_speed'] >= 0
    assert report['phases']['standing']['maximum_root_angular_speed'] >= 0


def test_standing_record_is_bounded_without_stopping_physics(simulation, tmp_path, monkeypatch):
    def unexpected_reset(*args, **kwargs):
        pytest.fail('Standing must not reset physics after initialization')

    monkeypatch.setattr(simulation, 'reset', unexpected_reset)
    gains = replace(ControllerGains.load(simulation.mjcf),
                    preparation_seconds=0.02, policy_blend_seconds=0.02)
    diagnostic = StandingDiagnostic(simulation, gains, 'robot-startup', 0.1, max_record_samples=2)
    report = diagnostic.run()
    assert report['record_samples'] == 2 and report['record_truncated']
    assert report['phases']['standing']['ticks'] == 5
    assert simulation.data.time == pytest.approx(report['total_control_ticks'] * 0.02)
    path = tmp_path / 'bounded.npz'
    diagnostic.save_record(path)
    with np.load(path, allow_pickle=False) as records:
        assert records['history'].shape == (2, simulation.policy.history_length, 99)
        assert records['external_root_wrench'].shape == (2, 6)
        assert records['support_active'].dtype == np.bool_
        assert len(records['time']) == 2
    with pytest.raises(FileExistsError):
        diagnostic.save_record(path)


@pytest.mark.parametrize('mode', ['direct-policy', 'robot-startup'])
def test_standing_cli_never_enters_transport_loop(simulation, tmp_path, monkeypatch, mode):
    import json
    from deployment.streaming import receiver
    from deployment.robot import lowcmd, lowstate

    def forbidden(*args, **kwargs):
        pytest.fail('Standing diagnostic must not initialize a transport or motor writer')

    monkeypatch.setattr(receiver, 'run_stream_simulation', forbidden)
    monkeypatch.setattr(receiver, 'connect_redis', forbidden)
    monkeypatch.setattr(lowstate.LowStateMonitor, '__init__', forbidden)
    monkeypatch.setattr(lowcmd.LowCommandWriter, '__init__', forbidden)
    monkeypatch.setattr(sim2sim, 'OnnxPolicy', lambda path, **kwargs: simulation.policy)
    profile = tmp_path / 'gains.json'
    profile.write_text(json.dumps({'preparation_seconds': 0.02, 'policy_blend_seconds': 0.02}))
    metrics, record = tmp_path / 'metrics.json', tmp_path / 'record.npz'
    assert sim2sim.main([
        '--policy', str(simulation.policy.path), '--mjcf', str(simulation.mjcf),
        '--stand-diagnostic', mode, '--headless', '--seconds', '0.04',
        '--gains-profile', str(profile), '--visual-hands', 'none',
        '--metrics', str(metrics), '--record', str(record),
    ]) == 0
    report = json.loads(metrics.read_text())
    assert report['mode'] == mode and report['phases']['standing']['ticks'] == 2
    with np.load(record, allow_pickle=False) as data:
        assert int(data['inference_valid'].sum()) == report['total_inference_ticks']


def test_stream_recording_constructs_schema_aware_recorder_before_network(simulation, tmp_path, monkeypatch):
    from deployment.streaming import receiver

    captured = {}

    class RecorderProbe:
        def __init__(self, policy):
            captured["policy"] = policy

    def stop_before_network(*args, **kwargs):
        raise RuntimeError("network disabled by regression test")

    monkeypatch.setattr(sim2sim, "TrajectoryRecorder", RecorderProbe)
    monkeypatch.setitem(__import__("sys").modules, "redis", SimpleNamespace(
        exceptions=SimpleNamespace(RedisError=RuntimeError)))
    monkeypatch.setattr(receiver, "connect_redis", stop_before_network)
    arguments = SimpleNamespace(
        stream_mode="csv", reference_timeout=1.0, record=tmp_path / "record.npz",
        redis_host="127.0.0.1", redis_port=6379, redis_db=0, channel="test",
    )
    with pytest.raises(RuntimeError, match="network disabled"):
        receiver.run_stream_simulation(simulation, arguments)
    assert captured["policy"] is simulation.policy


def test_empty_trajectory_recorder_preserves_paper93_contract(tmp_path):
    policy = SimpleNamespace(observation_schema="paper93", observation_dim=93)
    recorder = sim2sim.TrajectoryRecorder(policy)
    path = tmp_path / "empty.npz"
    recorder.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert data["observation_schema"].item() == "paper93"
        assert data["observation_dim"].item() == 93
        assert data["segment"].shape == (0,)


def test_standing_diagnostic_cli_rejects_unsupported_gui_and_pacing(simulation):
    with pytest.raises(SystemExit):
        sim2sim.main(['--policy', str(simulation.policy.path), '--stand-diagnostic', 'direct-policy',
                      '--seconds', '0.02'])
    with pytest.raises(SystemExit):
        sim2sim.main(['--policy', str(simulation.policy.path), '--stand-diagnostic', 'direct-policy',
                      '--seconds', '0.02', '--headless', '--no-realtime'])


@pytest.mark.parametrize('goal_width,output_name', [(74, 'action'), (146, 'wrong_action')])
def test_incompatible_onnx_contract_rejected(tmp_path, goal_width, output_name):
    import onnx
    from onnx import TensorProto, helper

    policy_path = tmp_path / 'wrong.onnx'
    graph = helper.make_graph(
        [helper.make_node('Constant', [], [output_name], value=helper.make_tensor(
            'constant_action', TensorProto.FLOAT, [1, 29], [0.0] * 29,
        ))], 'invalid_contract',
        [helper.make_tensor_value_info('obs_hist', TensorProto.FLOAT, [1, 3, 99]),
         helper.make_tensor_value_info('goal', TensorProto.FLOAT, [1, goal_width])],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, [1, 29])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    onnx.save(model, policy_path)
    with pytest.raises(ValueError):
        sim2sim.OnnxPolicy(policy_path)


def _write_policy_fixture(path, *, observation_dim=93, history=3, goal_frames=2,
                          batches=("batch", "batch", "batch"), metadata=None,
                          input_type=None, action_width=29, input_names=("obs_hist", "goal")):
    """Write a small executable ONNX policy with independently declared contracts."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    dtype = TensorProto.FLOAT if input_type is None else input_type
    obs_name, goal_name = input_names
    batch_value = helper.make_tensor("batch_index", TensorProto.INT64, [1], [0])
    width_value = helper.make_tensor("action_width", TensorProto.INT64, [1], [action_width])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])
    nodes = [
        helper.make_node("Shape", [goal_name], ["goal_shape"]),
        helper.make_node("Gather", ["goal_shape", "batch_index"], ["batch_size"], axis=0),
        helper.make_node("Concat", ["batch_size", "action_width"], ["action_shape"], axis=0),
        helper.make_node("ConstantOfShape", ["action_shape"], ["action"], value=zero),
    ]
    graph = helper.make_graph(
        nodes, "synthetic_policy",
        [helper.make_tensor_value_info(obs_name, dtype, [batches[0], history, observation_dim]),
         helper.make_tensor_value_info(goal_name, dtype, [batches[1], goal_frames * 73])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [batches[2], action_width])],
        initializer=[batch_value, width_value],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    if metadata is not None:
        entry = model.metadata_props.add()
        entry.key, entry.value = "supermimic", metadata if isinstance(metadata, str) else json.dumps(metadata)
    onnx.save(model, path)


def _paper_metadata(*, batch_axis="dynamic", **overrides):
    values = {
        "observation_schema": "paper93", "observation_dim": 93,
        "history_length": 3, "goal_frames": 2, "goal_dim": 146,
        "action_dim": 29, "control_dt": 0.02,
        "history_order": "oldest_to_newest", "export_dtype": "float32",
        "artifact_type": "standalone_supermimic_policy",
        "deployment_schema_v1_compatible": False, "batch_axis": batch_axis,
        "normalization": "embedded; feed unnormalized observations and goals",
    }
    values.update(overrides)
    return values


@pytest.mark.parametrize("batch,batch_axis", [(1, "fixed1"), ("batch", "dynamic")])
def test_paper93_accepts_fixed_or_matching_dynamic_batch(tmp_path, batch, batch_axis):
    path = tmp_path / f"paper-{batch_axis}.onnx"
    _write_policy_fixture(path, batches=(batch, batch, batch),
                          metadata=_paper_metadata(batch_axis=batch_axis))
    policy = sim2sim.OnnxPolicy(path, allowed_schemas=("paper93",))
    assert policy.dynamic_batch is (batch_axis == "dynamic")
    np.testing.assert_array_equal(
        policy.infer(np.zeros((3, 93), np.float32), np.zeros(146, np.float32)),
        np.zeros(29, np.float32),
    )


@pytest.mark.parametrize("metadata,error", [
    (None, "require explicit"),
    ("not-json", "valid JSON"),
    ([], "JSON object"),
    (_paper_metadata(history_length=7), "history_length conflicts"),
    (_paper_metadata(observation_schema="legacy99"), "observation_schema conflicts"),
    (_paper_metadata(batch_axis="fixed1"), "batch_axis conflicts"),
])
def test_paper93_rejects_missing_malformed_or_contradictory_metadata(tmp_path, metadata, error):
    path = tmp_path / "bad-metadata.onnx"
    _write_policy_fixture(path, metadata=metadata)
    with pytest.raises(ValueError, match=error):
        sim2sim.OnnxPolicy(path, allowed_schemas=("paper93",))


@pytest.mark.parametrize("kwargs,error", [
    ({"input_names": ("observation", "goal")}, "Expected ONNX inputs"),
    ({"observation_dim": 94}, "obs_hist must have shape"),
    ({"goal_frames": 0}, "goal must have shape"),
    ({"action_width": 28}, "action must have shape"),
    ({"batches": ("batch", "other", "batch")}, "batch axes"),
])
def test_graph_contract_rejects_wrong_names_shapes_and_batches(tmp_path, kwargs, error):
    path = tmp_path / "bad-graph.onnx"
    _write_policy_fixture(path, metadata=_paper_metadata(), **kwargs)
    with pytest.raises(ValueError, match=error):
        sim2sim.OnnxPolicy(path, allowed_schemas=("paper93",))


def test_graph_contract_rejects_non_float32_inputs(tmp_path):
    onnx = pytest.importorskip("onnx")
    path = tmp_path / "wrong-type.onnx"
    _write_policy_fixture(path, input_type=onnx.TensorProto.DOUBLE,
                          metadata=_paper_metadata())
    with pytest.raises(ValueError, match="float32"):
        sim2sim.OnnxPolicy(path, allowed_schemas=("paper93",))


def test_paper93_is_rejected_by_default_and_requires_explicit_allow(tmp_path):
    path = tmp_path / "paper.onnx"
    _write_policy_fixture(path, metadata=_paper_metadata())
    with pytest.raises(ValueError, match="not enabled"):
        sim2sim.OnnxPolicy(path)
    assert sim2sim.OnnxPolicy(path, allowed_schemas=("paper93",)).observation_dim == 93


def test_legacy_metadata_batch_axis_must_match_graph(tmp_path):
    path = tmp_path / "legacy.onnx"
    _write_policy_fixture(path, observation_dim=99, batches=(1, 1, 1),
                          metadata={"observation_schema": "legacy99", "batch_axis": "dynamic"})
    with pytest.raises(ValueError, match="batch_axis conflicts"):
        sim2sim.OnnxPolicy(path)
