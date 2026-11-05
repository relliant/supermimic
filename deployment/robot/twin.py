"""Read-only kinematic twin of the robot, rendered offscreen to a web page.

The twin subscribes to ``rt/lowstate`` and writes the measured joint angles and
IMU orientation straight into MuJoCo ``qpos``. It then calls ``mj_forward`` and
renders; it never calls ``mj_step``, never applies a force and never contacts
anything, so the picture cannot influence the robot.

Two translucent ghosts are drawn when their data exists: the Pico reference
(blue) and the commanded target received read-only on ``rt/lowcmd`` (orange).

Quantities that ``rt/lowstate`` cannot observe are labelled on the page: world XY
and height are fixed, and policy orientation comes from ``rt/lowstate.imu_state``
with the configured mounting rotation, not from a reconstructed secondary sensor.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import io
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from deployment.robot.gains import ControllerGains
from deployment.robot.lowstate import LowCommandObserver, LowCommandSubscriber, LowStateMonitor
from deployment.robot.safety import diagnose
from deployment.simulation.hand_visuals import VISUAL_HAND_CHOICES, resolve_cli_choice
from deployment.streaming.live import decode_live
from deployment.streaming.protocol import CONTROL_DT, packet_key, status_key

REFERENCE_ROW_DIM = 71


def nominal_reference(mjcf_parameters: dict, root_height: float) -> np.ndarray:
    """A standing row used only to seed the twin's initial model pose."""
    row = np.zeros((2, REFERENCE_ROW_DIM), dtype=np.float64)
    row[:, 2] = root_height
    row[:, 3] = 1.0
    row[:, 7:36] = np.asarray(mjcf_parameters["default_joint_position"], dtype=np.float64)
    return row


class KinematicTwin:
    """MuJoCo display model driven only by measured state."""

    def __init__(self, mjcf, *, root_height: float = 0.78,
                 width: int = 960, height: int = 540,
                 hand_visuals=None) -> None:
        import mujoco

        from deployment.common.contract import robot_parameters
        from deployment.simulation.dds_bridge import SimulationBundle, build_model

        parameters = robot_parameters(mjcf)
        self.joint_names = tuple(parameters["joint_names"])
        self.root_height = float(root_height)
        bundle_values = {key: np.asarray(value, dtype=np.float64)
                         for key, value in parameters.items() if key != "joint_names"}
        bundle = SimulationBundle(
            directory=None, joint_names=self.joint_names,
            reference=nominal_reference(parameters, self.root_height), **bundle_values,
        )
        self.model, self.data, self.mapping = build_model(
            mjcf, bundle, preserve_visual_only=True, hand_visuals=hand_visuals)
        # MuJoCo's default offscreen buffer is smaller than the web view.
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, width)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, height)
        self.model.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
        self.model.vis.headlight.diffuse[:] = [0.7, 0.7, 0.7]
        ground = self.model.geom("supermimic_bridge_ground").id
        self.model.geom_rgba[ground] = [0.65, 0.68, 0.72, 1]
        self.extra_poses: dict[str, object] = {}
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 3.5, 135, -15
        self.camera.lookat[:] = [0.0, 0.0, self.root_height * 0.7]
        self.options = mujoco.MjvOption()
        self.renderer = None
        self.width, self.height = width, height
        self.measured_updates = 0

    # -- rendering ---------------------------------------------------------
    def ensure_renderer(self):
        if self.renderer is None:
            import mujoco

            try:
                self.renderer = mujoco.Renderer(self.model, self.height, self.width)
            except Exception as error:  # noqa: BLE001 - report the GL setup precisely
                raise RuntimeError(
                    "Offscreen rendering is unavailable. On the Orin export "
                    "MUJOCO_GL=egl; otherwise run under xvfb-run with MUJOCO_GL=glfw, "
                    f"or use --no-render. Underlying error: {error}"
                ) from error
        return self.renderer

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    # -- state -------------------------------------------------------------
    def apply_measured(self, snapshot) -> None:
        """Write measured angles and IMU orientation, then forward kinematics only."""
        import mujoco

        root = self.mapping.root_qpos_address
        self.data.qpos[root:root + 3] = [0.0, 0.0, self.root_height]
        self.data.qpos[root + 3:root + 7] = snapshot.root_quaternion_wxyz
        self.data.qpos[self.mapping.qpos_addresses] = snapshot.joint_position
        self.data.qvel[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.measured_updates += 1

    def _pose_data(self, name: str):
        import mujoco

        if name not in self.extra_poses:
            self.extra_poses[name] = mujoco.MjData(self.model)
        return self.extra_poses[name]

    def apply_ghost(self, name: str, reference_row: np.ndarray | None,
                    *, anchor_xy: bool = True, yaw_offset_radians: float | None = None) -> bool:
        import mujoco

        if reference_row is None:
            self.extra_poses.pop(name, None)
            return False
        row = np.asarray(reference_row, dtype=np.float64)
        if row.shape != (REFERENCE_ROW_DIM,) or not np.isfinite(row).all():
            self.extra_poses.pop(name, None)
            return False
        data = self._pose_data(name)
        root = self.mapping.root_qpos_address
        quaternion = row[3:7].copy()
        if yaw_offset_radians:
            half = 0.5 * float(yaw_offset_radians)
            yaw = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
            lw, lx, ly, lz = yaw
            rw, rx, ry, rz = quaternion
            quaternion = np.array([
                lw * rw - lx * rx - ly * ry - lz * rz,
                lw * rx + lx * rw + ly * rz - lz * ry,
                lw * ry - lx * rz + ly * rw + lz * rx,
                lw * rz + lx * ry - ly * rx + lz * rw,
            ])
            quaternion /= np.linalg.norm(quaternion)
        data.qpos[root:root + 3] = row[:3]
        if anchor_xy:
            data.qpos[root:root + 2] = self.data.qpos[root:root + 2]
        data.qpos[root + 3:root + 7] = quaternion
        data.qpos[self.mapping.qpos_addresses] = row[7:36]
        data.qvel[:] = 0.0
        data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, data)
        return True

    def apply_pose_target(self, name: str, joint_position) -> bool:
        """Render a commanded target as a ghost without any contact or force."""
        import mujoco

        if joint_position is None:
            return False
        data = self._pose_data(name)
        root = self.mapping.root_qpos_address
        data.qpos[:] = self.data.qpos
        data.qpos[self.mapping.qpos_addresses] = np.asarray(joint_position, dtype=np.float64)
        data.qvel[:] = 0.0
        data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, data)
        return True

    def add_ghost(self, scene, options, name: str, rgba) -> None:
        import mujoco

        if name not in self.extra_poses:
            return
        starting_index = scene.ngeom
        mujoco.mjv_addGeoms(self.model, self.extra_poses[name], options, mujoco.MjvPerturb(),
                            mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
        for geometry in scene.geoms[starting_index:scene.ngeom]:
            geometry.rgba[:] = rgba
            geometry.matid = -1
            geometry.transparent = True

    def render(self, *, show_ghosts: bool) -> np.ndarray:
        renderer = self.ensure_renderer()
        renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)
        if show_ghosts:
            self.add_ghost(renderer.scene, self.options, "reference", [0.3, 0.65, 1.0, 0.30])
            self.add_ghost(renderer.scene, self.options, "command", [1.0, 0.6, 0.15, 0.30])
        return renderer.render()


@dataclass
class ReferencePreview:
    """Newest buffered pose, not the controller's delayed playback cursor.

    Freshness here means observed source progression on the twin's monotonic
    clock, not absolute acquisition age across unsynchronised machines.
    """

    row: np.ndarray | None = None
    received_at: float | None = None
    source_time: float | None = None
    name: str = "waiting"
    session_id: str | None = None
    controller_id: str | None = None
    sequence: int = -1
    packet_state: str | None = None
    source_sequence: int | None = None
    reference_time: float | None = None
    preview_state: str = "waiting"
    progress_timeout: float = 1.0
    messages: int = 0
    duplicates: int = 0
    invalid: int = 0
    last_error: str = ""

    def age_seconds(self, *, now: float | None = None) -> float | None:
        current_time = time.monotonic() if now is None else now
        return None if self.received_at is None else current_time - self.received_at

    def ingest(self, payload: bytes | None, *, now: float | None = None) -> None:
        current_time = time.monotonic() if now is None else now
        age = self.age_seconds(now=current_time)
        if self.row is not None and age is not None and age > self.progress_timeout:
            self.row = None
            self.preview_state = "stale"
        if payload is None:
            self.row = None
            self.preview_state = "waiting" if self.session_id is None else "unavailable"
            return
        try:
            packet = decode_live(payload, 1)
        except (ValueError, TypeError) as error:
            self.invalid += 1
            self.last_error = str(error)
            self.row = None
            self.preview_state = "invalid"
            return
        same_session = (packet.controller_id == self.controller_id
                        and packet.session_id == self.session_id)
        if same_session and (packet.sequence <= self.sequence or self.packet_state == "stop"):
            self.duplicates += 1
            return
        self.controller_id = packet.controller_id
        self.session_id = packet.session_id
        self.sequence = packet.sequence
        self.packet_state = packet.state
        self.messages += 1
        if packet.reference is None:
            self.row = None
            self.preview_state = "stopped"
            return
        if same_session and self.source_sequence is not None and (
                packet.source_sequence <= self.source_sequence or packet.source_time <= self.source_time):
            self.row = None
            self.preview_state = "stale"
            self.last_error = "Reference packet advanced without body source progression"
            return
        # Chunks retain overlapping history; their first row may stay unchanged.
        self.row = np.asarray(packet.reference[-1], dtype=np.float64).copy()
        self.reference_time = packet.reference_time + (len(packet.reference) - 1) * CONTROL_DT
        self.received_at = current_time
        self.source_time = packet.source_time
        self.source_sequence = packet.source_sequence
        self.name = packet.name
        self.preview_state = "live"
        self.last_error = ""


class FrameSlot:
    """Latest encoded frame, published under a condition variable."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._frame: bytes | None = None
        self._sequence = 0
        self._closed = False

    def publish(self, frame: bytes) -> None:
        with self._condition:
            self._frame = frame
            self._sequence += 1
            self._condition.notify_all()

    def wait(self, last_sequence: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        with self._condition:
            self._condition.wait_for(
                lambda: self._sequence != last_sequence or self._closed, timeout=timeout,
            )
            return self._sequence, self._frame

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def has_frame(self) -> bool:
        with self._condition:
            return self._frame is not None


class TwinStore:
    """Thread-safe JSON status assembled by the twin loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._payload = b"{}"

    def set(self, status: dict) -> None:
        payload = json.dumps(status, allow_nan=False, separators=(",", ":")).encode()
        with self._lock:
            self._payload = payload

    def get(self) -> bytes:
        with self._lock:
            return self._payload


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>G1 twin</title>
<style>
 body{font-family:ui-monospace,Menlo,monospace;margin:0;background:#14181d;color:#dfe6ee}
 header{padding:10px 14px;background:#1c232b;border-bottom:1px solid #2b3540}
 h1{font-size:15px;margin:0 0 4px}
 .banner{padding:6px 14px;background:#3a2b12;color:#ffd28a;font-size:12px}
 main{display:flex;flex-wrap:wrap;gap:14px;padding:14px}
 .panel{flex:1 1 420px;min-width:360px}
 img{width:100%;border:1px solid #2b3540;border-radius:4px;background:#000}
 table{border-collapse:collapse;font-size:11px;width:100%}
 th,td{padding:2px 5px;text-align:right;border-bottom:1px solid #232c35}
 th{color:#8fa3b8;font-weight:500}
 td.name{text-align:left}
 .bad{color:#ff7b72}.warn{color:#ffd28a}.ok{color:#7ee787}
 dl{display:grid;grid-template-columns:auto 1fr;gap:1px 10px;font-size:12px;margin:0}
 dt{color:#8fa3b8}
</style></head>
<body>
<header><h1>G1 read-only twin</h1>
<div id="phase">waiting for data</div></header>
<div class="banner">Solid body = measured. Blue ghost = newest buffered Pico pose
(not the controller playback cursor); hidden when stopped, missing or stalled.
Orange ghost = commanded target. World XY and height are NOT measured; policy orientation
comes from rt/lowstate.imu_state with the configured mounting rotation.</div>
<main>
 <div class="panel"><img id="view" src="/stream.mjpg" alt="twin view"></div>
 <div class="panel">
  <h1>State</h1><dl id="state"></dl>
  <h1 style="margin-top:12px">Joints (rad)</h1>
  <table><thead><tr><th class="name">joint</th><th>measured</th><th>ref</th>
  <th>cmd</th><th>dq</th><th>track</th></tr></thead><tbody id="joints"></tbody></table>
 </div>
</main>
<script>
const fmt=(v,n=3)=>v===null||v===undefined?"--":Number(v).toFixed(n);
function cls(v,limit,bad){ if(v===null||v===undefined) return ""; return (bad? v>limit : v>=limit)?"bad":(v>0.8*limit?"warn":"ok"); }
async function tick(){
  let s;
  try{ s=await (await fetch('/status.json',{cache:'no-store'})).json(); }catch(e){ return; }
  const d=s.diagnostics||{};
  document.getElementById('phase').textContent =
    `phase=${s.phase} reference=${s.reference.state} addr=${s.address} `
    +`preview=${s.reference.preview_state} `
    +`state_age=${fmt(s.state_age_seconds)}s crc_fail=${s.counters.crc_failures} `
    +`tilt=${fmt(d.tilt_error_radians)}/${fmt(d.tilt_limit_radians,2)} `
    +`inference=${fmt(d.inference_seconds)}s discarded=${d.discarded_ticks}`;
  const rows=[
    ['HOLD for', fmt(s.hold_seconds,1)+' s'],
    ['preview progress age', fmt(s.reference.age_seconds)+' s'],
    ['preview selection', s.reference.selection||'--'],
    ['preview error', s.reference.last_error||'none'],
    ['reference delay', fmt(s.reference.controller_delay)+' s'],
    ['clock offset', fmt(s.reference.clock_offset)+' s'],
    ['render fps', fmt(s.render_fps,1)],
    ['state rate', fmt(s.state_rate_hz,1)+' Hz'],
    ['max position exceed', fmt(d.maximum_position_exceeded)+' rad'],
    ['max torque ratio', fmt(d.maximum_torque_ratio,2)],
    ['max velocity ratio', fmt(d.maximum_velocity_ratio,2)],
    ['max temperature', fmt(d.maximum_temperature,1)+' C'],
    ['motorstate faults', (d.motorstate_fault_joints||[]).join(',')||'none'],
  ];
  document.getElementById('state').innerHTML =
    rows.map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join('');
  const names=s.joint_names||[], m=s.joints||{};
  document.getElementById('joints').innerHTML = names.map((n,i)=>{
    const q=m.measured?m.measured[i]:null, r=m.reference?m.reference[i]:null,
          c=m.commanded?m.commanded[i]:null, dq=m.velocity?m.velocity[i]:null,
          t=m.tracking?m.tracking[i]:null;
    return `<tr><td class="name">${n}</td><td>${fmt(q)}</td><td>${fmt(r)}</td>`
      +`<td>${fmt(c)}</td><td>${fmt(dq,2)}</td>`
      +`<td class="${cls(Math.abs(t),0.3,false)}">${fmt(t)}</td></tr>`;
  }).join('');
}
tick(); setInterval(tick, 250);
</script></body></html>
"""


def _make_handler(store: TwinStore, frames: FrameSlot):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # keep the console readable
            pass

        def do_GET(self) -> None:  # noqa: N802 - stdout/err shape required by http.server
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", PAGE.encode())
            elif path == "/status.json":
                self._send(200, "application/json", store.get())
            elif path == "/stream.mjpg":
                self._stream()
            else:
                # Read-only device: no control routes exist at all.
                self._send(404, "text/plain; charset=utf-8", b"not found\n")

        def _send(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _stream(self) -> None:
            if not frames.has_frame:
                self._send(503, "text/plain; charset=utf-8",
                           b"no frame yet (rendering disabled or no data)\n")
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            sequence = -1
            try:
                while True:
                    sequence, frame = frames.wait(sequence)
                    if frame is None:
                        return
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler


def start_http_server(store: TwinStore, frames: FrameSlot, *, host: str, port: int):
    server = ThreadingHTTPServer((host, port), _make_handler(store, frames))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, name="twin-http", daemon=True)
    thread.start()
    return server


def encode_jpeg(image: np.ndarray, quality: int = 80) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


class RateMeter:
    """Sliding-window event rate, used only for the status page."""

    def __init__(self, window: float = 2.0) -> None:
        self.window = window
        self.events: deque[float] = deque()

    def mark(self, now: float) -> None:
        self.events.append(now)
        while self.events and now - self.events[0] > self.window:
            self.events.popleft()

    def rate(self, now: float) -> float:
        while self.events and now - self.events[0] > self.window:
            self.events.popleft()
        if len(self.events) < 2:
            return 0.0
        span = self.events[-1] - self.events[0]
        return 0.0 if span <= 0 else (len(self.events) - 1) / span


class TwinRunner:
    """Single-threaded MuJoCo loop plus DDS readers and an HTTP status server."""

    def __init__(self, *, monitor: LowStateMonitor, gains: ControllerGains,
                 twin: KinematicTwin, reference: ReferencePreview, client,
                 channel: str, command_observer: LowCommandObserver | None = None,
                 reference_channel: str | None = None,
                 render_fps: float = 15.0, show_commands: bool = True,
                 anchor_ghost_xy: bool = True, period: float = 0.01,
                 metrics_path=None, seconds: float | None = None,
                 monotonic=time.monotonic) -> None:
        self.monitor = monitor
        self.gains = gains
        self.twin = twin
        self.reference = reference
        self.client = client
        self.channel = channel
        self.reference_channel = reference_channel or channel
        self.command_observer = command_observer
        self.render_fps = render_fps
        self.show_commands = show_commands
        self.anchor_ghost_xy = anchor_ghost_xy
        self.period = period
        self.metrics_path = metrics_path
        self.seconds = seconds
        self._monotonic = monotonic
        self.frames = FrameSlot()
        self.store = TwinStore()
        self.state_rate = RateMeter()
        self.render_rate = RateMeter()
        self.hold_since: float | None = None
        self.stop_requested = False
        self.last_metrics = None
        self._http = None
        self.last_render = 0.0
        self.last_status = 0.0
        self.started_at = monotonic()
        self.last_snapshot_index = -1
        self.controller_status: dict = {}
        self.received_total = 0
        self.render_enabled = True
        self._closed = False

    # -- helpers -----------------------------------------------------------
    def remaining_hold(self, phase: str | None) -> float:
        now = self._monotonic()
        if phase == "HOLD":
            if self.hold_since is None:
                self.hold_since = now
            return now - self.hold_since
        self.hold_since = None
        return 0.0

    def read_controller_status(self) -> dict:
        try:
            payload = self.client.get(status_key(self.channel))
        except Exception:  # noqa: BLE001 - the twin must survive a Redis hiccup
            return {}
        if payload is None:
            return {}
        try:
            status = json.loads(payload)
        except (ValueError, UnicodeError):
            return {}
        return status if isinstance(status, dict) else {}

    def read_reference(self) -> None:
        try:
            payload = self.client.get(packet_key(self.reference_channel))
        except Exception:  # noqa: BLE001
            payload = None
        self.reference.ingest(payload, now=self._monotonic())

    def alignment_offset(self) -> float | None:
        adapter = self.controller_status.get("adapter") or {}
        value = adapter.get("alignment_offset_radians")
        return None if value is None else float(value)

    # -- status ------------------------------------------------------------
    def build_status(self, snapshot) -> dict:
        status = self.controller_status
        phase = status.get("phase") or "NO CONTROLLER"
        reference_row = self.reference.row
        commanded = None if self.command_observer is None else self.command_observer.position_copy()
        diagnostics = None
        if snapshot is not None:
            diagnostics = diagnose(
                joint_position=snapshot.joint_position,
                joint_velocity=snapshot.joint_velocity,
                temperature=snapshot.temperature,
                motorstate=snapshot.motorstate,
                gains=self.gains,
                target_position=commanded,
                root_quaternion_wxyz=snapshot.root_quaternion_wxyz,
                reference_quaternion_wxyz=(None if reference_row is None
                                           else reference_row[3:7]),
                state_age_seconds=snapshot.age_seconds(now=self._monotonic()),
                inference_seconds=(status.get("adapter") or {}).get("inference_seconds"),
                discarded_ticks=int((status.get("adapter") or {}).get("discarded_ticks") or 0),
            )
        joints = {
            "measured": None if snapshot is None else snapshot.joint_position.tolist(),
            "velocity": None if snapshot is None else snapshot.joint_velocity.tolist(),
            "reference": None if reference_row is None else reference_row[7:36].tolist(),
            "commanded": None if commanded is None else np.asarray(commanded).tolist(),
            "tracking": None if diagnostics is None else diagnostics.tracking_error.tolist(),
        }
        now = self._monotonic()
        return {
            "schema": "supermimic.twin",
            "phase": phase,
            "controller": {
                "mode": status.get("control_mode"),
                "state": status.get("state"),
                "control_frequency_hz": status.get("control_frequency_hz"),
                "rejected_reentry": status.get("rejected_reentry"),
            },
            "address": f"{self.twin.width}x{self.twin.height}",
            "joint_names": list(self.twin.joint_names),
            "joints": joints,
            "diagnostics": None if diagnostics is None else diagnostics.to_dict(),
            "counters": self.monitor.counters(),
            "state_age_seconds": (None if snapshot is None
                                  else snapshot.age_seconds(now=now)),
            "state_rate_hz": self.state_rate.rate(now),
            "render_fps": self.render_rate.rate(now),
            "hold_seconds": self.remaining_hold(phase),
            "reference": {
                "state": status.get("state") or "unknown",
                "name": self.reference.name,
                "age_seconds": self.reference.age_seconds(now=now),
                "preview_state": self.reference.preview_state,
                "selection": "newest_buffered_pose",
                "reference_time": self.reference.reference_time,
                "source_time": self.reference.source_time,
                "progress_timeout_seconds": self.reference.progress_timeout,
                "duplicates": self.reference.duplicates,
                "controller_delay": status.get("reference_delay_seconds"),
                "clock_offset": status.get("clock_offset_seconds"),
                "messages": self.reference.messages,
                "invalid": self.reference.invalid,
                "last_error": self.reference.last_error,
                "yaw_alignment_source": ("controller" if self.alignment_offset() is not None
                                         else "none"),
            },
            "command": (None if self.command_observer is None
                        else self.command_observer.to_dict()),
            "imu_convention": {
                "frame": self.gains.imu_frame,
                "note": ("Torso IMU used directly as the policy base; "
                         "world XY and height are not measured."),
            },
            "gains": self.gains.describe(),
        }

    # -- loop --------------------------------------------------------------
    def step(self) -> None:
        now = self._monotonic()
        self.read_reference()
        self.controller_status = self.read_controller_status()
        snapshot = self.monitor.snapshot()
        if snapshot is not None and snapshot.accepted_index != self.last_snapshot_index:
            self.last_snapshot_index = snapshot.accepted_index
            self.twin.apply_measured(snapshot)
            self.state_rate.mark(now)
            self.received_total += 1
        if snapshot is not None:
            self.twin.apply_ghost(
                "reference", self.reference.row, anchor_xy=self.anchor_ghost_xy,
                yaw_offset_radians=self.alignment_offset(),
            )
            if self.show_commands and self.command_observer is not None:
                self.twin.apply_pose_target("command", self.command_observer.position_copy())
        if self.render_enabled:
            if now - self.last_render >= 1.0 / max(1e-3, self.render_fps):
                self.last_render = now
                try:
                    image = self.twin.render(show_ghosts=True)
                    self.frames.publish(encode_jpeg(image))
                    self.render_rate.mark(now)
                except RuntimeError as error:
                    print(f"render disabled: {error}", flush=True)
                    self.render_enabled = False
        if now - self.last_status >= 0.1:
            self.last_status = now
            self.store.set(self.build_status(snapshot))

    def run(self, *, http_host: str, http_port: int) -> int:
        self._http = start_http_server(self.store, self.frames, host=http_host, port=http_port)
        print(f"Twin HTTP listening on http://{http_host}:{http_port}/", flush=True)
        print("Read-only: no command publisher and no motion-switcher in this process.",
              flush=True)
        deadline = self._monotonic()
        try:
            while not self.stop_requested:
                self.step()
                if self.seconds is not None and self._monotonic() - self.started_at >= self.seconds:
                    break
                deadline += self.period
                sleep_for = deadline - self._monotonic()
                if sleep_for > 0:
                    time.sleep(sleep_for)
                else:
                    deadline = self._monotonic()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()
        return 0

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.frames.close()
        if self._http is not None:
            self._http.shutdown()
            self._http.server_close()
            self._http = None
        self.twin.close()
        if self.metrics_path is not None:
            snapshot = self.monitor.snapshot()
            self.last_metrics = self.build_status(snapshot)
            with open(self.metrics_path, "x", encoding="utf-8") as stream:
                json.dump(self.last_metrics, stream, indent=2, allow_nan=False)
            print(f"Metrics written to {self.metrics_path}", flush=True)


def require_assets(mjcf) -> None:
    if not os.path.exists(mjcf):
        raise FileNotFoundError(f"MJCF not found: {mjcf}")


# -- command line ----------------------------------------------------------

DEFAULT_MJCF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "g1_description", "g1_29dof.xml",
)


def _positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", help="Explicit robot network interface, e.g. eth1")
    parser.add_argument("--domain", type=int, help="Verified DDS domain")
    parser.add_argument("--mjcf", default=DEFAULT_MJCF)
    parser.add_argument("--gains", help="JSON gains/diagnostic-threshold profile")
    parser.add_argument("--policy", help="ONNX policy; only inspected by --check")
    parser.add_argument("--channel", default="supermimic:pico",
                        help="Redis channel carrying the controller status")
    parser.add_argument("--reference-channel", help="Redis channel carrying reference packets")
    parser.add_argument("--redis-host", default="127.0.0.1")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--redis-db", type=int, default=0)
    parser.add_argument("--allow-remote-redis", action="store_true")
    parser.add_argument("--http-host", default="0.0.0.0")
    parser.add_argument("--http-port", type=int, default=8080)
    parser.add_argument("--render-fps", type=_positive, default=15.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--root-height", type=_positive, default=0.78,
                        help="Fixed display height; rt/lowstate does not measure it")
    parser.add_argument("--no-render", action="store_true",
                        help="Serve tables and JSON only (no OpenGL context)")
    parser.add_argument("--show-command", action="store_true",
                        help="Also subscribe to rt/lowcmd read-only and draw the target ghost")
    parser.add_argument("--visual-hands", choices=list(VISUAL_HAND_CHOICES), default="revo2",
                        help="Hand geometry to draw: the Revo2 hands (visual only, physics "
                             "unchanged) or none for the stock rubber hands")
    parser.add_argument("--global-reference", action="store_true",
                        help="Do not anchor the reference ghost to the measured XY")
    parser.add_argument("--seconds", type=_positive)
    parser.add_argument("--metrics")
    parser.add_argument("--check", action="store_true",
                        help="Offline readiness report; opens no DDS and no Redis")
    parser.add_argument("--check-no-render", action="store_true",
                        help="With --check, skip the offscreen render probe")
    arguments = parser.parse_args(argv)

    if arguments.check:
        # Read-only self test: no DDS participant, no Redis client, no publisher.
        from deployment.robot.preflight import format_report, run_preflight

        checks = run_preflight(mjcf=arguments.mjcf, policy=arguments.policy,
                               gains=arguments.gains,
                               render=not arguments.check_no_render,
                               width=arguments.width, height=arguments.height)
        print(format_report(checks), flush=True)
        return 0 if all(check.status != "fail" for check in checks) else 1
    if not arguments.interface or arguments.domain is None:
        parser.error("--interface and --domain are required unless --check is used")
    if arguments.metrics is not None:
        if os.path.lexists(arguments.metrics) or not os.path.isdir(os.path.dirname(
                os.path.abspath(arguments.metrics))):
            parser.error("--metrics must not exist and its parent must exist")
    if os.environ.get("CYCLONEDDS_URI"):
        parser.error("Unset CYCLONEDDS_URI; explicit interface/domain binding must not be overridden")

    monitor = None
    command_subscriber = None
    client = None
    runner = None
    try:
        from deployment.robot.lowstate import crc_backend
        from deployment.streaming.protocol import connect_redis

        require_assets(arguments.mjcf)
        gains = ControllerGains.load(arguments.mjcf, arguments.gains)
        hand_visuals = resolve_cli_choice(arguments.visual_hands)
        twin = KinematicTwin(arguments.mjcf, root_height=arguments.root_height,
                             width=arguments.width, height=arguments.height,
                             hand_visuals=hand_visuals)
        monitor = LowStateMonitor(
            sensor_to_policy_base_wxyz=gains.sensor_to_policy_base_wxyz,
        )
        monitor.attach(arguments.domain, arguments.interface)
        observer = None
        if arguments.show_command:
            observer = LowCommandObserver()
            command_subscriber = LowCommandSubscriber(observer)
            command_subscriber.attach()
        client = connect_redis(arguments.redis_host, arguments.redis_port,
                               arguments.redis_db,
                               allow_remote=arguments.allow_remote_redis)
        runner = TwinRunner(
            monitor=monitor, gains=gains, twin=twin, reference=ReferencePreview(),
            client=client, channel=arguments.channel,
            reference_channel=arguments.reference_channel,
            command_observer=observer,
            render_fps=arguments.render_fps, show_commands=arguments.show_command,
            anchor_ghost_xy=not arguments.global_reference,
            metrics_path=arguments.metrics, seconds=arguments.seconds,
        )
        if arguments.no_render:
            runner.render_enabled = False
        print(f"CRC backend: {crc_backend()}", flush=True)
        print(f"IMU convention: {gains.imu_frame}; shown directly as the policy base", flush=True)
        runner.run(http_host=arguments.http_host, http_port=arguments.http_port)
        if runner.received_total == 0:
            print("NO DATA: no CRC-valid rt/lowstate message was received", flush=True)
            return 3
        return 0
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f"twin failed: {error}", flush=True)
        return 1
    finally:
        if runner is not None:
            runner.shutdown()
        if command_subscriber is not None:
            command_subscriber.close()
        if monitor is not None:
            monitor.close()
        if client is not None:
            client.close()
