# G1 Orin twin and real-robot teleoperation

Two programs run on the robot's onboard computer, `$HOME/lsy/supermimic`:

| Program | Role | Publishes `rt/lowcmd`? |
| --- | --- | --- |
| `deployment.twin` | Read-only MuJoCo twin, rendered offscreen to a web page | Never |
| `deployment.teleop_g1` | Live Pico reference -> ONNX policy -> `rt/lowcmd` | Only in `--mode teleop` |
| `deployment.domain_probe` | Read-only DDS domain discovery | Never |

Both processes are independent: separate DDS subscribers, separate Redis clients,
no shared memory. The twin renders at 15 FPS on its own thread while the control
loop keeps its 20 ms budget.

Target hardware: G1 EDU 29DoF; Orin NX 16GB (aarch64), L4T R35.3.1, Ubuntu 20.04.6.
Network: robot LAN `eth1 192.168.123.164/24`, management LAN `wlan0 192.168.103.74/24`.

## 1. Onboard environment

Ubuntu 20.04 ships Python 3.8, which cannot install current MuJoCo or ONNX Runtime
aarch64 wheels, so install Python 3.10 and create an isolated venv. Nothing is
shared with the operator PC except the `.onnx` file and the reference protocol.

```bash
python3.10 -m venv "$HOME/lsy/supermimic/.venv"
"$HOME/lsy/supermimic/.venv/bin/pip" install --upgrade pip
"$HOME/lsy/supermimic/.venv/bin/pip" install \
  numpy "mujoco>=3.2" onnxruntime torch redis Pillow
```

`torch` is required only because the shared 99D observation and goal builders in
`deployment/common/contract.py` and `supermimic/rotations.py` are torch
implementations. MuJoCo 3.2 or newer is required by `MjSpec` in the model builder.

Then install the DDS stack **from source on the board**:

```bash
"$HOME/lsy/supermimic/.venv/bin/pip" install "cyclonedds==0.10.2"
cd /path/to/unitree_sdk2py && "$HOME/lsy/supermimic/.venv/bin/pip" install .
```

Copy `deployment/sdk2py` from the development machine as the source tree if the
robot-side checkout is unavailable. Do not copy an x86_64 build.

Record into the acceptance note:

```bash
python -V; pip freeze | sort; gcc --version | head -1; cmake --version | head -1
python -c "import deployment.robot.lowstate as m; print(m.crc_backend())"
```

`crc_backend()` must print `unitree_sdk2py`. The pure-Python fallback is correct
but far too slow for the 500 Hz writer; the controller prints a warning if it is
active in `--mode teleop`.

## 2. Deploy the code

From the development machine, at a fixed commit:

```bash
rsync -av --delete \
  deployment supermimic/rotations.py data/g1_description \
  checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  orin:$HOME/lsy/supermimic/
```

That is the whole runtime payload: the `deployment` package, the single training
module the contract imports, the MJCF with meshes (26 MB), and the ONNX policy
(35 MB). Do not copy the repository or per-experiment directory copies; record
the commit hash in the acceptance note instead.

## 3. Redis on the board

```bash
redis-server --bind 0.0.0.0 --port 6379 --protected-mode no --save "" --appendonly no
```

The operator PC reaches it directly:

```bash
redis-cli -h 192.168.103.74 -p 6379 ping
```

This port has **no authentication** and is reachable from the management LAN. The
producer requires the explicit `--allow-remote-redis` flag, so no existing command
reaches a remote Redis by accident. Keep the exposure limited to that interface.

## 4. Cross-host time (no clock synchronisation required)

The producer and the controller do not share a wall clock, and none is assumed.

- **Reference freshness.** `LiveReferenceReceiver` anchors on the first packet of
  a session: `offset = local_time - packet.sent_at`. Every later freshness verdict
  compares `local_time - offset` with the packet's own timestamps, which is the
  transport delay relative to that first packet. The two machines' clock
  difference cancels exactly, and a stalled producer still shows up as a growing
  age.
- **Controller heartbeat.** `LivePublisher.read_status` only requires the
  controller's `updated_at` to *advance* while local monotonic time moves. The
  absolute value is never compared.

The offset is reported as `clock_offset_seconds` in the Redis status and on the
twin page. It is re-anchored once per session, never per packet (a per-packet
anchor would make a frozen source look fresh forever). Because the offset is
anchored per session, a session whose timestamps jump implausibly (a clock step,
or a leftover packet from a dead producer) is refused instead of adopted.

## 5. Determine the DDS domain

The stock controller's domain is not exposed by any SDK API. Probe it:

```bash
cd "$HOME/lsy/supermimic"
.venv/bin/python -m deployment.domain_probe --interface eth1 --domains 0-32
```

Each candidate runs in its own child process, because `ChannelFactory` caches its
participant: a second `ChannelFactoryInitialize` in the same process silently
keeps the first domain and would make every later candidate a false positive. A
hit needs a plausible stream rate, zero CRC failures and a strictly increasing
tick counter.

Cross-check passively while the robot is powered and the stock controller runs:

```bash
sudo tcpdump -i eth1 -n -c 50 'udp and net 239.255.0.0/24'
```

CycloneDDS uses multicast group `239.255.0.(domain+1)` and discovery port
`7400 + 250*domain`. A unicast-only configuration will not appear here; fall back
to the active probe, or read the vendor controller's own configuration.

Confirm the winner with a 30 s twin run (CRC failure count stays at zero,
`tick` increases, `mode_machine` is stable), then use the same value for the twin
and the controller. `CYCLONEDDS_URI` must be unset in both processes; they refuse
to start otherwise.

## 6. Read-only twin

```bash
cd "$HOME/lsy/supermimic"
export MUJOCO_GL=egl
.venv/bin/python -m deployment.twin \
  --interface eth1 --domain YOUR_VERIFIED_DOMAIN \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --show-command --channel supermimic:pico \
  --redis-host 127.0.0.1 --redis-port 6379 \
  --http-host 0.0.0.0 --http-port 8080 --render-fps 15
```

Open `http://192.168.103.74:8080/`. If EGL is unavailable the twin prints a precise
error; run it under `xvfb-run -a -s "-screen 0 1280x720x24" env MUJOCO_GL=glfw`, or
use `--no-render` for tables and JSON only.

What the page shows:

- **Solid body**: measured joint angles and IMU orientation. MuJoCo only runs
  `mj_forward`; `mj_step` is never called, `qvel` and `qfrc_applied` stay zero, so
  the picture cannot influence the robot.
- **Blue ghost**: the Pico reference's first window row, XY anchored to the
  measured body, rotated by the controller's fixed yaw offset when it is
  available (`reference.yaw_alignment_source`).
- **Orange ghost**: the target read back from `rt/lowcmd` (a subscription, never a
  publisher).
- **Joint table**: measured / reference / commanded / velocity / tracking error.
- **Diagnostics**: position exceedance, predicted-PD torque ratio, velocity ratio,
  motor temperature, `motorstate`, reference-relative tilt, state age, inference
  time, discarded ticks, HOLD duration, CRC failures, tick anomalies.

Quantities `rt/lowstate` cannot observe are labelled: world XY and height are
fixed (`--root-height`, default 0.78 m), and the IMU is the **torso** IMU used
directly as the policy base (`torso_as_pelvis`), not a reconstructed pelvis.

There are **no control routes** on this server. Unknown paths return 404.

`--no-render` keeps the joint tables and JSON working when no GL context exists.
`--seconds N` bounds a run; `--metrics FILE` writes the final status as JSON. A run
that receives no CRC-valid state exits with code 3 and prints `NO DATA` instead of
showing initialised zeros as if they were measurements.

## 7. Operator PC: Pico reference producer

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" \
  --human-height <measured height in metres> --channel supermimic:pico \
  --redis-host 192.168.103.74 --redis-port 6379 --allow-remote-redis \
  --run
```

SDK timestamp validation stays on; do not use `--ignore-sdk-timestamps` against a
real robot. Right controller **A** arms/pauses, left **X** exits. The twin's ghost
should follow the operator's motion.

## 8. Controller: shadow first, then teleoperation

### Shadow (default, publishes nothing)

```bash
cd "$HOME/lsy/supermimic"
.venv/bin/python -m deployment.teleop_g1 \
  --mode shadow --interface eth1 --domain YOUR_VERIFIED_DOMAIN \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 \
  --metrics /path/to/run/shadow.json
```

`--mode shadow` computes the observation, the goal, the policy action and the
target for the record, but `build_publish_target` returns a sink instead of the
command mailbox and no `rt/lowcmd` publisher exists. Verify on the twin page that
the commanded column stays empty and `controller.mode = shadow`.

### Teleoperation

```bash
.venv/bin/python -m deployment.teleop_g1 \
  --mode teleop --interface eth1 --domain YOUR_VERIFIED_DOMAIN \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 \
  --record /path/to/run/session.npz --metrics /path/to/run/session.json
```

Starting with `--mode teleop` **is** the authorization to take control ownership
and enable the motors; there is no ARM or PLAY prompt. The startup sequence is:

1. Wait for one CRC-valid `rt/lowstate` frame (10 s budget).
2. `MotionSwitcherClient`: `SetTimeout(3.0)`, `Init()`, `CheckMode()`. If a stock
   controller is active it is released and `CheckMode()` is re-checked; a failure
   at either step aborts with the observed mode printed, never leaving the
   controller half-released.
3. Create the `rt/lowcmd` publisher and start the 500 Hz writer, holding the
   measured pose.
4. On the first Pico session, ramp to the reference's first frame over
   `preparation_seconds`.

The operator still owns the hardware emergency stop. Software does not replace it.

Stop with `q` then Enter, or Ctrl-C. The writer sends bounded damping
(`kp = 0`, `q = 0`, `kd = min(damping_kd, torque_limit / max(0.01, |dq|))`) for at
most `shutdown_seconds`, using only fresh finite feedback, then stops publishing.

## 9. Pause and resume

Pressing right **A** ends the producer's session. The controller then enters
**HOLD**, which means *hold the previous motion*:

- The current reference window is frozen; the reference cursor does not advance.
- The 50 Hz policy keeps running on that frozen window and the measured state, and
  the 500 Hz writer keeps publishing. The policy therefore still sees the base
  angular velocity and gravity direction, which is what gives it the in-place
  ankle/hip feedback that a frozen-target rigid PD hold would not have.
- HOLD has **no time limit** and no automatic exit. It ends only when the operator
  presses **A** again (a new session, see below) or stops the program with `q` or
  Ctrl-C.
- If the DDS state stream disappears, the writer keeps publishing the last valid
  target and does not synthesise anything from stale feedback. The twin page shows
  `NO DATA` and the state age. Nothing stops automatically.

Resuming creates a new session. The controller first compares the new reference's
first frame with the measured pose:

- Any joint further than `maximum_start_position_error` refuses the resume. The
  robot stays in HOLD, the pose is kept, and the offending joints and distances
  appear in `rejected_reentry` on the twin page and in the Redis status.
- Otherwise the target ramps from the measured pose to the reference over
  `reentry_seconds`, and the observation history and previous action are reset
  because the reference is discontinuous.

The yaw alignment offset is computed once, on the first session, and never
recomputed, so pausing or resuming cannot silently rotate the policy input.

## 10. Diagnostics are display-only

`deployment/robot/safety.py` is a pure measurement module. It returns a structure
with per-joint position exceedance, the predicted PD torque ratio
`(kp*(q_target - q) - kd*dq) / torque_limit`, velocity ratio, motor temperature,
`motorstate`, reference-relative tilt, state age, inference time, and tracking
error.

Nothing in it changes a target, ends a phase, stops publication or sends damping.
Only four things move the state machine: startup, a reference session being
established, an operator input, and exit. Interpreting an excursion is the
operator's decision.

## 11. Command path

```
action = ONNX(observation_history, goal)
target = default_joint_position + action_scale * action
LowCmd_.motor_cmd[i].q = target
```

No position clamp, no slew limit, no `[-1, 1]` clipping. `motor_cmd[0..28]` get
`mode = 1`, `dq = 0`, `tau = 0`, `kp`/`kd` from the gains, and slots 29..34 stay at
`mode = 0` so hand motors are never commanded. `mode_pr = 0` and `mode_machine`
copies the measured value.

The one deliberate exception to "publish exactly what was computed": if the policy
returns a non-finite action, that tick cannot produce a meaningful target, so it is
discarded, the previous target keeps being published, and the discard is counted.
The phase does not change.

## 12. Gain and threshold profile

`deployment/config/g1_gains.json` supplies only numbers:

- `kp`, `kd`, `torque_limit`, `velocity_limit`, `position_lower`, `position_upper`,
  `action_scale`, `default_joint_position`: taken from
  `contract.robot_parameters(mjcf)` unless overridden in the file, so the trained
  actuator constants win by default.
- `damping_kd`: used only by the operator stop path.
- Diagnostic thresholds: `maximum_temperature`, `maximum_tilt_error`,
  `state_timeout_ms`, `inference_timeout_ms`.
- Timing: `preparation_seconds`, `reentry_seconds`, `shutdown_seconds`,
  `maximum_start_position_error`.
- `imu_frame` must be `torso_as_pelvis`; another value refuses to start.
- `policy_sha256` optionally pins the exact ONNX file, verified at startup.

There are no command-shaping parameters in this file. Overrides accept either one
scalar (broadcast to 29 joints) or an explicit 29-value array.

## 13. Bring-up ladder

Each step is recorded; do not continue past a failure.

1. **Environment and domain.** Record versions, `crc_backend`, the probe output and
   the tcpdump cross-check. Start the twin; manually move an arm and confirm the
   joints and the body follow, CRC failures stay zero, and the diagnostics render.
2. **Reference path.** Start the producer. The blue ghost should follow the
   operator. Record `clock_offset_seconds`, `reference_delay_seconds` and the frame
   age over several minutes; the offset must stay stable and the age must stay
   bounded.
3. **Shadow inference.** Watch the target and diagnostics; confirm inference time
   is inside the 20 ms budget and that no `rt/lowcmd` traffic exists. Rehearse one
   pause/resume here and check the HOLD and re-entry behaviour.
4. **Teleoperation, low dynamics.** First segment: standing, then a slow arm raise
   or a slow waist turn. Include one deliberate pause/resume. Record the commit,
   SDK/OS versions, domain, segment, observed diagnostics and any anomaly. Keep the
   `.npz` recording, the metrics JSON and a screenshot under the run directory on
   the board, not in the repository.

## 14. Boundaries

- The twin and a passing shadow run are not evidence that the policy can balance
  the real robot. Only supervised, recorded, low-dynamics segments count.
- The reference freshness checks use measured timestamps. Do not reuse the
  simulation-only `--ignore-sdk-timestamps` bypass.
- Nothing here starts the XRoboToolkit PC Service, changes a network interface, or
  modifies the stock controller's configuration.
- Redis on `0.0.0.0` with no authentication is an accepted trade-off for the robot
  management LAN; both sides must name the address explicitly, and no default
  reaches it.
