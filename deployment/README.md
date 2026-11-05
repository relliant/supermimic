# Deployment: export, simulation and Pico teleoperation

[English](README.md) | [简体中文](README.zh-CN.md)

Run all commands from the **SuperMimic repository root**. Model export and
reference generation are independent: load ONNX once, then start either a CSV
sender or the Pico/GMR producer. Neither sim2sim workflow connects to a robot.
Onboard G1 hardware support is separate and **not hardware-qualified**.

## Real-robot teleoperation QUICK START

### 0. Pico -> Mac -> workspace forwarding (keep this running)

For this setup **PC Service and the Python producer run on the Linux workspace**;
the Mac is only the network bridge. The installed PC Service's TCP device port
is **63901**; the Python SDK connects to **127.0.0.1:60061 on the workspace**.
These ports have different roles. The robot Redis connection is separate.

First, on the **workspace**, confirm PC Service is running/listening:

```bash
pgrep -af RoboticsServiceProcess
ss -lntp '( sport = :63901 or sport = :60061 )'
```

If absent, start the installed service manually, once:

```bash
bash /opt/apps/roboticsservice/runService.sh
```

Then in a dedicated terminal on the **Mac** (not the workspace or robot), enter
the SSH destination you normally use from that Mac to reach the workspace. A
Mac SSH config alias is also accepted; do not enter `mondo-g1-6514` here:

```bash
printf 'Workspace SSH destination (user@host or Mac SSH alias): '
read -r WORKSPACE_SSH
ssh -N -T \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -L 0.0.0.0:63901:127.0.0.1:63901 \
  "$WORKSPACE_SSH"
```

For a custom SSH port, use the existing Mac SSH alias or add `-p PORT`. Keep
this terminal open. `0.0.0.0:63901` is the **Mac listener** accessible by Pico;
the final `127.0.0.1:63901` is resolved on the **workspace**, not the Mac.
An occupied local port is an error: inspect the existing bridge instead of
starting another tunnel. This exposes the Mac's device port to its local network.

On the **Pico XRoboToolkit app**, manually set the server IP to the Mac's
Pico-facing LAN/Wi-Fi address, port **63901**, then connect and enable body
tracking/calibration. Pico must be able to reach the Mac; do not enter the robot
IP or the workspace's loopback address. Use the macOS Network settings to find
the active interface's address. SSH does not forward broadcast discovery or UDP;
this command is for the TCP/manual-address connection, not automatic discovery.

If your existing bridge uses **USB/ADB** rather than Pico-to-Mac Wi-Fi, authorize
the attached Pico and, on the **Mac**, add this mapping (keep the same SSH tunnel):

```bash
adb devices
adb -s PICO_SERIAL reverse tcp:63901 tcp:63901
adb -s PICO_SERIAL reverse --list
```

Replace `PICO_SERIAL` with the actual authorized device ID. In this USB variant,
the Pico app uses **127.0.0.1:63901**, which ADB routes to the Mac listener; USB
attachment alone is not forwarding. Use either the applicable USB path or the
LAN path above. To remove only this ADB mapping after the run:
`adb -s PICO_SERIAL reverse --remove tcp:63901`.

On the **Mac**, check the tunnel from another terminal:

```bash
lsof -nP -iTCP:63901 -sTCP:LISTEN
nc -vz 127.0.0.1 63901
```

A listening port/successful TCP connection is not proof of live body tracking.
After starting the producer below, check that accepted body timestamps advance
and body receipt age stays low; a cached `body_available=true` is insufficient.
Do not forward workspace port 60061 over this device-input tunnel or start a
second PC Service on the Mac. These are documented commands, not a newly verified
Mac/Pico session; retain any additional requirements of your installed client.
Stop the producer/controller before ending the tunnel with Ctrl-C. Neither
launcher creates the tunnel, starts PC Service or restores it after a disconnect.

### Two-script shortcut

After the Mac bridge above and Redis/environment setup, use the reusable launchers instead of copying the
commands below. They locate the repository automatically and use its `.venv`.
On the **robot**, from an interactive SSH terminal:

```bash
cd /home/unitree/lsy/supermimic
python3 deployment/scripts/start_robot.py                # shadow + twin by default
# After exiting shadow/producer and confirming onsite readiness:
python3 deployment/scripts/start_robot.py --mode teleop  # explicit motor authorization
```

Run only one of those robot commands at a time. At `STAND_HOLD`, inspect support
and measured pose, then type **s + Enter** in that same terminal. The controller
keeps its terminal stdin; logs are copied to the screen and disk. At `STANDING`,
on the **PC** with PC Service/tracking already running:

```bash
cd /home/sia_luo/Project/supermimic
python3 deployment/scripts/start_pico.py                 # prompts for actual height
# Or: python3 deployment/scripts/start_pico.py --human-height 1.6
```

Replace example height with the actual measurement. No SDK-timestamp bypass is
added. The PC launcher sets the shared-library path and verifies Python Redis
connectivity, then replaces itself with the producer.

Robot runs go to `../supermimic-runs/shadow-*` or `teleop-*` by default (outside
source), with `launch.json` commands/hashes, `controller.log`, `session.npz`,
`session.json`, and owned-twin `twin.log`/`twin.json`. Final metrics/recordings
are written on normal program exit; each retained control row is captured from
one bounded same-cycle record (measured state, policy inputs/action and final
target), rather than reconstructed by asynchronous resampling. Abruptly killed
processes may leave partial results. Use `--output-root /existing/parent/runs` to choose a different root.
The launcher waits for an owned twin's HTTP/render readiness before starting
the controller. If 8080 is occupied it refuses to start; use `--reuse-twin` only
to reuse a known existing twin, or `--no-twin` to disable the default twin.
`--interface`, `--domain`, `--http-host`, `--http-port`, `--channel`,
`--redis-port`, `--policy`, `--mjcf`, `--gains` and `--python` override defaults.
PC supports `--redis-host`, `--redis-port`, `--channel`, `--wbc-root`, `--python`.

The robot launcher stops **only its own twin** after the controller has completed
cleanup; it never stops a reused twin or Redis. Ctrl-C/SIGTERM requests controller
SIGINT and waits without a kill timeout for motor-writer cleanup; further
interrupts do not make the launcher kill it. q + Enter is also supported.
Live motion starts before s/Pico A, and software stop is not hardware emergency
stop. Scripts neither start system services nor delete ownership keys.

Safe command previews (no processes, SDK, network or output directories):

```bash
python3 deployment/scripts/start_robot.py --dry-run
python3 deployment/scripts/start_pico.py --human-height 1.6 --dry-run
```

### Full manual procedure

This section is for the G1 onboard Orin, **not** the local MuJoCo workflow below.
The operator's previous motor test showed unexpected motion; the revised startup
and shutdown are software repairs, not proof of physical stability. Keep onsite
support, clearance and the hardware emergency stop ready. Stop other control
tasks through their owners. **The commands below are for manual execution.**

Known deployment: SSH `mondo-g1-6514`, onboard root
`/home/unitree/lsy/supermimic`, DDS `eth1`, verified domain `0`, management address
`192.168.103.74`. Recheck addresses/domain if the robot configuration changes.
Use three foreground terminals: twin on the board, controller on the board,
Pico producer on the PC. Do not launch duplicate controllers or producers.

### 1. Board: Redis and offline readiness

```bash
ssh mondo-g1-6514
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI

systemctl is-active redis-server
ss -ltn '( sport = :6379 or sport = :8080 )'
pgrep -af 'deployment.twin|deployment.teleop_g1'
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; client = connect_redis(); assert client.ping(); client.close(); print("Board Redis OK")'

MUJOCO_GL=egl .venv/bin/python -m deployment.twin --check \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --gains deployment/config/g1_gains.json
```

If the existing system Redis is inactive, run `sudo systemctl start redis-server`
and repeat the checks. Do not start another Redis on occupied port 6379. The
operator configured system Redis with `bind 0.0.0.0`, `protected-mode no`, without
authentication; this listens on all IPv4 interfaces. Clients still use
`127.0.0.1` onboard and `192.168.103.74` remotely, **not `0.0.0.0` as a destination**.
Offline readiness must report `READY`; it does not connect DDS or move the robot.

### 2. Board terminal A: read-only twin

If a twin already owns 8080, reuse it or stop it in its own terminal first.

```bash
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI
MUJOCO_GL=egl .venv/bin/python -u -m deployment.twin \
  --interface eth1 --domain 0 \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --show-command --channel supermimic:pico \
  --redis-host 127.0.0.1 --redis-port 6379 \
  --http-host 192.168.103.74 --http-port 8080 --render-fps 15
```

Open **http://192.168.103.74:8080/**. Solid body is measured state, blue ghost is
the newest buffered input reference, orange ghost is observed DDS commands.
Shadow does not move the measured robot. The preview is not proof of accepted
policy control, and it hides stopped/missing/stalled references.

### 3. Board terminal B: shadow rehearsal, no motor commands

```bash
ssh mondo-g1-6514
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI
RECORD_ROOT=/home/unitree/lsy/supermimic-acceptance-20261028
test -d "$RECORD_ROOT" || exit 1
SHADOW_DIRECTORY="$(mktemp -d "$RECORD_ROOT/pico-shadow-XXXXXXXX")" || exit 1
printf 'Shadow output: %s\n' "$SHADOW_DIRECTORY"

.venv/bin/python -u -m deployment.teleop_g1 \
  --mode shadow --interface eth1 --domain 0 \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 --redis-port 6379 \
  --metrics "$SHADOW_DIRECTORY/shadow.json"
```

Startup is **PREPARING -> STAND_HOLD -> STANDING** by default:

- `PREPARING`: on every 20 ms control cycle, linearly mix the newest measured
  joint position with the fixed standing target, default 3 s. This measured-q
  preparation is not a frozen-origin trajectory, and no policy output drives it.
- `STAND_HOLD`: hold the fixed target indefinitely. In shadow the target is
  discarded, not physically executed. Inspect the diagnostics, then type
  **s + Enter in this controller terminal** to confirm the handover. An early s
  is ignored; Pico A cannot provide this confirmation.
- The default `policy_blend_seconds=0` makes s a direct standing-policy takeover
  after history/previous-action reset. A nonzero configured value adds the
  optional `POLICY_BLEND` phase; it is not the default.
- `STANDING/input_ready=true`: only now is Pico allowed. Neither s nor this label
  is a contact, balance, or stability measurement. Headless/no-terminal hardware
  runs never automatically confirm s.

### 4. PC terminal C: Pico producer (also used for the live run)

Start the existing XRoboToolkit PC Service manually, connect Pico and enable body
tracking through the Mac tunnel in step 0. Here **PC means the Linux workspace**,
not the Mac. Run **on the workspace**, not inside the robot SSH shell:

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

timeout --signal=INT --kill-after=2s 10s .venv/bin/python -c \
  'from deployment.streaming.protocol import connect_redis; client = connect_redis("192.168.103.74", allow_remote=True); assert client.ping(); client.close(); print("PC Redis OK")'
```

Only after `PC Redis OK` and controller readiness:

```bash
read -r -p 'Measured human height in metres: ' HUMAN_HEIGHT
.venv/bin/python -u -m deployment.teleop_pico \
  --wbc-root /home/sia_luo/Project/WholeBodyControl-PolicyTraining \
  --human-height "$HUMAN_HEIGHT" --channel supermimic:pico \
  --redis-host 192.168.103.74 --redis-port 6379 --allow-remote-redis \
  --run
```

Right **A** starts/pauses the reference; left **X** exits the producer. Do not use
`--ignore-sdk-timestamps` on hardware. Check body timestamps, blue-ghost direction,
reference sequences, TRACKING, finite inference and a pause/reentry cycle. First
Pico entry does not require matching the suspended pose; subsequent reentries
retain the configured pose-error check. Shadow success alone does not qualify
the learned policy to balance the physical robot.

### 5. Board: manual live run with recording

First exit the PC producer with X/Ctrl-C and the shadow controller with
`q` + Enter/Ctrl-C. **Do not run shadow and teleop together.** On the board:

```bash
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; client = connect_redis(); assert client.ping(); assert not client.exists("supermimic:pico:controller", "supermimic:pico:publisher"), "Old controller/producer still owns channel"; client.close()'
```

If this fails, inspect the old process/owner; do not blindly delete locks. After
checks pass and onsite conditions are confirmed, execute:

```bash
RECORD_ROOT=/home/unitree/lsy/supermimic-acceptance-20261028
test -d "$RECORD_ROOT" || exit 1
TELEOP_DIRECTORY="$(mktemp -d "$RECORD_ROOT/teleop-XXXXXXXX")" || exit 1
printf 'Live recording: %s\n' "$TELEOP_DIRECTORY"

.venv/bin/python -u -m deployment.teleop_g1 \
  --mode teleop --interface eth1 --domain 0 \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 --redis-port 6379 \
  --record "$TELEOP_DIRECTORY/session.npz" \
  --metrics "$TELEOP_DIRECTORY/session.json"
```

**Launching teleop authorizes ownership release and motor enable immediately.**
It moves toward the fixed standing target before s or Pico A, using the current
measured q on every preparation cycle. At `STAND_HOLD`, verify measured pose and
support; do not type s if motion/loads are abnormal. With the default zero blend,
s directly hands control to the standing policy. This operator confirmation is
not a stability claim. Verify the resulting physical behavior before restarting
the PC producer from step 4 and pressing A. Start with low-dynamics motions.

### 6. Stop and known boundaries

- Robot controller: **q + Enter or Ctrl-C**. Pico producer: X or Ctrl-C.
- A is pause/resume, **not emergency stop**. Stopping Pico alone does not stop
  the controller. Software exit does not restore the vendor controller mode.
- Shutdown retains the publisher/state subscriber until writer damping and
  thread join finish. Repeated Ctrl-C is deferred during cleanup; if an SDK call
  blocks indefinitely, use onsite hardware procedures, not more Ctrl-C.
- As requested, live reference time limits and 3 s ownership leases are removed.
  Missing references may hold the previous window indefinitely; owner locks and
  reference keys have no TTL. Crashes may leave owner locks; confirm the old
  process is gone before manually clearing only its abandoned keys.
- Separate heartbeat/status checks remain. Diagnostic thresholds do not
  automatically clamp targets or stop publication. Earlier concurrent shadow
  tests had >20 ms ticks; smoothing and a passing offline check do not remove
  that limitation or establish hardware safety.
- Preserve NPZ, metrics and the deployed version record. Stop operator-owned
  foreground twin with Ctrl-C after controllers stop; keep system Redis unless
  deliberately taking it out of service. No automatic teleop restart is set up.

For environment installation, safety boundaries and historical acceptance see
[ORIN_TELEOP.md](docs/ORIN_TELEOP.md).

## Onboard G1: twin, domain probe, teleoperation

Three entry points run on the robot's onboard computer. They are documented
end to end in [ORIN_TELEOP.md](docs/ORIN_TELEOP.md); the rest of this page is
unchanged and still describes the offline/simulation workflows.

| Command | Publishes `rt/lowcmd`? | Purpose |
| --- | --- | --- |
| `deployment.twin` | Never | Read-only MuJoCo twin: measured joint/IMU body, Pico reference ghost, offscreen render, MJPEG + JSON over HTTP |
| `deployment.teleop_g1` | Only with `--mode teleop` | Live reference -> ONNX -> `rt/lowcmd`; `--mode shadow` computes and records without publishing |
| `deployment.domain_probe` | Never | Read-only DDS domain discovery, one candidate per child process |

```bash
# 0. Offline readiness: dependencies, MJCF, one real offscreen render, ONNX shape.
#    Opens no DDS and no Redis, so it is safe before the domain is known.
MUJOCO_GL=egl python -m deployment.twin --check \
  --policy path/to/policy.onnx

# 1. Which domain does the stock controller use?
python -m deployment.domain_probe --interface eth1 --domains 0-32

# 2. Read-only twin, served to the operator PC's browser.
MUJOCO_GL=egl python -m deployment.twin \
  --interface eth1 --domain YOUR_VERIFIED_DOMAIN --show-command

# 3. Shadow inference first, then teleoperation.
python -m deployment.teleop_g1 --mode shadow --interface eth1 \
  --domain YOUR_VERIFIED_DOMAIN --policy path/to/policy.onnx \
  --gains deployment/config/g1_gains.json
python -m deployment.teleop_g1 --mode teleop --interface eth1 \
  --domain YOUR_VERIFIED_DOMAIN --policy path/to/policy.onnx \
  --gains deployment/config/g1_gains.json
```

The twin subscribes to `rt/lowstate` (and read-only `rt/lowcmd` for the orange
ghost), drives MuJoCo with `mj_forward` only, and exposes no control route. The
canonical SDK2 lowstate IMU member is `imu_state`; older camel-case bindings are
accepted only through the compatibility alias during migration. The controller
uses the newest measured q on each preparation cycle, waits at `STAND_HOLD` for
**s + Enter**, then by default takes over directly with standing-policy control
and opens Pico input. A nonzero policy blend is optional, not the default.
Steady policy targets remain `q0 + policy_action_scale * action`; the SONIC-style
hardware PD `kp`/`kd` profile is separate and does not replace the trained policy
scale. The policy keeps running while paused (HOLD), and
`deployment/robot/safety.py` remains diagnostic-only. `--mode teleop` itself
authorizes ownership takeover and motor enable, including preparation before
s/A. Neither s nor `STANDING/input_ready` verifies physical stability. `--check`
on either entry point prints a three-state readiness report (`OK`/`WARN`/`FAIL`)
and exits non-zero only on a failure.

Deploy the fixed-pose and interrupt-safe shutdown files together and verify the
runtime version record before use. Ctrl-C requests writer
stop/damping and join before closing DDS. Further Ctrl-C is deferred during
cleanup; an indefinitely blocked SDK write requires onsite hardware procedures,
not closing the publisher underneath the writer.

## Pico quick start

Prerequisites: the Pico app is connected through the Mac bridge in step 0 to an already-running XRoboToolkit PC
Service, the Python SDK is installed, robot assets exist under `data/`, and
`checkpoints/1026_baseline_lafan/ckpt_020000.onnx` has been exported. If using a
Mac SSH forward for Pico connectivity, keep it running. These commands do not
start/restart PC Service or modify network interfaces.

### 1. Check dependencies and Redis

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" --check

redis-cli -h 127.0.0.1 -p 6379 ping
```

Inspect the check report's `available` fields; generating a report is not a
device-readiness test. Redis should return `PONG`. Only if no Redis service is
running, start one in another terminal:

```bash
redis-server --bind 127.0.0.1 --port 6379 --protected-mode yes --save "" --appendonly no
```

Optional producer dependencies (SDK native binding is installed separately):

```bash
uv pip install --python .venv/bin/python -r deployment/requirements-pico.txt
```

### 2. Terminal A: model and MuJoCo viewer

```bash
cd /home/sia_luo/Project/supermimic
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --stream-mode live --channel supermimic:pico
```

Wait for `Stream waiting`. No motion file is needed. Close/restart an older
viewer if it was launched without `--stream-mode live`.

### 3. Terminal B: Pico reference producer

The command below includes the **SDK-timestamp bypass used in the operator's
successful local simulation check**. Set `--human-height` to the actual height
in metres, not blindly to the example value.

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" \
  --human-height 1.6 \
  --channel supermimic:pico \
  --ignore-sdk-timestamps \
  --run
```

**Timestamp bypass is simulation debugging only:** poses are sampled with host
time. If the SDK remains body-available while returning a frozen cached pose,
the producer cannot detect that source failure. Omit `--ignore-sdk-timestamps`
to enable the default body/joint timestamp validation. Pose, joint-limit,
transport/heartbeat and numerical checks remain enabled in both modes. Live
reference-age/gap limits are removed; execution-time checks in simulation are separate.

- Right controller **A**: arm and fill a new buffer; press again to pause/stop.
- Left controller **X**: stop and exit the producer.
- Viewer **Space / R**: pause or stop the session; resume with a fresh A press.
- Viewer **G / F**: toggle the reference ghost / camera following.

The solid robot is ONNX-controlled physics; blue transparent geometry is the
reference. For K=10, defaults require at least **260 ms of measured samples**
before start (200 ms horizon + jitter/derivative guards); total response latency
also includes acquisition, IK and filtering. Live reference underrun holds the
previous window while closed-loop control continues without a reference-time
deadline. Explicit stop, invalid data and simulation execution errors remain
separate. Do not equate an alive process with healthy tracking.

See [Pico setup and troubleshooting](docs/PICO.md) for SDK ABI requirements,
body-clock compatibility, grounding assumptions, timing and recording.

## Export an independent ONNX

```bash
.venv/bin/python -m deployment.export_policy \
  --checkpoint checkpoints/1026_baseline_lafan/ckpt_020000.pt \
  --output checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --parity-samples 12
```

No motion or MJCF is required for model-only export. Existing output is refused;
skip this step if that ONNX already exists. For CSV playback and video output,
see [standalone sim2sim](docs/SIM2SIM.md). For native SDK2 deployment bundles,
build instructions and hardware boundaries, see [native runtime](docs/NATIVE.md).

## Code organization

- `common/`: shared observation/goal contracts, robot constants, bundle integrity.
- `export/`: policy loading, ONNX export, parity and bundle generation.
- `simulation/`: standalone ONNX/MuJoCo runner and isolated DDS bridge.
- `streaming/`: CSV/live protocols, Redis publication, receiver scheduling.
- `teleop/`: Pico SDK/GMR adapter and timestamped reference buffering.
- `safety/`: offline generation of explicitly unvalidated hardware profiles.
- `robot/`: onboard read-only twin, LowCmd writer, diagnostics, controller.
- `native/`: C++ runtime (`src/`, `include/`) and native tests (`tests/`).
- `config/`: simulation-only safety profile; not a hardware approval.
- `tests/`: Python unit and opt-in integration tests.
- `docs/`: detailed guides, protocol descriptions and historical validation receipts.

The root Python files are **CLI entry points only**. Existing commands
(`deployment.export_policy`, `sim2sim`, `sim_bridge`, `send_motion`, `teleop_pico`,
`make_safety_profile`) stay stable, and `twin`, `teleop_g1` and `domain_probe` are
added alongside them; import implementation APIs from their functional
subpackages rather than these wrappers. Package imports do not initialize a
device or eagerly start a simulator.

`cmake -S deployment -B .cache/deployment/build` remains supported. Native
executables stay in the build root; no SDKs are fetched by CMake.

## Validation and further reading

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest deployment/tests -q

SUPERMIMIC_ONNX=checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m unittest deployment.tests.test_live_integration -v
```

The opt-in live test uses recorded poses, not a connected Pico. It creates and
cleans its own temporary loopback Redis instance. Normal tests never actuate a
robot. Keep bundles, checkpoints and generated videos outside tracked source.

- [Reference protocols and timing](docs/REFERENCE_STREAM.md)
- [Isolated DDS simulation](docs/SIMULATION.md)
- [Onboard G1 twin and real-robot teleoperation](docs/ORIN_TELEOP.md)
- [Historical native validation](docs/VALIDATION.md)
- [Third-party dependencies](docs/THIRD_PARTY.md)
