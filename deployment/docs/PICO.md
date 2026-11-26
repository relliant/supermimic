# Pico buffered teleoperation: local MuJoCo only

The ONNX controller and Pico producer are independent processes. Pico body
tracking is converted by the existing WholeBodyControl GMR checkout into full
robot states; the controller consumes delayed, already-observed future targets.
This does not use SONIC tokens or the other repository's 35D Redis observations.
No robot-facing SDK2 channel, motor command, or physical robot is involved.

## Quickstart: confirmed simulation-debug path

Run all commands from the repository root. Prerequisites: an exported ONNX
policy, a compatible SDK/GMR Python environment, local Redis (`redis-cli ping`
returns `PONG`), and the Pico application connected to a **manually started**
XRoboToolkit PC Service. Keep the working Mac forwarding setup, when used, and
SDK shared-library environment (including `LD_LIBRARY_PATH`) intact. Do not
start a duplicate Redis or PC Service, or clear a shared Redis database.

For the Pico -> Mac -> Linux workspace topology, see step 0 of the
[English Quick Start](../README.md) or [Chinese Quick Start](../README.zh-CN.md).
Run the SSH `-L` device-port tunnel on the Mac, keep PC Service and the producer
on the workspace, and connect Pico to the Mac's LAN address on TCP 63901
(or use the documented USB/ADB reverse variant). The SDK's 127.0.0.1:60061
remains workspace-local; it is not the Pico app's server port.

Terminal 1: start the local controller/viewer:

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --stream-mode live --channel supermimic:pico
```

Terminal 2: use the interpreter/environment with the working SDK and GMR:

```bash
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" \
  --human-height 1.6 --channel supermimic:pico \
  --ignore-sdk-timestamps --run
```

`1.6` is a placeholder in metres: replace it with the operator's actual height.
Live simulation grounds the G1 once from its real foot collision spheres and
plane, then immediately runs the standing-reference policy. It publishes
`STANDING/input_ready=true` only after a finite policy output and completed physics
tick; there is no simulation `s` confirmation. Wait for readiness, then press
right **A** to arm; A again pauses/stops, and left
**X** exits the producer. The operator confirmed this timestamp-bypass runtime
path after installing the SDK; it is **not** full live-tracking qualification.
The optional debug flag disables SDK acquisition-freshness verification:
`sdk_timestamps_ignored=true`, `acquisition_freshness_verified=false`. Cached
poses can appear fresh. Omit it for the default clock-checked path, whose device
timestamp compatibility still needs operator verification. See below for the
full checks, watchdogs and limitations.

## 1. Inspect dependencies without connecting a device

From the SuperMimic repository root:

```bash
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" --check
```

This reports interpreter/module availability, external GMR source/model/config
hashes, expected SDK APIs, simulator MJCF identity and grounding assumptions.
It does not import the SDK/GMR, call `xrt.init()`, start PC Service, or contact
Redis. A successful check command means the report was generated, **not** that
every dependency or device is ready; inspect each `available` field.

The external checkout is read in place; only its `data_processing` path is
imported, avoiding its unrelated `deployment` package. Nothing is copied or
installed automatically. Optional producer packages are listed separately:

```bash
uv pip install --python .venv/bin/python -r deployment/requirements-pico.txt
```

`xrobotoolkit_sdk` is a separately built native binding to your installed
XRoboToolkit PC Service. Use a build matching the producer's Python minor
version and CPU architecture; do not copy a CPython 3.10 ARM64 `.so` into the
Python 3.12 x86_64 environment. Existing SDK build instructions are in the
reference repositories. If a compatible SDK/GMR interpreter is already working,
invoke **this repository's** `python -m deployment.teleop_pico` with that
interpreter from the SuperMimic root; Redis isolates its ABI from the ONNX process.

Initial inspection on 2026-10-27 found PC Service's startup script at
`/opt/apps/roboticsservice/runService.sh`, but no SDK binding in SuperMimic's
`.venv` or the reference checkout's `.venv` / `.venv-gmr`. SuperMimic's `.venv`
also lacked `mink` and OpenCV. `.venv-gmr` had mink/daqp but still lacked the SDK.
This is a historical setup check, not the current installation status: the
operator subsequently installed the SDK and confirmed the timestamp-bypass
runtime above. No dependency/service was changed by the initial inspection;
rerun `--check` in the environment you intend to use.

Start/connect the Pico application and PC Service manually using your known
working setup. This program never starts, restarts or kills PC Service. It
prefers `get_body_timestamp_ns()`. Some Pico clients omit `Body.timeStampNs`
while supplying `Body.joints[i].t`: if the aggregate is initially zero, the
adapter chooses the newest positive joint timestamp once and pins that joint
for the producer's lifetime. It never substitutes the global/controller clock.
If the selected clock becomes zero or regresses, tracking still disarms. A frozen
clock produces no new samples and is reported as stalled, but no longer disarms
based on elapsed time. A different joint becoming newer does not change clocks.

`PICO DIAG` reports `selected_body_clock`, `selected_joint_index`, and
`selected_joint_name`. A permanently zero aggregate can therefore be compatible
when the selected joint nanosecond clock progresses. Snapshot checks compare
the entire joint timestamp array before/after poses in this fallback mode;
unchanged clocks do not become fresh just because an operator presses A.

For simulation debugging only, add `--ignore-sdk-timestamps` to the producer
command. This skips all SDK timestamp reads/checks (including diagnostic clock
reads) and `BodyClock` mapping, sampling poses at up to 50 Hz using host monotonic
time. Pose validation, Redis/control watchdogs and body-availability checks stay
enabled. **Cached/frozen SDK poses are indistinguishable from fresh samples if
`is_body_data_available()` stays true.** The startup warning and diagnostics
explicitly report `sdk_timestamps_ignored=true` and
`acquisition_freshness_verified=false`. Do not treat this as verified live tracking.

## 2. Start the model and local viewer

Use an existing local Redis (`redis-cli ping`); do not launch another instance
on an occupied port or clear databases used by other projects.

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --stream-mode live --channel supermimic:pico
```

The model needs no motion file. A discarded inference-only warm-up initializes
lazy policy work without advancing formal physics or lifecycle time. The physical
state is initialized and grounded once at startup, then the simulation-only direct
strategy immediately runs the standing policy and advertises `STANDING`; no Pico
session resets qpos, qvel, or MuJoCo time. Real robot startup still retains its
preparation and local `s` confirmation.

An already running controller from an older command must be closed/restarted
with `--stream-mode live`. The default `csv` mode remains ACK-clocked file
playback and intentionally does not accept the live protocol.

## 3. Start the independent Pico/GMR producer

In another terminal, from the same repository root:

```bash
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" \
  --human-height 1.6 --channel supermimic:pico --run
```

Set the actual operator height, not an arbitrary copied default. Both processes
accept `--redis-host`, `--redis-port`, `--redis-db`, and `--channel`; they must
match. Only loopback Redis hosts are accepted. Pico-to-PC networking stays in
XRoboToolkit, not an exposed Redis server.

- Right controller **A rising edge**: arm and fill a **new** sample buffer.
- Right **A** again: stop/pause the session, clear buffer, freeze simulation.
- Left controller **X**: stop and exit the producer; takes precedence over A.
- Viewer **Space** pauses physics and the simulation lifecycle clock and disarms
  live input. Unpause does not catch up missed ticks; press A again to rearm from
  fresh samples. Viewer **R** stops the session. G/F toggle ghost/follow.
- The first accepted Pico session ramps for `preparation_seconds` (currently 3 s);
  later sessions ramp for `reentry_seconds` (currently 2 s). Later starts are
  rejected only when a joint error is strictly greater than 0.35 rad; equality is
  accepted. The prior reference remains active on rejection.

After stop, time regression, tracking loss or receiver failure, no automatic
rearming occurs. Release/repress A once valid body tracking is restored.
Restarting a live session clears policy history/previous action and updates the
reference, but never teleports the simulated body or rewrites qpos, qvel, or time.
This mirrors the real controller's session lifecycle; it does not make MuJoCo a
hardware safety mechanism.

## 4. Coordinate, retargeting and timing conventions

- Raw SDK bodies are `[x,y,z,qx,qy,qz,qw]`; poses and body timestamps are read
  between matching body-clock samples, rejecting torn snapshots.
- The existing WBC `coordinate_transform_unity_data()` is reused (wxyz output),
  not SONIC's different three-point conversion. SDK units must be metres.
- GMR uses `src_human="xrobot"`, `tgt_robot="unitree_g1"`, solver `daqp`.
  Its `offset_to_ground=True` behavior includes a **0.1 m** foot target offset.
  This is retained/logged for reproducibility, not automatically calibrated to
  the training MJCF. Inspect foot/root tracking in the viewer before changing it.
- GMR hinges are mapped by name into the 29-joint contract. Every outgoing pose
  must satisfy both GMR and simulator MJCF ranges; errors disarm rather than clip.
  `--mjcf` on producer must identify the same robot XML used by the controller.
- Initial root XY and yaw are recentered once per session; height is preserved.
  `--no-recenter` preserves the original GMR world frame. Joint zero positions,
  observation scales, policy action scale and PD gains are not redefined.

[deployment.teleop.reference.BufferedReference](../teleop/reference.py) applies
source-dt exponential filtering (`--filter-tau .03`),
position/joint interpolation and quaternion SLERP on an exact 20 ms grid. It
computes joint/world linear velocities and SO(3) world angular velocities after
resampling. Every emitted row has a measured derivative guard sample beyond it;
no endpoint is extended into a claimed real future.

For K=10 the minimum startup span is `K*.02 + jitter_margin + .02`: with default
40 ms jitter margin, **260 ms** of measured data must first be available.
Acquisition, IK, causal filtering and transport add latency; startup span is not
the end-to-end response time. The producer sends bounded overlapping chunks;
the receiver advances a delayed reference cursor independently at 50 Hz.

## 5. Missing live references and explicit stop

In `PLAYING`, each 20 ms control tick constructs fresh robot observations and
history and runs ONNX; receipt of a packet does not itself cause a physical step.
At 2 ms physics dt, each tick runs ten explicit effort-clipped PD substeps.

When the next complete lookahead window is missing, `HOLDING` reuses the last
**whole reference window**, not the last action. The reference cursor stops but
new feedback/history/actions/physics continue indefinitely. Live references no
longer have a source-age deadline, maximum acquisition/processing gap, bounded
underrun hold or maximum reference delay. Missing rows are not extrapolated;
when a later buffered chunk no longer overlaps the cursor, playback resumes at
its available rows. Timestamp regressions, malformed poses and explicit stop
still end a session. Simulation's separate `--max-control-lateness` measures
control/render execution time, not reference age, and is unchanged. Legacy
simulation CLI reference timeout flags do not impose deadlines on live mode.

These are simulation diagnostics, not hard-real-time guarantees. Minor overruns
slow wall-time simulation without skipping physics; excessive stalls disarm.
Redis disconnect ends the runner after recording the failure; restart it and
rearm the producer. No reference-age stop will detect a long source outage;
use source-age diagnostics and operator stop rather than assuming automatic exit.

## 6. Recording and verification

Viewer displays state, source age, reference delay, buffered rows and measured
control frequency. `--record` NPZ adds `source_sequence`, `source_time`,
`reference_time` (row-zero time of the window used for that tick), and `holding`.
Actual/reference positions are recorded after physics at the window's next row.
JSON retains live status, held-step count and maximum tick time; the existing
policy/motion-model hashes and modeling differences remain applicable.

Hardware-free tests:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  deployment/tests/test_teleop_reference.py deployment/tests/test_teleop_pico.py \
  deployment/tests/test_live_reference.py -q

SUPERMIMIC_ONNX=checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m unittest deployment.tests.test_live_integration -v
```

The opt-in integration test uses **recorded poses as a simulated acquisition
source**, a temporary isolated Redis port, actual ONNX inference and MuJoCo.
It verifies independent ticks, overlapping buffer consumption, continuing hold,
nonexpiring owner/reference keys, explicit stop, replay rejection and NPZ recording. It never initializes the
XRoboToolkit SDK. Temporary services and outputs are cleaned on exit.

Live Pico/GMR tracking has **not** completed qualification. After SDK installation,
operator logs showed aggregate body timestamp zero with progressing per-joint
timestamps; the adapter now supports a pinned joint-clock fallback for that
client format. The operator confirmed running with `--ignore-sdk-timestamps`,
not the default clock-checked fallback or complete hardware tracking quality.
The fallback still needs operator verification with the device. Synthetic
clocks, mocked SDK tests and recorded-pose replay do not
establish actual Pico latency, IK quality, calibration or full-motion tracking
performance. No physical robot was accessed.

## 7. Offline repairs and runtime diagnostics

The producer now reads the latest body mailbox **after** waiting for Redis
status, rather than processing the snapshot taken before the network round trip.
After GMR returns it reports sample age but no longer disarms because of it.
The operator subsequently requested removing reference time limits, not just
relaxing defaults: `--max-gap`, `--stale-timeout` and producer `--timeout` have
been removed. Readiness/start ACK waits no longer have elapsed-time deadlines.
The onboard standing-first startup is documented in ORIN_TELEOP.md.

Live producer/controller ownership uses persistent owner-checked locks, not
three-second leases or renewal. Normal shutdown releases its own lock; crashes
can leave a key that requires manual cleanup after confirming no process owns
it. Live reference keys also have no TTL. Heartbeat and joint-range checks
remain independent and enabled. The scoped live runtime was deployed during
the shadow continuation documented in ORIN_TELEOP.md section 17; synthetic
functionality passed but timing and actual Pico qualification remain incomplete.

`PICO DIAG` adds the following bounded diagnostics (durations are seconds):

- `body_reader.state`: `waiting`, `fresh`, `stalled` or `error`, based on the
  accepted body's monotonic receipt age, not `is_body_data_available` alone.
  Repeated body timestamps do not refresh that age.
- Reader counters: `accepted_samples`, `unchanged_clock_reads`,
  `empty_or_torn_reads`, `read_errors`; also last/maximum SDK polling duration.
- `timings`: last/maximum duration and call count for `redis_status`,
  `retarget`, `buffer`, `redis_start_ack`, `redis_publish` and
  `redis_stop`, when those stages have run. A blocked stage cannot report its
  duration until it returns; this is not a background network watchdog.
- `retarget_input_gap_seconds` and `sample_age_after_retarget_seconds` distinguish
  sparse processing from old acquisitions, without imposing a time limit.
  These values describe the last processed sample,
  whereas `body_reader` describes the current acquisition mailbox.

These local code changes and hardware-free regression tests do not repair or
qualify the upstream Pico/PC Service stream. Network calls remain synchronous;
excessive RTT can still skip intermediate samples and delay operator input. Test
real tracking and timing before claiming end-to-end shadow acceptance. Restart
the PC producer to use the changes; no SDK service is started automatically.
