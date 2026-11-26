# ONNX policy visualization in standalone MuJoCo

This workflow follows the model/motion separation in
`WholeBodyControl-PolicyTraining`: export a checkpoint once, then select or
change the reference motion at simulation time. The ONNX graph never embeds a
walk/dance clip. The default workflow loads ONNX and the simulator first, then
waits for a separate Redis reference producer. The controller never opens the
sender's motion file. A direct-file mode is also available for offline comparisons.

The solid robot is driven by ONNX actions in real MuJoCo physics. The translucent
blue robot is reference-only geometry; it cannot exert forces or collide. This
is not a recording of the original Isaac Lab evaluator and not a hardware test.
No SDK2, DDS, robot interface, GPU, or C++ build is needed for this workflow.
The separate [DDS deployment bridge](SIMULATION.md) remains available unchanged.

## Dependencies

Run from the repository root using `.venv/bin/python`. NumPy, torch, ONNX,
ONNX Runtime CPU, MuJoCo and the Redis client are listed in `deployment/requirements.txt`:

```bash
uv pip install --python .venv/bin/python -r deployment/requirements.txt
```

The GUI needs a working desktop OpenGL display. Video additionally needs ffmpeg.
The robot assets must already exist at `data/g1_description/g1_29dof.xml` and
motions at `data/lafan1_g1/*.csv`. Nothing is downloaded during simulation.

`--visual-hands revo2` (the default) draws the BrainCo Revo2 hands instead of the
molded rubber hands. They are added as visual-only geometry, so mass, DOF, joint
order and contacts are unchanged and a policy bundle needs no modification; pass
`--visual-hands none` to draw the stock hands again. See
[REVO2_HANDS.md](REVO2_HANDS.md) for the asset and how to regenerate it.

## 1. Export only the policy

```bash
.venv/bin/python -m deployment.export_policy \
  --checkpoint checkpoints/1026_baseline_lafan/ckpt_020000.pt \
  --output checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --parity-samples 12
```

No `--motion` or `--mjcf` is required. The output must not already exist; export
will not overwrite it. Only the checkpoint's `pi` and frozen normalizers are
exported, using safe `weights_only=True` checkpoint loading and FP32 inference.
The exporter checks the graph and compares nonzero inputs with ONNX Runtime
when installed; a skipped check is explicitly reported rather than called a pass.
Dimensions and checkpoint SHA256 are embedded under the ONNX `supermimic` metadata
key. Default shapes are `obs_hist [1,10,99]`, `goal [1,730]`, `action [1,29]`;
history and goal horizon are read from the checkpoint, not hardcoded in the runner.

The old `--motion ... --mjcf ... --output BUNDLE_DIRECTORY` invocation still
creates a complete reference bundle for the C++/DDS deployment path.

## paper93 standalone policy support

The existing sim2sim and Python robot entry points recognize both the legacy99
`[batch,H,99]` contract and the standalone paper93 `[batch,H,93]` contract. The
paper93 artifact must carry strict `supermimic` metadata and consistent dynamic
batch axes; inference still uses batch 1. It is intentionally **not** compatible
with the schema-v1 deployment bundle/native exporter contract.

Offline paper93 playback uses the same entry point:

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1105_aligned_bones_seed/policy_paper93.onnx \
  --motion data/lafan1_g1/walk1_subject1.csv \
  --src-fps 30 --mjcf data/g1_description/g1_29dof.xml \
  --visual-hands none --headless --no-realtime --seconds 10
```

Use `--src-fps 30` for existing LAFAN CSVs and `--src-fps 120` for converted
SOMA CSVs. Observation width does not determine source FPS. The current paper93
model uses the stationary synthetic tail default, so do not add the legacy
`--hold-final-velocity` option. Supporting the software path does not constitute
hardware safety validation; keep offline preflight, standing diagnostics, arming,
and the existing safety state machine.

## 2. Start the model first, then send a motion

Use a local Redis server (`redis-cli ping` should return `PONG`). If none is
running, start one in another terminal, bound only to loopback:

```bash
redis-server --bind 127.0.0.1 --port 6379 --protected-mode yes --save "" --appendonly no
```

Do not expose Redis on `0.0.0.0`. The receiver currently accepts local Redis
hosts only; future Pico network reception belongs in a separate local adapter.

**Terminal 1: load ONNX once and open the viewer. No motion argument:**

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx
```

CSV mode initially displays a frozen neutral robot and `WAITING`. Live mode is
different: it lowers the free root once until the actual G1 foot collision spheres
touch the plane, then immediately runs the standing-reference policy at 50 Hz.
`input_ready=true` follows the first finite policy output and completed physics
tick; simulation has no `s` confirmation or fixed-PD preparation. Warm-up is
discarded inference only and neither steps nor resets formal physics. **A startup
phase transition is not evidence that the policy can balance or stand in place.**
`--listen` is an optional explicit spelling of this default mode.

**Terminal 2: send a motion, after the model is ready:**

```bash
.venv/bin/python -m deployment.send_motion \
  --motion data/lafan1_g1/walk1_subject1.csv \
  --hold-final-velocity
```

At the end the controller freezes and waits; it does not exit. Run the sender
again with another file, keeping Terminal 1 and its ONNX session alive:

```bash
.venv/bin/python -m deployment.send_motion \
  --motion data/lafan1_g1/dance1_subject1.csv \
  --hold-final-velocity
```

Motion/source selection and clip-tail conventions belong to the **sender**.
`--seconds 10` on the sender limits that playback to 10 simulated seconds. A
fresh start explicitly resets the simulated robot and policy history; ordinary
frame updates never teleport the robot. This reset is simulation-only, not a
real-robot startup procedure.

Both processes accept `--redis-host`, `--redis-port`, `--redis-db` and `--channel`.
Defaults are `127.0.0.1:6379`, DB 0, channel `supermimic:g1`; all must match.
Use a different channel to isolate multiple experiments. A short owner lease
prevents two senders or two controllers from owning the same channel.

Space pauses the controller and file sender together. **R stops the current
stream session**; start another sender to reset and resume. G/F/Esc keep their
usual meaning. The [ / ] keys apply only to direct-file mode below.

The sender waits for an acknowledgement **after** each 20 ms physics transition,
so slow rendering does not skip CSV reference frames. This is deliberately
simulation-clocked playback, not a hard-real-time teleoperation guarantee.
Missing references (default timeout 0.5 s), invalid values, wrong dimensions,
future timestamps and replayed sequences cannot continue driving physics.
After timeout, start a **new session**; an old stream cannot silently resume.
Stop/timeout freezes simulation, not a physical robot safety controller.

`--video`, `--record` and `--metrics` also work in stream mode. Waiting/paused
wall time is not inserted into the video; NPZ records include source sequence
and segment IDs. `--seconds` on the controller limits total active simulated
time across sessions; otherwise the process stays alive until closed.

See [REFERENCE_STREAM.md](REFERENCE_STREAM.md) for the file packet contract.
For the independent buffered Pico/GMR producer and live control clock, use
[PICO.md](PICO.md). Pico requires `--stream-mode live`; CSV defaults remain unchanged.
Live sessions never reset physical state: first entry ramps for the profile's 3 s,
subsequent entry for 2 s, and rejected reentry/HOLD keeps feedback and physics
running. Space pauses physics and simulation time and closes the session; resume
requires a fresh A and never runs a catch-up burst.

## 2b. Optional direct-file mode

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --motion-dir data/lafan1_g1 \
  --clip walk1_subject1 \
  --hold-final-velocity
```

For one clip, replace `--motion-dir ... --clip ...` with
`--motion data/lafan1_g1/walk1_subject1.csv`. The same ONNX works with every
compatible CSV. The model stays loaded when switching clips.

Keyboard controls (viewer focused):

- **Space**: pause/resume both physics and reference time.
- **R**: reset the current clip and resume.
- **[ / ]**: previous/next CSV in sorted order, resetting the entire controller.
- **G**: toggle the translucent reference.
- **F**: toggle camera following; MuJoCo mouse controls remain available.
- **Esc** or close the window: quit and flush requested outputs.

At clip end, the GUI stops physics and holds the final displayed state until
reset or clip selection. There is no silent replay. `--loop` explicitly enables
full-state resets at the end. `--paused` starts with the initial pose frozen.
Reset/switch clears history and previous action, restores reference frame 0
including velocities, and resets the reference/physics clocks together.

Reference XY is anchored to the simulated robot by default, as in the existing
highlight renderer, to make local pose comparison easier. This does not alter
physics or the goals. Add `--global-reference` to reveal world-position drift.
RMSE always measures the true world positions, regardless of ghost placement.

### Clip-tail compatibility

Job 74284's checkpoint predates the upstream stationary-tail goal fix. Use
`--hold-final-velocity` for this checkpoint to reproduce its old goal convention.
For checkpoints trained with the current `MotionLib.goal`, omit that flag: future
poses beyond clip end are held with **zero** linear/angular/joint velocity, while
the actual recorded endpoint velocity is retained. This changes runtime goals,
not the ONNX network, and only affects the last goal horizon of the clip.

## 3. Record the actual ONNX closed loop

```bash
mkdir -p .cache/deployment/sim2sim
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --motion data/lafan1_g1/walk1_subject1.csv \
  --hold-final-velocity --seconds 10 \
  --video .cache/deployment/sim2sim/walk.mp4 \
  --record .cache/deployment/sim2sim/walk.npz \
  --metrics .cache/deployment/sim2sim/walk.json
```

All output parents must already exist, output paths must be distinct, and existing
outputs are refused. `--seconds` measures total **simulated** time, excluding
pauses. Without it, headless runs end at the clip end; GUI runs wait for the user.

`--headless --no-realtime` runs faster without a window. For offscreen video with
a supported NVIDIA EGL driver, set `MUJOCO_GL=egl`. On a machine without working
EGL, a software/virtual-display fallback (when Xvfb and Mesa are installed) is:

```bash
xvfb-run -a -s "-screen 0 1280x720x24" \
  env MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1 \
  .venv/bin/python -m deployment.sim2sim \
    --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
    --motion data/lafan1_g1/walk1_subject1.csv \
    --hold-final-velocity --headless --no-realtime --seconds 10 \
    --video .cache/deployment/sim2sim/walk-software.mp4
```

Video is sampled at 25 FPS by simulation time, not once per policy step or once
per GUI render. Slow rendering/inference changes wall time, not playback speed.
`--fps` accepts positive divisors of 50. The NPZ is a different format from
`evaluate.py --record`: it contains control-rate `time`, `segment`, `clip`,
`frame`, `root_pose_wxyz`, `joint_position`, `reference` (71D), and `action`.
Each explicit reset/clip change increments `segment`, so discontinuities are not
silently joined. Load with `np.load(..., allow_pickle=False)`.

JSON contains per-segment joint/root RMSE, minimum root height, torque-clipping
counts, inference p95, policy/motion/MJCF hashes, and timing/modeling assumptions.
It deliberately reports `success_evaluated=false`; no-crash or a short attractive
video is not a full 40-clip evaluation or a safe-to-deploy claim.

## Pure-simulation standing diagnostic

Use this separate, headless mode to test actual standing feedback, rather than
judging the frozen `WAITING` display. It runs locally without Redis, DDS, SDK2,
Pico, or motor publishers. It does not connect to a robot or modify the ONNX.

Run both cases with the same policy, MJCF and gains profile, using new output
names on every run:

```bash
mkdir -p .cache/deployment/standing

.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --stand-diagnostic direct-policy --headless --seconds 20 \
  --gains-profile deployment/config/g1_gains.json \
  --record .cache/deployment/standing/direct.npz \
  --metrics .cache/deployment/standing/direct.json

.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --stand-diagnostic robot-startup --headless --seconds 20 \
  --gains-profile deployment/config/g1_gains.json \
  --record .cache/deployment/standing/startup.npz \
  --metrics .cache/deployment/standing/startup.json
```

- `direct-policy` starts learned closed-loop control immediately with the static
  standing reference. It is a diagnostic baseline, not a hardware startup option.
- `robot-startup` reuses measured-q preparation and the configured policy
  handover, then keeps the standing policy running without a Pico session. A
  bounded Cartesian root spring/damper supports preparation in this diagnostic
  and is released at the simulated confirmation boundary. Confirmation and that
  support/release mechanism are automatic **only in this explicit simulation
  mode**; neither exists as an automatic real-hardware action.
- `--seconds` is required and specifies the post-blend standing duration in this
  mode; preparation and blend time are additional. Physics advances during all
  stages, including fixed-pose preparation. There is no state reset at handover.
- `--headless` is required. GUI/video, motion playback, stream/listen, pause/loop
  and playback-only options are not supported in this diagnostic. It runs as
  fast as computation permits, without a real-time deadline claim.
- Existing outputs are refused, output parents must exist, and paths must be
  distinct. Diagnostic NPZ recordings are bounded same-cycle startup traces:
  measured state, policy inputs/action, blend state and final target are captured
  together, up to the configured sample bound. They are not the normal
  motion-playback schema; check JSON recording/truncation and support/release
  fields.

Inspect phase-separated displacement, tilt, root height, foot movement/contact
and torque-saturation metrics, together with actual physics and inference counts.
In `robot-startup`, preparation uses the bounded simulation-only root support
described above, and the report records its limits, peak wrench, release time and
post-release measurements. `direct-policy` remains unsupported. This synthetic
support is not a suspension model, operator procedure, or hardware feature; a
successful release does not validate real support, contact, actuator behavior or
standing stability. Foot movement includes legitimate balancing motions and is
not by itself proof of a commanded step or contact slip.

The diagnostic reports `success_evaluated=false`: completing a rollout is **not**
a standing pass. If both cases drift or fall, the static reference/checkpoint has
not demonstrated standing in this model. If only startup fails, compare the
preparation, support release and handover history before changing the controller.
If both are stable, hardware IMU, contact, timing and actuator differences still
require separate validation. This release is simulation-only; no real-hardware
validation was performed, and simulation success establishes neither hardware
stability nor safety.

### Local standing comparison (2026-11-01)

Using `ckpt_020000.onnx` (SHA256
`6e50c20f94829364416a60be423a363886c6e06d9e8ab32582fe402322e9a05e`),
the repository G1 MJCF and the default gains profile:

| Case / phase | Policy ticks | Max horizontal drift | Max tilt | Minimum root height |
| --- | ---: | ---: | ---: | ---: |
| Direct policy, 20 s | 1000 | 0.0381 m | 0.01283 rad | 0.7531 m |
| Unsupported startup, preparation | 0 | 0.9260 m | 1.8570 rad | 0.0735 m |

The direct run advanced 10,000 physics steps with no torque saturation. Both
feet had ground contact in 997 of the 1000 post-step samples. This is one short
standing diagnostic, not proof of position regulation or hardware stability.

The startup run fell **before any policy inference**, while fixed PD alone was
active. Its subsequent blend and 20 s policy segment are therefore not a clean
test of a supported real robot's handover. No hidden reset or support was added
to improve that result. Saved history/goal inputs from 12 samples of each run
were independently replayed through ONNX with zero action difference.

## Modeling differences and validation

- Inference is CPU FP32 at 50 Hz, versus bf16 in the original GPU evaluation.
- Physics is explicit torque-limited PD at 2 ms, versus the training simulator's
  implicit PD and 5 ms substeps. Gains/action scales and named joint ordering come
  from the deployment contract; raw actions are not clipped to `[-1,1]`.
- Self-collision remains disabled. The standalone runner preserves original
  non-colliding visual meshes and the foot contact spheres, rather than turning
  decorative meshes into additional contacts. The legacy DDS bridge defaults
  are unchanged.
- Future goals and observations use the existing SuperMimic contract. No extra
  joint-velocity/gyro scaling, reference teleportation of the physical robot, or
  reference-driven physics stepping is applied.

Local verification with the actual `ckpt_020000.pt`: standalone export passed
12-sample ORT parity (maximum absolute action error `1.90735e-6`). A 10-second
walk rollout completed 500 control steps; 25 FPS output contained exactly 250
frames over 10 seconds. Joint-position RMSE was about 0.0875 rad, with zero motor
torque clips; this is a single short diagnostic, not a claim about every motion.
The passive viewer, ghost scene and text overlay also ran under Xvfb. Physical
desktop keyboard/mouse usability still needs operator confirmation.

Focused tests can be run without a display or DDS:

```bash
python -m pytest deployment/tests/test_sim2sim.py \
  deployment/tests/test_export_model.py deployment/tests/test_contract.py -q
```
