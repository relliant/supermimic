# SuperMimic reproduction on Isaac Lab 3 (kit-less, MuJoCo-Warp)

**Unofficial** reproduction of *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World
Model* (arXiv 2610.28480) — no official code is released, so everything here is implemented from
the paper. Target experiment: the controlled LAFAN1 comparison (Fig. 4a): 40 G1-retargeted LAFAN1
clips (2.45 h), one GPU; the paper reaches evaluation normalized return 0.82 after 1.2 h on an H100.

Author: **Chong Zhang** (ETH Zurich). License: [MIT](LICENSE).

> **Disclaimer:** this repository was speed-vibecoded in 1 hour with an AI coding
> assistant. It
> deliberately does not live under any lab's organization, because the code is too much "slop"
> for that: fast and unreviewed. Use it at
> your own risk.

> **One G1 motion tracker for all 40 LAFAN1 clips, trained in only ~1.5 GPU-hours**
> (1.47 h on a single RTX PRO 6000): evaluation return **0.829** with **0/40 failed clips**.
> These historical results and the existing deployment artifact use the earlier explicit `legacy99`
> observation schema; new training defaults to the paper's 93-dimensional observation. For scale,
> the paper's PPO-in-simulator baseline does not reach return 0.82 within 18 h on up to 8 GPUs.

![SuperMimic G1 tracking LAFAN1 motions](results/supermimic_lafan1_highlight.gif)

*Solid robot: the trained policy simulated in Isaac Lab with MuJoCo-Warp. Blue ghost: the reference
motion. Clips: dance, jumps, fall-and-get-up, sprint.*

Progress and timestamps: [MILESTONES.md](MILESTONES.md).

## Onboard G1 deployment

See [deployment/README.md](deployment/README.md) for the independent x86_64 CPU
ONNX Runtime / SDK2 controller, checkpoint/reference export, parity checks and
isolated DDS + MuJoCo simulation. It defaults to monitor-only and is **not yet
hardware-qualified**. A successful simulation evaluation is not a safe-to-deploy
claim; the deployment guide lists the remaining physical validation gates.

For standalone ONNX-to-MuJoCo visualization with runtime motion selection,
reference overlay and video recording (no DDS required), see
[deployment/docs/SIM2SIM.md](deployment/docs/SIM2SIM.md).

For Pico teleoperation, start with the dual-terminal commands in the
[deployment Pico quick start](deployment/README.md#pico-quick-start).

## Layout

| Path | What |
|---|---|
| `IsaacLab/` | Isaac Lab `main` @ 46d6cc3 (VERSION 3.0.0), unmodified — cloned by `tools/setup.sh`, not tracked |
| `docker/` | `Dockerfile`: `supermimic:latest` = `isaac-lab-kitless:main-46d6cc3` (built from `IsaacLab/docker/Dockerfile.kitless`) + tmux, ffmpeg, gcc (for `torch.compile`); `run_container.sh` |
| `data/` | not tracked; `tools/download_data.sh` fetches LAFAN1 G1 retargets (HF `lvhaidong/LAFAN1_Retargeting_Dataset`) and the G1 URDF/meshes, then builds `g1_29dof.xml` (MJCF) and the USD |
| `supermimic/` | implementation (see below) |
| `tools/` | setup, asset conversion, tests, benchmark, plotting, rendering, failure analysis |
| `logs/<run>/` | not tracked: `train_log.csv`, `eval.csv`, checkpoints, stdout |
| `results/` | success curve and highlight GIF (full videos are rendered locally with `tools/render.py`) |

## Setup

Neither Isaac Lab nor any data is included in this repository; the steps below fetch them.

**Requirements:** Linux, an NVIDIA GPU (tested: RTX PRO 6000 Blackwell, driver 580 / CUDA 13),
Docker with the NVIDIA Container Toolkit (`docker run --gpus` must work), ~20 GB of disk for the
images and ~0.2 GB for the data — or, instead of Docker, a working driver and uv for the host
environment in step 1b.

Physics: Newton with the MuJoCo-Warp solver (`NewtonCfg(MJWarpSolverCfg(...))`), no Kit, no PhysX;
50 Hz control, 4 substeps of 5 ms, implicitfast integrator, MuJoCo collision pipeline.

### 1. Isaac Lab (kit-less Docker image)

The code runs against Isaac Lab 3 `main` at commit
[`46d6cc3`](https://github.com/isaac-sim/IsaacLab/commit/46d6cc3d7b115906fad12efd372fbf69f4e3d3ed)
(VERSION 3.0.0), unmodified, inside Isaac Lab's **kit-less** image (no Isaac Sim / Kit, no PhysX).
Newer `main` commits may work but are untested.

```bash
tools/setup.sh
```

which is equivalent to:

```bash
git clone https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout 46d6cc3d7b115906fad12efd372fbf69f4e3d3ed
(cd IsaacLab && docker build -f docker/Dockerfile.kitless -t isaac-lab-kitless:main-46d6cc3 .)
docker build -t supermimic:latest docker/     # + tmux, ffmpeg, gcc, NVIDIA EGL vendor file
```

Then start the long-lived container (repository mounted at `/workspace/supermimic`):

```bash
docker/run_container.sh 0 128g     # GPU index 0, 128 GB memory cap
```

### 1b. Alternative: the same environment on the host with uv

The image above *is* a uv project: `IsaacLab/docker/Dockerfile.kitless` runs
`uv sync --frozen --extra all --extra importers` inside the pinned checkout, which yields a Python
3.12 environment (torch 2.11.0/cu130, newton, warp-lang 1.17.0, mujoco 3.15, isaaclab 3.0.0). The
identical environment can be built without Docker (needs a working NVIDIA driver, uv >= 0.12 and
~10 GB of disk):

```bash
tools/setup_uv.sh                                  # clone + checkout 46d6cc3, uv sync -> .venv
.venv/bin/python supermimic/train.py --log_dir logs/lafan1_main
```

`tools/setup_uv.sh` keeps Isaac Lab as the project that owns the lock (that is what makes
`--frozen` reproduce the image exactly) and only redirects the environment's location to
`<repo>/.venv` with `UV_PROJECT_ENVIRONMENT`. Run commands from the repository root: the code is
used in place, not installed. MuJoCo, pillow and matplotlib are already in the Isaac Lab lock. Both
`tools/setup_uv.sh` and the SuperMimic Dockerfile additionally install SwanLab from
`docker/requirements.txt` for experiment logging; a `uv sync --frozen` in `IsaacLab/` uninstalls it
again, so re-run `tools/setup_uv.sh` after syncing rather than syncing by hand.
For `tools/render.py`, install
`libegl1 libgl1 libopengl0` and `ffmpeg`; to keep the build caches next to the repository like
`run_container.sh` does:

```bash
export WARP_CACHE_PATH=$PWD/.cache/warp TORCHINDUCTOR_CACHE_DIR=$PWD/.cache/inductor MPLCONFIGDIR=/tmp/mpl
```

`.venv` is the only Python environment in the repository. The analysis tools that do not import
`isaaclab` (`tools/plot.py`, `tools/render.py`, `tools/analyze_failure.py`,
`tools/urdf_to_mjcf.py`, `supermimic/kinematics.py`) run in it as well, because the Isaac Lab lock
already pins matplotlib, pillow and mujoco:

```bash
.venv/bin/python tools/plot.py logs/lafan1_main --out results/success_curve.png
```

Do not run a bare `uv sync` at the repository root: the root deliberately has no `pyproject.toml`,
so `.venv` is owned by `tools/setup_uv.sh` and a stray sync cannot replace the Isaac Lab stack.

### 2. Data: LAFAN1 motions and the G1 model

| What | Source | License | Goes to |
|---|---|---|---|
| 40 LAFAN1 clips retargeted to the 29-DoF G1 (30 fps CSV: root pos, root quat xyzw, 29 joint angles) | HF [`lvhaidong/LAFAN1_Retargeting_Dataset`](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset), folder `g1/` | CC BY-NC-ND 4.0 (Ubisoft La Forge) | `data/lafan1_g1/*.csv` |
| G1 description `g1_29dof_rev_1_0.urdf` + meshes (the model the clips were retargeted to) | same dataset, folder `robot_description/g1/` | BSD-3-Clause (Unitree) | `data/g1_description/` |

With the container from step 1 running:

```bash
tools/download_data.sh
```

It downloads both, then converts the robot inside the container:
`tools/urdf_to_mjcf.py` compiles the URDF into `data/g1_description/g1_29dof.xml` (free-floating
pelvis), and `tools/mjcf_to_usd.py` converts that MJCF to `data/g1_usd/g1_29dof/g1_29dof.usda`,
which Isaac Lab spawns. The conversion is offline because the kit-less importers cannot run inside
an Isaac Lab process (see Deviations). Expected result:

```
data/
├── lafan1_g1/                  40 CSVs (dance, fallAndGetUp, fight, jumps, run, sprint, walk)
├── g1_description/
│   ├── g1_29dof_rev_1_0.urdf
│   ├── g1_29dof.xml            generated MJCF
│   └── meshes/*.STL            38 meshes
└── g1_usd/g1_29dof/            generated USD (+ payloads/)
```

Check: `ls data/lafan1_g1 | wc -l` prints `40`, and the clips total 264,705 frames at 30 fps
(2.45 h). `tools/test_env.py` checks the converted robot against the reference motions (FK vs.
simulator should agree to ~1e-6):

```bash
docker exec supermimic python tools/test_env.py
```

## Usage

```bash
# For a direct run, identify both the motion tree and its verified source sampling rate.
.venv/bin/python supermimic/train.py --log_dir logs/lafan1_main \
  --motion_dir data/lafan1_g1 --source-fps 30

CPUS=0-23 ./run_train.sh lafan1_main          # training in tmux session 'lafan1_main' (optional CPU pinning)
docker exec -it supermimic tmux attach -t lafan1_main
docker exec supermimic tmux new -d -s eval_main "cd /workspace/supermimic && python supermimic/evaluate.py --run_dir logs/lafan1_main --watch --motion_dir data/lafan1_g1"
docker exec supermimic python tools/plot.py logs/lafan1_main --out results/success_curve.png
docker exec supermimic python supermimic/evaluate.py --run_dir logs/lafan1_main --ckpt logs/lafan1_main/ckpt_014000.pt --motion_dir data/lafan1_g1 --record traj.npz
docker exec supermimic python tools/render.py traj.npz out.mp4 --clips dance2_subject1 --seconds 10
```

Pass `--motion_dir` explicitly when using another dataset layout; the program does not infer the
motion dataset or its provenance from a checkpoint. Training also accepts explicit `--source-fps 30`.
Deployment tools spell the analogous option `--src-fps 30`; verify it for the selected source rather
than treating a directory name as proof of provenance or sampling rate.

The first iterations are slow while `torch.compile` builds its kernels (cached in `.cache/`).
Checkpoints are written every 2000 iterations to `logs/<run>/`; the eval watcher scores each on all
40 clips and appends to `logs/<run>/eval.csv`.

### SwanLab experiment logging

Training and evaluation log to SwanLab **by default**, using workspace `relliant` and project
`supermimic_g1`. Existing CSV logs and checkpoints are unchanged. Training uploads the CLI
configuration and all CSV metrics under `train/` at `--log_every` intervals (default: 50
iterations): world-model/policy/critic losses, rewards, episode statistics, gradient norm,
imagined survival, learning rate, simulator steps, wall time and throughput. Evaluation uploads
normalized returns, failed-clip count, success rate and per-clip returns under `eval/`, using
the checkpoint iteration as the step.

For an existing host environment, install the new dependency and log in once with a SwanLab
account that has write access to `relliant`:

```bash
uv pip install --python .venv/bin/python -r docker/requirements.txt
.venv/bin/swanlab login
.venv/bin/python supermimic/train.py --log_dir logs/lafan1_main
```

For Docker, rebuild the SuperMimic image and recreate the container before using it (a running
container does not pick up a rebuilt image), then run `docker exec -it supermimic swanlab login`.
For unattended jobs, inject `SWANLAB_API_KEY` into the **training/evaluation process environment**
through your secret manager; do not commit API keys. Host environment variables are not
automatically forwarded through `docker exec` or into an existing tmux server.

By default, the experiment name is the basename of `--log_dir` (e.g. `lafan1_main`). The
independent evaluator uses `<run>-eval` in a separate experiment so it can run alongside
training without sharing a writer. Local SwanLab files are kept under
`logs/<run>/swanlab/{training,evaluation}/`.

Both entry points accept `--swanlab_workspace`, `--swanlab_project`, `--swanlab_name`,
`--swanlab_mode {online,offline,disabled}` and `--swanlab_run_id`:

```bash
# No network/login required: keep SwanLab data locally for later synchronization.
.venv/bin/python supermimic/train.py --log_dir logs/local_run --swanlab_mode offline

# CSV-only logging; SwanLab does not need to be installed.
.venv/bin/python supermimic/train.py --log_dir logs/csv_run --swanlab_mode disabled

# Resume both model state and a previous SwanLab experiment (use its ID from the dashboard).
.venv/bin/python supermimic/train.py --log_dir logs/lafan1_main \
  --resume logs/lafan1_main/last.pt --swanlab_run_id YOUR_TRAINING_EXPERIMENT_ID
```

Checkpoint resume alone creates a new SwanLab experiment. To continue an evaluator's experiment,
pass its own `--swanlab_run_id`; do not reuse the training experiment ID for concurrent evaluation.
The evaluation watcher only uploads newly evaluated checkpoints, not rows already in `eval.csv`.

## Result (LAFAN1, 40 clips, one RTX PRO 6000 Blackwell)

Historical `legacy99` run: evaluation return 0.824 at 1.24 h of training (paper: 0.82 at 1.2 h on
an H100) and 0.829 with **0/40 failed clips** at 1.47 h (iteration 14000). These numbers are not a
reported result for the new default `paper93` schema.

![success curve](results/success_curve.png)

## Implementation (paper section -> file)

* G1 29-DoF, BeyondMimic actuators (10 Hz natural frequency, damping ratio 2, motor armatures,
  action scale 0.25·τmax/Kp) — `supermimic/robot.py`.
* Reference library: 30 -> 50 Hz resampling, finite-difference velocities, FK of 14 tracked bodies,
  1 s bins — `supermimic/motion.py`, differentiable torch FK `supermimic/kinematics.py`
  (matches the simulator's link poses/velocities to 1e-6).
* MDP (App. A): default `paper93` observation (q−q0, q̇, IMU ω, projected gravity, a_{t−1};
  10-frame history = 930 values; Table A.1 noise), with `legacy99` available explicitly for old
  checkpoints; K=10 future reference frames as the goal, BeyondMimic tracking reward without the
  self-collision term and joint-limit weight −2, termination |e_z|>0.25 m or e_tilt>0.8, sim context
  ξ = (friction U[0.3,1.2], joint offsets U[±0.01], torso CoM offset) — `supermimic/mdp.py`.
* Simulator wrapper with return-based reset sampling (50% uniform / 40% softmax(−25 G_b/G_max) /
  10% past-softmax) — `supermimic/env.py`.
* World model f_ω: MLP(2048,2048,2048) on heading-invariant state features + action + ξ, predicting
  frame-local increments; fit on k=8-step autoregressive windows (Eq. 1); analytic reward,
  observation and termination heads — `supermimic/networks.py`, `supermimic/train.py`.
* Policy: motion encoder MLP(2048,1024,512,256)->z∈R^32 (tanh), shared decoder
  MLP(2048,1024,512,256); critic MLP(256,128). BPTT over H=32 imagined steps from replay-buffer
  states with a soft survival weight and critic bootstrap (Eq. 2); critic on GAE(λ=0.95) targets
  (Eq. 3), 5 epochs × 4 minibatches.
* Hyperparameters as Table A.5: 4096 envs, buffer 1000 steps/env, action noise N(0, 0.1²),
  UTD 0.4 (2.5 vectorized sim steps per iteration), 10 WM batches of 2048 windows per iteration,
  4096 imagined rollouts, Adam lr 2e-4 (policy β=(0.9,0.95)), cosine decay to 0.03× over 250k
  iterations within a formal 320k-iteration run, grad clip 1.0 (+ element-wise 0.1 for the policy),
  γ=0.99.
* Evaluation (App. F.1): each clip once from its first frame, friction 1.0, no DR/noise,
  deterministic policy; failure = training termination — `supermimic/evaluate.py`.

## Deviations / choices not specified by the paper

* **Self-collisions disabled** in the simulator (speed); robot–ground contacts use the URDF's
  convex mesh hulls and foot spheres.
* The default is FP32 with TF32 CUDA matmuls, matching the paper. Optional `--amp bf16` applies bf16
  autocast to MLP matmuls while state integration, FK and rewards remain fp32.
* Reward, observation and termination heads are **analytic** (allowed by §3.2); termination in
  imagination is a sigmoid-softened version of the hard thresholds.
* `paper93` is the default observation schema. `legacy99` additionally appends the 6D reference root
  orientation and exists for old checkpoints and the current schema-v1 deployment artifact.
* Joint world-model/policy/critic updates start as soon as replay contains at least the 8-step
  world-model window; there is no separate 64-step collection or 500-iteration WM-only phase.
* Torso-CoM, friction and joint offsets are resampled per episode. Episodes time out after 10 s or at
  the clip end (bootstrapped, not terminal).
* Do not run under a virtual-memory `ulimit -v`: Isaac Lab + Warp reserve ~430 GB of *virtual*
  address space (CUDA VA reservations; RSS ~3 GB) and Warp's CUDA-graph capture needs its mempool,
  which cannot initialize under such a limit. Cap memory with the container's cgroup
  (`--memory`) instead. Rootless docker ignores `--cpuset-cpus`; pin CPUs with `taskset`
  (`CPUS=...` in `run_train.sh`).
* Asset import: the kit-less URDF/MJCF importers fail inside a running Isaac Lab process
  (`PhysxJointAPI` schema not registered), so the USD is converted once, offline, by
  `tools/mjcf_to_usd.py` (registers the importer's schema plugin first) and spawned with
  `UsdFileCfg(variants={"Physics": "mujoco"})`.

## Attribution and licenses

* Method: Q. Liao, Y. Shao, J. Long, K. Zakka, R. Horowitz, P. Abbeel, K. Sreenath,
  *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*,
  CoRL 2026, arXiv:2610.28480. This code is an independent re-implementation, not affiliated with
  the authors.
* Isaac Lab (BSD-3-Clause), Newton and MuJoCo-Warp (Apache-2.0) are used unmodified.
* LAFAN1 motions (Ubisoft La Forge): CC BY-NC-ND 4.0; G1 retargets and description by Unitree
  (BSD-3-Clause). The motion data is not redistributed here; the demo GIF shows the
  reference motions for illustration only and is not covered by this repository's MIT license.

## License

The code in this repository is released under the [MIT License](LICENSE).

Copyright (c) 2026 ETH Zurich, Chong Zhang.
