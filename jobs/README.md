# Running SuperMimic on the Mondo H100 cluster

Use the authenticated H100 development pod (`ssh mondo-aliyun-h100`), not the local
desktop's separate md_ak session. No token transfer or new login is needed there.

## Convert SOMA 120 FPS motions

The source `data/g1` CSVs use SOMA's headered Euler format, not MotionLib's quaternion
format. The converter follows the [pinned SOMA exporter](https://github.com/NVIDIA/soma-retargeter/blob/cbdb2b494a2af82137bf9b6f15122d60167281c4/soma_retargeter/io/csv.py):
centimeters to meters, fixed-axis `xyz` Euler degrees to XYZW quaternions, and revolute
joint degrees to radians. It maps joints by name and applies no extra axis rotation.

```bash
python tools/convert_g1_dataset.py /absolute/data/g1 /absolute/data/g1_soma120
# Resume only the same converter-owned directory and conversion settings:
python tools/convert_g1_dataset.py /absolute/data/g1 /absolute/data/g1_soma120 --resume
```

The new output must be a sibling of the source. Original data is never overwritten.
Conversion preserves all 120 FPS rows; training performs the only resampling to 50 Hz.
The converter emits progress and `.conversion-config.json`, `.conversion-receipts.jsonl`,
and `.conversion-summary.json`. The final summary includes exact source/control frame
counts and reference-cache memory estimates. A successful conversion does not prove the
full corpus fits GPU memory: account for FK construction, replay, simulator and BPTT
memory before submitting. Do not silently reduce the dataset or paper batch sizes.

## Reference-cache placement

Training and evaluation default to `--reference-cache-device cpu`; the job templates
also set it explicitly. Root/joint references and frame metadata stay on the training
GPU. Only body FK positions, rotations and velocities live on the cache device, and
selected reference batches are transferred before compiled reward/critic calculations.
Cache placement is runtime configuration, not checkpoint compatibility metadata.

For the converted corpus (51,915,358 control frames), base references occupy about
18.07 GB on the training GPU and body FK occupies about 52.33 GB in host RAM, excluding
clip metadata, parsing/FK workspace, replay, simulation, compilation and BPTT. Loading
preallocates final arrays and fills them by clip/chunk rather than retaining all FK
chunks and concatenating another full copy. Host RAM must cover the cache plus working
headroom within the worker's container limit; development-node RAM is not a guarantee.

Use `--reference-cache-device same` to keep the body cache on the compute device, or
`--reference-cache-device cuda:1` only when a second GPU is actually allocated. These
options do not enable DDP or change data coverage, FP32 reference precision, or batch
sizes. The provided jobs still request **one GPU**. CPU mode trades GPU memory for host
RAM and transfer overhead; it is not a promise of higher throughput or of fitting the
entire training workload. Validate available memory and run the full-dataset GPU smoke
before formal training.

## Current paper93 job templates

`supermimic_h100.yaml` is a fail-closed template, not a directly submit-ready file.
It requests one GPU from `rx-brain.aliyun_sh_h100`. A single shell task runs smoke,
validates its receipt, and only then starts formal training; this does not depend on
platform sibling-task ordering. The standalone smoke and train templates remain available. Because each submitted YAML
has its own content digest, render both the canonical YAML and the selected standalone
YAML with the identical release, run and source FPS. Each standalone job verifies its own
submitted config plus the canonical config; smoke records and training checks the receipt
against the canonical digest. The formal phase runs 320,000
iterations with an explicitly rendered absolute `--motion_dir`,
`--observation-schema paper93`, `--amp none`, and `--utd 0.4`. Evaluation is deliberately
not part of the job: the large dataset size and one-environment-per-motion evaluation
require an explicit later decision.

Create an immutable release under
`/data/nas_ray/home/sia.luo/supermimic/releases/paper93-<UTCstamp>-<sourceprefix>`.
Reuse the prepared environment, data and untouched IsaacLab checkout by symlink; do not
install packages in a worker. Render both `shared_workspace` and every command path,
and supply the converted dataset's absolute path and confirmed 120 FPS explicitly (neither has a default):

Stage a copy first: the config must be inside its source root, at the exact relative
path used by the remote commands. Do not render over the working-tree templates.

```bash
STAGE=$(mktemp -d)
cp -R supermimic tools jobs "$STAGE/"
git rev-parse HEAD > "$STAGE/source-git-head.txt"
git status --porcelain=v1 > "$STAGE/source-git-status.txt"
python tools/cluster_job.py render \
  --root "$STAGE" --template jobs/supermimic_h100.yaml \
  --output "$STAGE/jobs/supermimic_h100.yaml" \
  --release /data/nas_ray/home/sia.luo/supermimic/releases/paper93-<UTCstamp>-<sourceprefix> \
  --run /data/nas_ray/home/sia.luo/experiments/supermimic/g1_paper93_<UTCstamp> \
  --motion-dir /absolute/path/to/converted/g1 \
  --source-fps 120
python tools/cluster_job.py validate-config --config "$STAGE/jobs/supermimic_h100.yaml"
python tools/cluster_job.py verify --root "$STAGE" --config "$STAGE/jobs/supermimic_h100.yaml"
python tools/cluster_job.py fingerprint --root "$STAGE" \
  --config "$STAGE/jobs/supermimic_h100.yaml" > "$STAGE/source-manifest.json"
python tools/cluster_job.py submit --root "$STAGE" \
  --config "$STAGE/jobs/supermimic_h100.yaml" --dry-run
```

Rendering computes the content-only SHA-256 over actual `supermimic/**/*.py`, the helper,
`tools/convert_g1_dataset.py` when present, and normalized rendered config. Git commit/dirty status is recorded separately in the
release manifest and is not trusted as the equality digest. Copy the rendered config
into the release at the same `jobs/...` path before verifying the immutable release.
Never replace the expected digest with a worker-computed value. For standalone execution,
repeat the render command for `jobs/supermimic_h100_smoke.yaml` or
`jobs/supermimic_h100_train.yaml` using the exact same `--release`, `--run`,
`--motion-dir`, and `--source-fps`. Standalone jobs fail closed if their motion path or
FPS differs from the canonical config. Copy both that rendered file and the rendered canonical file into
the release under their original `jobs/` names.

Before smoke, `check-dataset` uses the converter's shared validator to require a complete
120 FPS conversion at the rendered absolute path and verify roots, inventory/counts,
receipt integrity, every output hash, and frame conservation. The smoke uses a fresh run
directory, the same 1,000-step replay capacity as formal training, and UTD 0.4. Updates
start once eight steps are available; it only records its digest-bound
receipt after a replay-ready log row proves actor and critic updates and the checkpoint
proves a paper93 policy. The receipt binds the exact formal config, conversion config and
summary SHA-256 values, smoke run, checkpoint path and checkpoint SHA-256; checkpoint iteration and
policy-update counters must equal the log row. It is immediately revalidated before
formal training. Formal training refuses an existing run. The helper calls the authenticated Central submission API;
it neither accepts nor prints tokens. Remove `--dry-run` only after local rendering,
release sync, and remote verification. Do not submit from this checkout as part of these
preparation steps.

## Historical 2026-10-26 run record

The remainder of this document records job 74284 and its former mutable-checkout
workflow for reproducibility; it is not the submission procedure for the paper93 run.

### Code and environment

- Shared code: `/data/nas_ray/home/sia.luo/supermimic` — the repository root itself, laid out
  exactly like the developer checkout (`<code>/supermimic/`, `<code>/tools/`, `<code>/jobs/`, …).
  There is no commit-named subdirectory and no `code/` level (it used to be
  `.../sia.luo/code/supermimic/a1508d4`). The commit is tracked by Git, not by the path, so a new
  commit does not require a new directory.
- Base commit: `264db00276b29d22ac2dd9ee161c148561740e4a`.
- Runtime changes: `local.patch` in the shared code directory, Git blob
  `1e88207760ebb3eee0fb9d5729f27bb8eb701e59` — the uncommitted diff of the developer checkout
  that the shared directory was synced from, with `jobs/` left out (that directory contains the
  assertions below, so including it would make the hash depend on itself). The diff only touches
  the host setup/data tooling and the deployment tree; training algorithm and hyperparameter
  defaults are unchanged.
- The shared directory is a byte-for-byte copy of the developer checkout's working tree at that
  commit (same files, same Git objects), produced with `tar` because the dev pod has no `rsync`.
  Re-sync it in place after committing locally; the path stays the same across commits, so the
  job YAMLs only need a new base commit and a new `local.patch` hash.
- Environment: `<code>/.venv` at the repository root, built by `tools/setup_uv.sh`, which keeps
  Isaac Lab at `46d6cc3d7b115906fad12efd372fbf69f4e3d3ed` and its frozen uv lock as the project
  and only redirects the environment's location (`UV_PROJECT_ENVIRONMENT`). Any earlier
  `<code>/IsaacLab/.venv` is stale after a code move (its paths are absolute) and has to be
  deleted. Do not move the directory while a job still uses it as `shared_workspace`.
- `tools/setup_uv.sh` is run manually, not by the smoke job. Changes outside `jobs/` change
  the `local.patch` blob hash, so the provenance assertions in the job YAMLs must be updated
  together with that patch.
- `local.patch` is not tracked by Git, so it has to be regenerated in the shared directory after
  a sync, and the resulting blob hash has to match the assertions in the job YAMLs:

  ```bash
  cd /data/nas_ray/home/sia.luo/supermimic
  git diff -- . ':(exclude)jobs' > local.patch
  git hash-object local.patch          # must print 1e88207760ebb3eee0fb9d5729f27bb8eb701e59
  git apply --reverse --check local.patch   # must succeed: the patch is already applied
  ```
- Assets: `<code>/data`; caches: `<code>/.cache` and the user's shared uv cache.
- Formal run output: `/data/nas_ray/home/sia.luo/experiments/supermimic/lafan1_main`.

## Job sequence

`supermimic_h100.yaml` combines the following smoke, training, and evaluation tasks
into one sequential Job. Later tasks remain BLOCKED until their predecessor succeeds.

1. `supermimic_h100_smoke.yaml`: reuse the already configured `<code>/.venv`, prepare assets, check
   FK against the simulator, then run 510 iterations to exercise policy updates
   after the 500-iteration world-model warm-up. Each invocation uses a fresh smoke
   output directory. A successful run writes `<code>/.cache/smoke-passed` containing
   the runtime patch hash.
2. `supermimic_h100_train.yaml`: requires that matching smoke marker, trains for
   20,000 iterations with 4,096 environments on one GPU, then evaluates all
   checkpoints. It refuses to overwrite an existing training log. Target return
   and failure counts are reported separately from execution success.

The jobs do not run `uv sync`, install packages, or change the prepared environment.
Future smoke, training and evaluation tasks explicitly use SwanLab `online` mode.
The worker process must receive `SWANLAB_API_KEY` through the platform's secret
injection mechanism, or have its own accessible SwanLab login. Logging in on the
development pod does not automatically authenticate a separate worker container.
Do not put credentials in Job YAML or Git.

Job 74284 ran offline. On 2026-10-27, the development pod login verified as
`relliant`, and training run `rvw43orm` uploaded successfully (15,747 records):
https://swanlab.cn/@relliant/supermimic_g1/runs/e5wzo34j

Evaluation run `tr4f6bz2` has not uploaded: the following request returned
`Forbidden` with no project READ permission for the current credentials. Resolve
that permission or log in with an authorized account before retrying evaluation
only; do not upload the successful training run again as a new experiment.
The local records remain intact. No training restart is necessary.

```bash
cd /data/nas_ray/home/sia.luo/supermimic
.venv/bin/swanlab verify
.venv/bin/swanlab sync --project supermimic_g1 \
  /data/nas_ray/home/sia.luo/experiments/supermimic/lafan1_main/swanlab/evaluation/run-20261026_160049-tr4f6bz2
```

Both jobs prefer `rx-brain.aliyun_sh_h100`. Do not switch to default merely because
an older local CLI does not recognize dotted queue names. md_ak 2.1.1 on the devpod
has that client-side limitation; its authenticated Central submission helper
accepts the configuration without changing the queue:

```python
from datetime import datetime
from importlib.metadata import version
from md_ai_kit.cli import _read_config_to_dict, _submit_to_central, get_user_id

configuration = _read_config_to_dict("jobs/supermimic_h100.yaml")
configuration["md_ai_kit_version"] = version("md_ai_kit")
configuration["run_id"] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
_submit_to_central(configuration, get_user_id())
```

This uses the same authenticated submission helper as `md_ak submit`; no credentials
are printed, copied, or embedded in configuration.

## Current submission

- Job **74284**, submitted 2026-10-26 at 21:45 UTC+8, uses
  `jobs/supermimic_h100.yaml` with one GPU in `rx-brain.aliyun_sh_h100`.
- Web: https://ak.mondorobotics.com/jobs/74284
- Smoke **88614**, training **88615** and evaluation **88616** all SUCCEEDED.
  The pipeline completed on 2026-10-27 at 00:36 UTC+8.
- Final checkpoint: iteration 20,000, training wall time 2.0177 hours,
  evaluation normalized return 0.8428 and 0/40 failed clips.
- First checkpoint meeting normalized return >= 0.82 with no failed clips:
  iteration 10,000, training wall time 1.0004 hours (return 0.8229).
- Shared code: `/data/nas_ray/home/sia.luo/supermimic`, base commit and runtime patch
  as recorded above. Formal output: `/data/nas_ray/home/sia.luo/experiments/supermimic/lafan1_main`.
- Status: `md_ak detail --job 74284`.
- Logs: `md_ak logs --job 74284 --task-index 0 --tail 12000` (index 1 for training).
- Jobs **73872** and **73867** were stopped before training; no old run is resumed.
- Job **74275** failed before simulation because its YAML used the unsupported
  `--headless` flag. The flag is removed from all tasks; this kit-less launcher defaults
  to no visualizer when none is selected.

The prepared `<code>/.venv` has been checked: torch `2.11.0+cu130`, mujoco `3.15.0`,
warp-lang `1.17.0` and swanlab `0.10.2` import successfully. GPU execution is checked
on the allocated worker by the smoke task, not inferred from the development pod.

The cluster name is not a physical GPU model guarantee. Job 74284's allocated smoke device
reports **NVIDIA L20Z**, 81,559 MiB, compute capability **8.9**, driver **580.105.08**.
This is not an H100 GPU (compute capability 9.0), even though it was assigned from
`rx-brain` in `aliyun_sh_h100`. This run uses the requested cluster and must not be
reported as a physical-H100 performance reproduction.

The CUDA 13 packages need a compatible NVIDIA driver. Driver compatibility,
package-index access, asset conversion and actual GPU execution are verified by
the smoke job rather than assumed from the image name.
