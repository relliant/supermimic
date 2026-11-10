"""Importable, simulator-free validation helpers for training configuration and output safety."""

from __future__ import annotations

import csv
import math
import os


LOG_COLUMNS = ("iteration", "wall_h", "sim_steps", "wm_loss", "wm_err8", "pi_loss", "v_loss", "imag_rew",
               "pi_gradnorm", "imag_survival", "sim_rew", "ep_len", "ep_ret_norm", "term_frac", "it_per_s", "lr",
               "replay_steps", "updates_ready", "policy_updates")
OBSERVATION_DIMS = {"paper93": 93, "legacy99": 99}


def validate_reference_cache_device(value: str) -> str:
    """Validate the CLI spelling; MotionLib performs runtime availability checks."""
    if value in ("cpu", "same"):
        return value
    if value.startswith("cuda:") and value[5:].isdigit():
        return value
    raise ValueError("--reference-cache-device must be cpu, same, or cuda:N")


def validate_run(args, resume_iteration: int = 0, step_acc: float = 0.0) -> tuple[str, str]:
    """Validate numeric settings and output safety before simulator or dataset allocation."""
    positive_ints = ("num_envs", "iterations", "buffer_steps", "horizon", "goal_frames", "hist", "wm_window",
                     "wm_batches", "wm_batch", "pi_batch", "critic_epochs", "critic_minibatches", "lr_decay_iters",
                     "ckpt_every", "log_every")
    for name in positive_ints:
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in ("utd", "source_fps", "lr", "gamma", "lam", "action_noise"):
        value = getattr(args, name)
        if not math.isfinite(value):
            raise ValueError(f"--{name.replace('_', '-')} must be finite")
    if args.utd <= 0 or args.source_fps <= 0 or args.lr <= 0:
        raise ValueError("--utd, --source-fps, and --lr must be positive")
    if args.buffer_steps < args.wm_window:
        raise ValueError("--buffer_steps must be at least --wm_window")
    if not 0 < args.gamma < 1 or not 0 <= args.lam <= 1 or args.action_noise < 0:
        raise ValueError("require 0 < --gamma < 1, 0 <= --lam <= 1, and nonnegative --action-noise")
    if args.pi_batch * args.horizon < args.critic_minibatches:
        raise ValueError("--critic-minibatches exceeds the imagined critic sample count")
    validate_reference_cache_device(getattr(args, "reference_cache_device", "cpu"))
    if resume_iteration < 0 or resume_iteration > args.iterations:
        raise ValueError("Resume checkpoint iteration is outside the requested training range")
    if not math.isfinite(step_acc) or not 0 <= step_acc < 1:
        raise ValueError("Resume checkpoint has invalid step_acc")

    log_dir = os.path.abspath(args.log_dir)
    log_path = os.path.join(log_dir, "train_log.csv")
    if os.path.isdir(log_dir):
        # Cluster wrappers open stdout.log through tee before Python starts. It is not run state.
        entries = [name for name in os.listdir(log_dir) if name != "stdout.log"]
        if not args.resume and entries:
            raise ValueError("Fresh training requires an empty --log_dir; select a new directory or explicitly resume")
        if args.resume and os.path.exists(log_path) and os.path.getsize(log_path):
            with open(log_path, newline="") as stream:
                rows = list(csv.reader(stream))
            if not rows or tuple(rows[0]) != LOG_COLUMNS:
                raise ValueError("Existing training log has a different schema; select a new --log_dir for resume")
            data_rows = [row for row in rows[1:] if row]
            try:
                last_iteration = int(data_rows[-1][0]) if data_rows else 0
            except (ValueError, IndexError) as exc:
                raise ValueError("Existing training log has an invalid final iteration") from exc
            if last_iteration != resume_iteration:
                raise ValueError(f"Training log ends at iteration {last_iteration}, but checkpoint is at {resume_iteration}")
        elif args.resume and entries and not os.path.exists(log_path):
            raise ValueError("Nonempty resume --log_dir has no train_log.csv; use a new directory")
    elif os.path.exists(log_dir):
        raise ValueError("--log_dir must be a directory")
    return log_dir, log_path
