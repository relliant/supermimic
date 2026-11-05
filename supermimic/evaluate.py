"""Checkpoint evaluation (paper Appendix F.1) on all motions of the library.

Each motion plays once from its first frame with friction 1.0, no domain randomization, no
observation or action noise. A motion fails if the rollout triggers the training termination.
Normalized return is the undiscounted reward sum divided by its maximum attainable value.

Run as a watcher: ``python supermimic/evaluate.py --run_dir logs/<run> --watch``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaaclab.app import add_launcher_args, launch_simulation

from supermimic.tracking import add_swanlab_args, track_experiment

parser = argparse.ArgumentParser()
parser.add_argument("--run_dir", type=str, required=True)
parser.add_argument("--watch", action="store_true")
parser.add_argument("--ckpt", type=str, default=None, help="evaluate one checkpoint")
parser.add_argument("--record", type=str, default=None, help="save trajectories (npz) for rendering")
parser.add_argument("--motion_dir", type=str, default=os.path.join(REPO, "data", "lafan1_g1"))
parser.add_argument("--source-fps", type=float, default=None,
                    help="source motion rate; defaults to checkpoint args.source_fps, then historical 30 Hz")
parser.add_argument("--reference-cache-device", default="cpu",
                    help="body reference cache location: cpu, same, or cuda:N")
parser.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint")
add_swanlab_args(parser)
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np
import torch

import supermimic.networks as networks
from supermimic.checkpoint import resolve_checkpoint_contract
from supermimic.env import TrackingSim, make_sim
from supermimic.kinematics import G1Kinematics
from supermimic.mdp import MAX_STEP_REWARD, MDP
from supermimic.motion import MotionLib
from supermimic.networks import Policy
from supermimic.robot import default_joint_pos_list
from supermimic.train_config import validate_reference_cache_device

HISTORICAL_SOURCE_FPS = 30.0


def resolve_source_fps(checkpoint: dict | None, override: float | None = None) -> float:
    """Resolve source sampling rate without guessing from the motion directory."""
    value = override
    if value is None:
        arguments = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
        value = arguments.get("source_fps", HISTORICAL_SOURCE_FPS) if isinstance(arguments, dict) else HISTORICAL_SOURCE_FPS
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        origin = "--source-fps" if override is not None else "checkpoint args.source_fps"
        raise ValueError(f"{origin} must be a finite positive number")
    return float(value)


torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda:0"
kin = G1Kinematics(dev)


@torch.no_grad()
def evaluate(env: TrackingSim, mdp: MDP, ck: dict, record: str | None = None) -> dict:
    contract = resolve_checkpoint_contract(ck)
    a_ = ck["args"]
    K, Hh = contract.goal_frames, contract.hist
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    pi = Policy(contract.obs_dim, 73 * K, hist=Hh).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    ids = torch.arange(C, device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(ids, motion.clip_start.clone())
    clip_end = motion.clip_end.clone()
    ret = torch.zeros(C, device=dev)
    steps = torch.zeros(C, device=dev)
    hist = None
    traj = {"root_p": [], "root_quat": [], "q": [], "f": [], "alive": []}
    while not bool(env.done_eval.all()):
        S = env.state()
        o = mdp.obs(S, env.a_prev, env.xi, env.f)
        hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        a = pi(hist, motion.goal(env.f, K))
        alive = ~env.done_eval.clone()
        if record:
            from supermimic.rotations import mat_to_quat

            traj["root_p"].append(S[0].cpu()), traj["root_quat"].append(mat_to_quat(S[1]).cpu())
            traj["q"].append(S[4].cpu()), traj["f"].append(env.f.cpu()), traj["alive"].append(alive.cpu())
        out = env.step(a)
        ret += torch.where(alive, out["r"], 0.0)
        steps += alive.float()
        env.f = torch.minimum(env.f, clip_end - 1)  # finished clips keep stepping; keep f+1 in range
    norm = ret / ((motion.clip_len - 1).float() * MAX_STEP_REWARD)
    res = {
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / ((motion.clip_len - 1).sum() * MAX_STEP_REWARD)).item(),
        "n_failed": int(env.failed_eval.sum().item()),
        "failed": [motion.names[i] for i in env.failed_eval.nonzero().flatten().tolist()],
        "per_clip": {motion.names[i]: round(norm[i].item(), 4) for i in range(C)},
    }
    if record:
        np.savez_compressed(record, names=np.array(motion.names), **{k: torch.stack(v).numpy() for k, v in traj.items()},
                            ref_root_p=motion.root_p.cpu().numpy(), ref_root_R=motion.root_R.cpu().numpy(), ref_q=motion.q.cpu().numpy(),
                            clip_start=motion.clip_start.cpu().numpy(), clip_len=motion.clip_len.cpu().numpy())  # fmt: skip
    return res


def require_matching_source_fps(checkpoint: dict, active_fps: float, override: float | None) -> None:
    """Reject watcher checkpoints that require a differently resampled motion library."""
    if override is not None:
        return
    checkpoint_fps = resolve_source_fps(checkpoint)
    if checkpoint_fps != active_fps:
        raise ValueError(
            f"checkpoint source_fps={checkpoint_fps:g} conflicts with active motion library "
            f"source_fps={active_fps:g}; use one rate per evaluator or pass --source-fps explicitly"
        )


def log_evaluation(tracking_run, result: dict, checkpoint: dict) -> None:
    if tracking_run is None:
        return
    metrics = {
        "eval/norm_return": result["norm_return"],
        "eval/norm_return_framew": result["norm_return_framew"],
        "eval/n_failed": result["n_failed"],
        "eval/success_rate": 1 - result["n_failed"] / C,
        "eval/train_wall_h": checkpoint["wall_time"] / 3600,
        "eval/sim_steps": checkpoint["sim_steps"],
    }
    metrics.update({f"eval/per_clip/{name}": value for name, value in result["per_clip"].items()})
    tracking_run.log(metrics, step=checkpoint["iteration"])


initial_checkpoint = torch.load(args.ckpt, map_location=dev) if args.ckpt else None
initial_paths = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt"))) if not args.ckpt else []
if initial_checkpoint is None and initial_paths:
    initial_checkpoint = torch.load(initial_paths[0], map_location="cpu")
source_fps = resolve_source_fps(initial_checkpoint, args.source_fps)
validate_reference_cache_device(args.reference_cache_device)
motion = MotionLib.from_dir(args.motion_dir, kin, dev, src_fps=source_fps,
                            reference_cache_device=args.reference_cache_device)
C = len(motion.names)

sim_cfg = make_sim(dev, args)
with track_experiment(args, log_dir=args.run_dir, job_type="evaluation") as tracking_run, launch_simulation(sim_cfg, args):
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev))
    env = TrackingSim(sim_cfg, C, motion, mdp, eval_mode=True)
    if args.ckpt:
        ck = initial_checkpoint
        contract = resolve_checkpoint_contract(ck)
        mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev), observation_schema=contract.schema)
        env.mdp = mdp
        res = evaluate(env, mdp, ck, args.record)
        log_evaluation(tracking_run, res, ck)
        print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
        sys.exit(0)
    out_csv = os.path.join(args.run_dir, "eval.csv")
    done = set()
    if os.path.exists(out_csv):
        done = {int(l.split(",")[0]) for l in open(out_csv).read().strip().splitlines()[1:]}
    else:
        open(out_csv, "w").write("iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed\n")
    while True:
        ckpts = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))
        todo = [c for c in ckpts if int(os.path.basename(c)[5:11]) not in done]
        todo = [c for c in todo if (int(os.path.basename(c)[5:11]) // 2000) % args.every == 0]
        for c in todo:
            it = int(os.path.basename(c)[5:11])
            ck = torch.load(c, map_location=dev)
            require_matching_source_fps(ck, source_fps, args.source_fps)
            t0 = time.time()
            contract = resolve_checkpoint_contract(ck)
            mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev), observation_schema=contract.schema)
            env.mdp = mdp
            res = evaluate(env, mdp, ck)
            line = f"{it},{ck['wall_time'] / 3600:.4f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['norm_return']:.4f},{res['norm_return_framew']:.4f},{res['n_failed']},{'|'.join(res['failed'])}\n"
            open(out_csv, "a").write(line)
            json.dump(res, open(c.replace(".pt", "_eval.json"), "w"), indent=1)
            log_evaluation(tracking_run, res, ck)
            print(f"[eval] it {it} ({ck['wall_time'] / 3600:.2f} h): norm return {res['norm_return']:.4f}, failed {res['n_failed']}/{C} ({time.time() - t0:.0f}s)", flush=True)
            done.add(it)
        if not args.watch:
            break
        time.sleep(60)
