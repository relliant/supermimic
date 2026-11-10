"""Offline readiness check for the onboard twin and controller.

Two failures are expensive to discover late: a missing offscreen GL backend (only
the first render reveals it) and a missing ONNX Runtime or policy (only the first
inference reveals it). This module exercises both without touching the robot.

Nothing here creates a DDS participant, opens a Redis connection, or constructs a
command publisher, so it is safe to run on a powered robot before any transport
work. Importing `cyclonedds` and `unitree_sdk2py` is deliberate: it proves the
native libraries resolve, which is the part most likely to be broken after a
reinstall, and it has no network side effect.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import platform
from pathlib import Path
import sys
import time

OK = "ok"
WARN = "warn"
FAIL = "fail"

# Below this mean pixel value a rendered frame is treated as black, which happens
# when the GL context exists but nothing was actually drawn.
MINIMUM_MEAN_BRIGHTNESS = 1.0


@dataclass(frozen=True)
class Check:
    """One preflight result; `status` is `ok`, `warn` or `fail`."""

    name: str
    status: str
    detail: str


def _ok(name: str, detail: str) -> Check:
    return Check(name, OK, detail)


def _warn(name: str, detail: str) -> Check:
    return Check(name, WARN, detail)


def _fail(name: str, detail: str) -> Check:
    return Check(name, FAIL, detail)


def all_passed(checks: list[Check]) -> bool:
    """A warning never blocks bring-up; only a failure does."""
    return not any(check.status == FAIL for check in checks)


def format_report(checks: list[Check]) -> str:
    """Fixed-width, ASCII-only report so it survives any terminal."""
    width = max(len(check.name) for check in checks) if checks else 0
    lines = [f"[{check.status.upper():4}] {check.name.ljust(width)}  {check.detail}"
             for check in checks]
    failures = sum(1 for check in checks if check.status == FAIL)
    warnings = sum(1 for check in checks if check.status == WARN)
    verdict = ("READY" if not failures else f"NOT READY ({failures} failure(s))")
    lines.append(f"{verdict}; {warnings} warning(s)")
    return "\n".join(lines)


def _check_platform() -> Check:
    backend = os.environ.get("MUJOCO_GL", "<unset>")
    return _ok(
        "platform",
        f"{platform.machine()} python {sys.version.split()[0]} MUJOCO_GL={backend}",
    )


def _check_assets(mjcf: Path, policy: Path | None) -> list[Check]:
    checks: list[Check] = []
    if not mjcf.is_file():
        checks.append(_fail("mjcf", f"not found: {mjcf}"))
        return checks
    meshes = mjcf.parent / "meshes"
    mesh_files = sorted(meshes.glob("*.STL")) + sorted(meshes.glob("*.stl"))
    if not mesh_files:
        # MuJoCo reports missing meshes only while compiling, so catch it here.
        checks.append(_fail("meshes", f"no STL files under {meshes}"))
    else:
        checks.append(_ok("meshes", f"{len(mesh_files)} STL files under {meshes}"))
    checks.append(_ok("mjcf", f"{mjcf} ({mjcf.stat().st_size // 1024} KiB)"))
    if policy is not None:
        if policy.is_file():
            checks.append(_ok("policy", f"{policy} ({policy.stat().st_size // 1024} KiB)"))
        else:
            checks.append(_fail("policy", f"not found: {policy}"))
    return checks


def _check_module(name: str, attribute: str) -> Check:
    """Import one dependency and report its version, without network effects."""
    try:
        module = __import__(name, fromlist=["_"])
    except Exception as error:  # noqa: BLE001 - report the real import failure
        return _fail(name, f"{type(error).__name__}: {error}")
    version = getattr(module, attribute, None)
    return _ok(name, f"version {version}" if version else "imported")


def _check_torch() -> Check:
    """The shared observation/goal builders are torch code, so this is required."""
    try:
        import torch
    except Exception as error:  # noqa: BLE001
        return _fail("torch", f"{type(error).__name__}: {error}")
    threads = torch.get_num_threads()
    return _ok("torch", f"version {torch.__version__}, default threads {threads}")


def _check_contract(mjcf: Path) -> list[Check]:
    """Compile the MJCF through the same path the runtime uses."""
    checks: list[Check] = []
    try:
        from deployment.common.contract import robot_parameters

        parameters = robot_parameters(mjcf)
    except Exception as error:  # noqa: BLE001
        checks.append(_fail("contract", f"{type(error).__name__}: {error}"))
        return checks
    checks.append(_ok("contract", f"{len(parameters['joint_names'])} named joints"))
    return checks


def _check_model_and_render(mjcf: Path, *, render: bool, width: int,
                            height: int) -> list[Check]:
    """Build the display model and, optionally, draw one offscreen frame."""
    checks: list[Check] = []
    try:
        from deployment.robot.twin import KinematicTwin

        twin = KinematicTwin(mjcf, width=width, height=height)
    except Exception as error:  # noqa: BLE001
        checks.append(_fail("model", f"{type(error).__name__}: {error}"))
        return checks
    checks.append(_ok("model", f"nq={twin.model.nq} nv={twin.model.nv} "
                              f"bodies={twin.model.nbody}"))
    try:
        if render:
            # Deliberately the real offscreen path, so a missing EGL/GL surface
            # surfaces here instead of on the first twin frame.
            image = twin.render(show_ghosts=False)
            mean = float(image.mean())
            if mean < MINIMUM_MEAN_BRIGHTNESS:
                checks.append(_fail("render", f"frame is black (mean {mean:.2f})"))
            else:
                from deployment.robot.twin import encode_jpeg

                encoded = encode_jpeg(image)
                checks.append(_ok("render", f"{image.shape[1]}x{image.shape[0]} "
                                            f"mean {mean:.1f}, {len(encoded)} B jpeg"))
        else:
            checks.append(_warn("render", "skipped (--check-no-render)"))
    except Exception as error:  # noqa: BLE001 - the message is the whole point
        checks.append(_fail("render", f"{type(error).__name__}: {error}"))
    finally:
        twin.close()
    return checks


def _check_dds() -> list[Check]:
    """Prove the native libraries resolve; create no participant and no reader."""
    checks: list[Check] = []
    try:
        from cyclonedds.domain import DomainParticipant  # noqa: F401

        checks.append(_ok("cyclonedds", "native layer imported"))
    except Exception as error:  # noqa: BLE001
        checks.append(_fail("cyclonedds", f"{type(error).__name__}: {error}"))
        return checks
    try:
        import unitree_sdk2py.core.channel  # noqa: F401
    except Exception as error:  # noqa: BLE001
        checks.append(_fail("unitree_sdk2py", f"{type(error).__name__}: {error}"))
        return checks
    from deployment.robot.lowstate import crc_backend

    backend = crc_backend()
    if backend == "unitree_sdk2py":
        checks.append(_ok("unitree_sdk2py", "channel imported, CRC backend native"))
    else:
        # Correct but far too slow for the 500 Hz writer.
        checks.append(_warn(
            "unitree_sdk2py",
            "channel imported but CRC fell back to python; reinstall with `pip install -e`",
        ))
    return checks


def _check_policy(policy: Path | None) -> list[Check]:
    if policy is None:
        return []
    try:
        import numpy as np

        from deployment.common.contract import ACTION_DIM, GOAL_FRAME_DIM, OBSERVATION_DIMS
        from deployment.simulation.sim2sim import OnnxPolicy

        loaded = OnnxPolicy(policy, allowed_schemas=tuple(OBSERVATION_DIMS))
        # Synthetic inputs exercise the runtime only; no action leaves this process.
        history = np.zeros((loaded.history_length, loaded.observation_dim), dtype=np.float32)
        goal = np.zeros(loaded.goal_frames * GOAL_FRAME_DIM, dtype=np.float32)
        started_at = time.perf_counter()
        action = loaded.infer(history, goal)
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        if action.shape != (ACTION_DIM,) or not np.isfinite(action).all():
            raise ValueError(f"Expected {ACTION_DIM} finite action values, got {action!r}")
    except Exception as error:  # noqa: BLE001
        return [_fail("onnx", f"{type(error).__name__}: {error}")]
    return [_ok("onnx", f"schema={loaded.observation_schema} obs={loaded.observation_dim} "
                        f"H={loaded.history_length} K={loaded.goal_frames} loaded from {policy.name}; "
                        f"finite action, first inference {elapsed_ms:.2f} ms")]


def _check_gains(mjcf: Path, profile: Path | None, policy: Path | None) -> Check:
    try:
        from deployment.robot.gains import ControllerGains

        gains = ControllerGains.load(mjcf, profile, policy_path=policy)
    except Exception as error:  # noqa: BLE001
        return _fail("gains", f"{type(error).__name__}: {error}")
    policy_pin = "verified" if gains.policy_sha256 is not None else "not configured"
    return _ok("gains", f"imu_frame={gains.imu_frame}; policy_sha256 {policy_pin}")


def run_preflight(*, mjcf: str | Path, policy: str | Path | None = None,
                  gains: str | Path | None = None,
                  render: bool = True, width: int = 960, height: int = 540) -> list[Check]:
    """Run every check without touching the robot, the network or Redis."""
    mjcf_path = Path(mjcf).expanduser()
    policy_path = None if policy is None else Path(policy).expanduser()
    gains_path = None if gains is None else Path(gains).expanduser()
    checks: list[Check] = [_check_platform()]
    checks.extend(_check_assets(mjcf_path, policy_path))
    if not mjcf_path.is_file():
        # Everything below needs the model; do not bury a clear failure in noise.
        return checks
    checks.append(_check_module("numpy", "__version__"))
    checks.append(_check_torch())
    checks.append(_check_module("mujoco", "__version__"))
    checks.extend(_check_contract(mjcf_path))
    checks.append(_check_gains(mjcf_path, gains_path, policy_path))
    checks.extend(_check_model_and_render(mjcf_path, render=render,
                                          width=width, height=height))
    checks.append(_check_module("PIL", "__version__"))
    checks.append(_check_module("onnxruntime", "__version__"))
    checks.append(_check_module("redis", "__version__"))
    checks.extend(_check_dds())
    checks.extend(_check_policy(policy_path))
    return checks
