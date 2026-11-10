#!/usr/bin/env python3
"""Fail-closed source provenance and Mondo cluster submission helper."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable

DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_PATTERN = re.compile(r"(?m)^(\s*EXPECTED_SOURCE_DIGEST:\s*)['\"]?[0-9a-fA-F_\-]+['\"]?(\s*(?:#.*)?)$")
NORMALIZED_EXPECTED = "0" * 64
SOURCE_GLOBS = ("supermimic/**/*.py",)
HELPER_PATH = "tools/cluster_job.py"
OPTIONAL_SOURCE_PATHS = ("tools/convert_g1_dataset.py",)
RELEASE_PLACEHOLDER = "__SUPERMIMIC_RELEASE__"
RUN_PLACEHOLDER = "__SUPERMIMIC_RUN__"
MOTION_PLACEHOLDER = "__MOTION_DIR__"
FPS_PLACEHOLDER = "__SOURCE_FPS__"


class ProvenanceError(RuntimeError):
    pass


def _relative_files(root: Path, config: Path) -> list[Path]:
    paths = {path.relative_to(root) for pattern in SOURCE_GLOBS for path in root.glob(pattern) if path.is_file()}
    for source_path in (HELPER_PATH, *OPTIONAL_SOURCE_PATHS):
        if (root / source_path).is_file():
            paths.add(Path(source_path))
    try:
        paths.add(config.resolve().relative_to(root.resolve()))
    except ValueError as exc:
        raise ProvenanceError(f"config must be inside source root: {config}") from exc
    return sorted(paths, key=lambda path: path.as_posix())


def _normalized_config(data: bytes, config: Path) -> bytes:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProvenanceError(f"config is not UTF-8: {config}") from exc
    matches = list(EXPECTED_PATTERN.finditer(text))
    if len(matches) != 1:
        raise ProvenanceError(f"config must define EXPECTED_SOURCE_DIGEST exactly once: {config}")
    return EXPECTED_PATTERN.sub(rf"\g<1>{NORMALIZED_EXPECTED}\g<2>", text).encode()


def source_fingerprint(root: Path, config: Path) -> tuple[str, list[str]]:
    """Hash source bytes and normalized config, independent of Git metadata."""
    root, config = root.resolve(), config.resolve()
    digest = hashlib.sha256()
    files = _relative_files(root, config)
    config_relative = config.relative_to(root)
    for relative in files:
        data = (root / relative).read_bytes()
        if relative == config_relative:
            data = _normalized_config(data, config)
        name = relative.as_posix().encode()
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest(), [path.as_posix() for path in files]


def expected_digest(config: Path) -> str:
    text = config.read_text()
    matches = list(EXPECTED_PATTERN.finditer(text))
    if len(matches) != 1:
        raise ProvenanceError("config must define EXPECTED_SOURCE_DIGEST exactly once")
    value = matches[0].group(0).split(":", 1)[1].split("#", 1)[0].strip().strip("'\"").lower()
    if not DIGEST_PATTERN.fullmatch(value):
        raise ProvenanceError("EXPECTED_SOURCE_DIGEST must be a supplied 64-character SHA-256 digest")
    return value


def verify(root: Path, config: Path, expected: str | None = None) -> tuple[str, list[str]]:
    expected = (expected or expected_digest(config)).lower()
    if not DIGEST_PATTERN.fullmatch(expected):
        raise ProvenanceError("expected digest must be a 64-character lowercase SHA-256 digest")
    actual, files = source_fingerprint(root, config)
    if actual != expected:
        raise ProvenanceError(f"source fingerprint mismatch: expected {expected}, got {actual}")
    return actual, files


def _commands(config: Path) -> str:
    text = config.read_text()
    command_blocks = re.findall(r"(?ms)^\s*cmd:\s*\|\s*\n(.*?)(?=^\s{0,6}- name:|\Z)", text)
    return "\n".join(command_blocks)


def validate_config(config: Path) -> None:
    text = config.read_text()
    commands = _commands(config)
    errors: list[str] = []
    required_top = {
        r"(?m)^cluster:\s*rx-brain\.aliyun_sh_h100\s*$": "cluster must be rx-brain.aliyun_sh_h100",
        r"(?m)^num_gpus:\s*1\s*$": "job must request exactly one GPU",
    }
    for pattern, message in required_top.items():
        if not re.search(pattern, text):
            errors.append(message)
    is_formal = "--iterations 320000" in commands
    if is_formal:
        requirements = {
            "--observation-schema paper93": "formal observation schema must be paper93",
            "--amp none": "formal AMP mode must be none",
            "--utd 0.4": "formal UTD must be 0.4",
        }
        for token, message in requirements.items():
            if token not in commands:
                errors.append(message)
        try:
            motion_dir, _ = _config_training_contract(config)
            if not Path(motion_dir).is_absolute():
                errors.append("formal motion_dir must be absolute")
        except ProvenanceError as exc:
            errors.append(str(exc))
        if "evaluate.py" in commands:
            errors.append("formal job must not automatically evaluate the full dataset")
    if errors:
        raise ProvenanceError("invalid job config: " + "; ".join(errors))


def _finite_updates(log_path: Path) -> tuple[int, float, float, int]:
    with log_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in reversed(rows):
        try:
            iteration = int(row["iteration"])
            pi_loss, v_loss = float(row["pi_loss"]), float(row["v_loss"])
            policy_updates = int(row["policy_updates"])
            updates_ready = row["updates_ready"].lower() in {"1", "true"}
        except (KeyError, TypeError, ValueError):
            continue
        if updates_ready and policy_updates > 0 and math.isfinite(pi_loss) and math.isfinite(v_loss):
            return iteration, pi_loss, v_loss, policy_updates
    raise ProvenanceError(f"no replay-ready finite actor/critic update row in {log_path}")


def _config_training_contract(config: Path) -> tuple[str, float]:
    commands = _commands(config)
    motion_matches = set(re.findall(r"--motion_dir\s+(\S+)", commands))
    fps_matches = set(re.findall(r"--source-fps\s+(\S+)", commands))
    if len(motion_matches) != 1 or len(fps_matches) != 1:
        raise ProvenanceError("config must use one explicit motion_dir and source-fps contract")
    try:
        source_fps = float(fps_matches.pop())
    except ValueError as exc:
        raise ProvenanceError("config source-fps must be numeric") from exc
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ProvenanceError("config source-fps must be positive and finite")
    return motion_matches.pop(), source_fps


def check_contract(config: Path, canonical: Path) -> None:
    if _config_training_contract(config) != _config_training_contract(canonical):
        raise ProvenanceError("submitted and canonical motion_dir/source-fps contracts differ")


def check_dataset(root: Path, motion_dir: Path, source_fps: float) -> dict[str, object]:
    if not motion_dir.is_absolute():
        raise ProvenanceError("motion-dir must be absolute")
    if not math.isclose(source_fps, 120.0, rel_tol=0.0, abs_tol=1e-12):
        raise ProvenanceError("converted dataset source-fps must be 120")
    converter_path = root.resolve() / OPTIONAL_SOURCE_PATHS[0]
    if not converter_path.is_file():
        raise ProvenanceError(f"dataset converter is missing: {converter_path}")
    specification = importlib.util.spec_from_file_location("supermimic_dataset_converter", converter_path)
    if specification is None or specification.loader is None:
        raise ProvenanceError(f"cannot load dataset converter: {converter_path}")
    converter = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(converter)
    try:
        result = converter.validate_completed_dataset(motion_dir, expected_source_fps=120)
    except (OSError, ValueError) as exc:
        raise ProvenanceError(f"invalid converted dataset: {exc}") from exc
    if not isinstance(result, dict):
        raise ProvenanceError("dataset validator returned an invalid result")
    return result


def dataset_identity(motion_dir: Path, source_fps: float) -> dict[str, str]:
    """Cheaply bind finalized converter metadata after a prior deep check-dataset."""
    if not motion_dir.is_absolute() or not math.isclose(source_fps, 120.0, rel_tol=0.0, abs_tol=1e-12):
        raise ProvenanceError("dataset identity requires an absolute 120 FPS motion directory")
    try:
        summary_path = motion_dir / ".conversion-summary.json"
        config_path = motion_dir / ".conversion-config.json"
        receipts_path = motion_dir / ".conversion-receipts.jsonl"
        summary_bytes = summary_path.read_bytes()
        summary = json.loads(summary_bytes)
        config = json.loads(config_path.read_text())
        config_hash = _sha256_bytes(json.dumps(
            config["config"], sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode())
        valid = (
            summary.get("complete") is True
            and summary.get("output_root") == str(motion_dir.resolve())
            and config["config"].get("source_fps") == 120
            and config.get("config_sha256") == config_hash == summary.get("config_sha256")
            and _sha256_file(receipts_path) == summary.get("receipts_sha256")
        )
    except (KeyError, OSError, json.JSONDecodeError, TypeError) as exc:
        raise ProvenanceError(f"cannot bind converted dataset identity: {exc}") from exc
    if not valid:
        raise ProvenanceError("converted dataset metadata identity mismatch")
    return {
        "config_sha256": config_hash,
        "summary_sha256": _sha256_bytes(summary_bytes),
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_contract(checkpoint_path: Path, config: Path) -> dict[str, object]:
    try:
        import torch
    except ImportError as exc:
        raise ProvenanceError("torch is required to inspect the smoke checkpoint") from exc
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    args = checkpoint.get("args")
    state = checkpoint.get("pi")
    if not isinstance(args, dict) or not isinstance(state, dict):
        raise ProvenanceError("smoke checkpoint lacks args or policy state")
    hist = args.get("hist")
    if isinstance(hist, bool) or not isinstance(hist, int) or hist <= 0:
        raise ProvenanceError("smoke checkpoint has invalid history length")
    dimensions: list[tuple[str, int]] = []
    for name in ("obs_norm.mean", "obs_norm.var"):
        tensor = state.get(name)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 1:
            raise ProvenanceError(f"smoke checkpoint policy {name} must be a vector")
        dimensions.append((name, tensor.shape[0]))
    decoder = state.get("dec.0.weight")
    if not isinstance(decoder, torch.Tensor) or decoder.ndim != 2:
        raise ProvenanceError("smoke checkpoint policy dec.0.weight must be a matrix")
    decoder_features = decoder.shape[1] - 32
    if decoder_features <= 0 or decoder_features % hist:
        raise ProvenanceError("smoke checkpoint decoder is incompatible with history length")
    dimensions.append(("dec.0.weight", decoder_features // hist))
    declared = checkpoint.get("observation_dim", args.get("observation_dim"))
    if declared is not None:
        dimensions.append(("observation_dim", declared))
    if any(dimension != 93 for _, dimension in dimensions):
        details = ", ".join(f"{name}={dimension}" for name, dimension in dimensions)
        raise ProvenanceError(f"smoke checkpoint is not consistently paper93 ({details})")
    motion_dir, source_fps = _config_training_contract(config)
    try:
        checkpoint_fps = float(args["source_fps"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ProvenanceError("smoke checkpoint lacks numeric source_fps") from exc
    if (
        args.get("observation_schema") != "paper93"
        or args.get("amp") != "none"
        or args.get("motion_dir") != motion_dir
        or not math.isclose(checkpoint_fps, source_fps, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ProvenanceError("smoke checkpoint arguments do not match the rendered paper93 config")
    iteration = checkpoint.get("iteration")
    policy_updates = checkpoint.get("policy_updates")
    if (
        isinstance(iteration, bool) or not isinstance(iteration, int) or iteration <= 0
        or isinstance(policy_updates, bool) or not isinstance(policy_updates, int) or policy_updates <= 0
    ):
        raise ProvenanceError("smoke checkpoint lacks positive iteration/policy_updates counters")
    return {
        "observation_dim": 93, "amp": "none", "motion_dir": motion_dir, "source_fps": source_fps,
        "checkpoint_iteration": iteration, "checkpoint_policy_updates": policy_updates,
    }


def record_smoke(root: Path, config: Path, run: Path, checkpoint: Path, receipt: Path) -> None:
    digest, files = verify(root, config)
    iteration, pi_loss, v_loss, policy_updates = _finite_updates(run / "train_log.csv")
    contract = _checkpoint_contract(checkpoint, config)
    dataset = dataset_identity(Path(str(contract["motion_dir"])), float(contract["source_fps"]))
    if contract["checkpoint_iteration"] != iteration or contract["checkpoint_policy_updates"] != policy_updates:
        raise ProvenanceError("checkpoint iteration/policy_updates do not match the smoke log")
    payload = {
        "schema": 1,
        "source_digest": digest,
        "config": str(config.resolve()),
        "files": files,
        "run": str(run.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "dataset_config_sha256": dataset["config_sha256"],
        "dataset_summary_sha256": dataset["summary_sha256"],
        "iteration": iteration,
        "pi_loss": pi_loss,
        "v_loss": v_loss,
        "policy_updates": policy_updates,
        **contract,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = receipt.with_suffix(receipt.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(receipt)


def check_receipt(root: Path, config: Path, receipt: Path) -> None:
    digest, _ = verify(root, config)
    try:
        payload = json.loads(receipt.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ProvenanceError(f"invalid smoke receipt: {receipt}") from exc
    motion_dir, source_fps = _config_training_contract(config)
    dataset = dataset_identity(Path(motion_dir), source_fps)
    try:
        checkpoint = Path(payload["checkpoint"])
        valid = (
            payload.get("schema") == 1
            and payload.get("source_digest") == digest
            and payload.get("config") == str(config.resolve())
            and Path(payload.get("run", "")).is_absolute()
            and checkpoint.is_file()
            and DIGEST_PATTERN.fullmatch(str(payload.get("checkpoint_sha256", ""))) is not None
            and _sha256_file(checkpoint) == payload.get("checkpoint_sha256")
            and payload.get("observation_dim") == 93
            and payload.get("amp") == "none"
            and payload.get("motion_dir") == motion_dir
            and math.isclose(float(payload.get("source_fps")), source_fps, rel_tol=0.0, abs_tol=1e-12)
            and payload.get("dataset_config_sha256") == dataset.get("config_sha256")
            and payload.get("dataset_summary_sha256") == dataset.get("summary_sha256")
            and isinstance(payload.get("policy_updates"), int)
            and not isinstance(payload.get("policy_updates"), bool)
            and payload["policy_updates"] > 0
            and payload.get("checkpoint_iteration") == payload.get("iteration")
            and payload.get("checkpoint_policy_updates") == payload.get("policy_updates")
            and math.isfinite(float(payload.get("pi_loss")))
            and math.isfinite(float(payload.get("v_loss")))
        )
    except (KeyError, OSError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ProvenanceError("smoke receipt does not match the verified source or training contract")


def git_identity(root: Path) -> dict[str, object]:
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *arguments], check=True, capture_output=True, text=True
        ).stdout.strip()

    try:
        status = git("status", "--porcelain=v1", "--untracked-files=all")
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status), "status": status.splitlines()}
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ProvenanceError(f"cannot record local Git identity for {root}") from exc


def release_manifest(root: Path, config: Path, output: Path) -> None:
    digest, files = source_fingerprint(root, config)
    payload = {
        "schema": 1,
        "source_digest": digest,
        "files": files,
        "git": git_identity(root),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def render(
    root: Path, template: Path, output: Path, release: Path, run: Path, motion_dir: Path, source_fps: float
) -> str:
    text = template.read_text()
    required = (RELEASE_PLACEHOLDER, RUN_PLACEHOLDER, MOTION_PLACEHOLDER, FPS_PLACEHOLDER)
    if any(placeholder not in text for placeholder in required):
        raise ProvenanceError("job template lacks required release/run/motion-dir/source-fps placeholders")
    if not release.is_absolute() or not run.is_absolute() or not motion_dir.is_absolute():
        raise ProvenanceError("release, run, and motion-dir paths must be absolute")
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ProvenanceError("source-fps must be a positive finite value")
    rendered = text.replace(RELEASE_PLACEHOLDER, str(release)).replace(RUN_PLACEHOLDER, str(run))
    rendered = rendered.replace(MOTION_PLACEHOLDER, str(motion_dir))
    rendered = rendered.replace(FPS_PLACEHOLDER, format(source_fps, ".12g"))
    output.write_text(rendered)
    digest, _ = source_fingerprint(root, output)
    output.write_text(EXPECTED_PATTERN.sub(rf"\g<1>{digest}\g<2>", rendered))
    return digest


def submit(config: Path, root: Path, dry_run: bool) -> None:
    validate_config(config)
    digest, files = verify(root, config)
    print(json.dumps({"config": str(config.resolve()), "source_digest": digest, "files": files}, indent=2))
    if dry_run:
        return
    from md_ai_kit.cli import _read_config_to_dict, _submit_to_central, get_user_id

    configuration = _read_config_to_dict(str(config))
    configuration["md_ai_kit_version"] = importlib.metadata.version("md_ai_kit")
    configuration["run_id"] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    _submit_to_central(configuration, get_user_id())


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    subparsers = result.add_subparsers(dest="command", required=True)
    for name in ("fingerprint", "verify", "validate-config", "check-contract", "check-dataset", "check-receipt", "submit"):
        command = subparsers.add_parser(name)
        command.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
        command.add_argument("--config", type=Path, required=True)
        if name == "check-contract":
            command.add_argument("--canonical", type=Path, required=True)
        if name == "check-dataset":
            command.add_argument("--motion-dir", type=Path, required=True)
            command.add_argument("--source-fps", type=float, required=True)
        if name == "check-receipt":
            command.add_argument("--receipt", type=Path, required=True)
        if name == "submit":
            command.add_argument("--dry-run", action="store_true")
    manifest = subparsers.add_parser("release-manifest")
    manifest.add_argument("--root", type=Path, required=True)
    manifest.add_argument("--config", type=Path, required=True)
    manifest.add_argument("--output", type=Path, required=True)
    render_command = subparsers.add_parser("render")
    render_command.add_argument("--root", type=Path, required=True)
    render_command.add_argument("--template", type=Path, required=True)
    render_command.add_argument("--output", type=Path, required=True)
    render_command.add_argument("--release", type=Path, required=True)
    render_command.add_argument("--run", type=Path, required=True)
    render_command.add_argument("--motion-dir", type=Path, required=True)
    render_command.add_argument("--source-fps", type=float, required=True)
    smoke = subparsers.add_parser("record-smoke")
    smoke.add_argument("--root", type=Path, required=True)
    smoke.add_argument("--config", type=Path, required=True)
    smoke.add_argument("--run", type=Path, required=True)
    smoke.add_argument("--checkpoint", type=Path, required=True)
    smoke.add_argument("--receipt", type=Path, required=True)
    return result


def main(argv: Iterable[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "fingerprint":
            digest, files = source_fingerprint(args.root, args.config)
            print(json.dumps({"source_digest": digest, "files": files}, indent=2))
        elif args.command == "verify":
            print(verify(args.root, args.config)[0])
        elif args.command == "validate-config":
            validate_config(args.config)
        elif args.command == "check-contract":
            check_contract(args.config, args.canonical)
        elif args.command == "check-dataset":
            print(json.dumps(check_dataset(args.root, args.motion_dir, args.source_fps), sort_keys=True))
        elif args.command == "release-manifest":
            release_manifest(args.root, args.config, args.output)
        elif args.command == "render":
            print(render(
                args.root, args.template, args.output, args.release, args.run, args.motion_dir, args.source_fps
            ))
        elif args.command == "record-smoke":
            record_smoke(args.root, args.config, args.run, args.checkpoint, args.receipt)
        elif args.command == "check-receipt":
            check_receipt(args.root, args.config, args.receipt)
        elif args.command == "submit":
            submit(args.config, args.root, args.dry_run)
    except (OSError, ProvenanceError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
