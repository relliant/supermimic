#!/usr/bin/env python3
"""Convert headered G1 Euler CSVs to MotionLib's headerless quaternion schema."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Iterable

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from supermimic.g1_schema import G1_JOINT_NAMES

ROOT_TRANSLATION = [f"root_translate{axis}" for axis in "XYZ"]
ROOT_ROTATION = [f"root_rotate{axis}" for axis in "XYZ"]
EXPECTED_COLUMNS = ["Frame", *ROOT_TRANSLATION, *ROOT_ROTATION, *[f"{name}_dof" for name in G1_JOINT_NAMES]]
RECEIPTS_NAME = ".conversion-receipts.jsonl"
CONFIG_NAME = ".conversion-config.json"
SUMMARY_NAME = ".conversion-summary.json"
BYTES_PER_CONTROL_FRAME = 1356
SOMA_PROVENANCE = (
    "https://github.com/NVIDIA/soma-retargeter/blob/"
    "cbdb2b494a2af82137bf9b6f15122d60167281c4/soma_retargeter/io/csv.py"
)


class ConversionError(ValueError):
    """An input or conversion contract was violated."""


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_canonical_json(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _append_receipt(path: Path, receipt: dict[str, object]) -> None:
    with path.open("ab") as stream:
        stream.write(_canonical_json(receipt) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _unit_scale(unit: str, *, angle: bool) -> float:
    if angle:
        return {"rad": 1.0, "deg": math.pi / 180.0}[unit]
    return {"m": 1.0, "cm": 0.01, "mm": 0.001}[unit]


def _rotation_class():
    try:
        from scipy.spatial.transform import Rotation
    except ImportError as error:
        raise ConversionError("SciPy is required: install scipy to convert Euler rotations") from error
    return Rotation


def _validate_header(header: list[str] | None, source: Path) -> dict[str, int]:
    if header is None:
        raise ConversionError(f"{source}: empty CSV")
    if len(header) != len(set(header)):
        duplicates = sorted({name for name in header if header.count(name) > 1})
        raise ConversionError(f"{source}: duplicate header columns: {duplicates}")
    expected, actual = set(EXPECTED_COLUMNS), set(header)
    missing, unknown = sorted(expected - actual), sorted(actual - expected)
    if missing or unknown or len(header) != len(EXPECTED_COLUMNS):
        raise ConversionError(f"{source}: invalid header; missing={missing}, unknown={unknown}")
    return {name: index for index, name in enumerate(header)}


def _iter_chunks(reader: Iterable[list[str]], chunk_rows: int) -> Iterable[list[list[str]]]:
    chunk: list[list[str]] = []
    for row in reader:
        chunk.append(row)
        if len(chunk) == chunk_rows:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _prepare_destination(output_root: Path, destination: Path) -> None:
    relative_parent = destination.parent.relative_to(output_root)
    current = output_root
    for component in relative_parent.parts:
        current = current / component
        if current.exists() or current.is_symlink():
            if current.is_symlink() or not current.is_dir():
                raise ConversionError(f"unsafe output path component: {current}")
        else:
            current.mkdir()
    resolved_parent = destination.parent.resolve()
    if resolved_parent != (output_root / relative_parent).resolve() or not (
        resolved_parent == output_root or output_root in resolved_parent.parents
    ):
        raise ConversionError(f"output path escapes conversion root: {destination}")
    if destination.exists() or destination.is_symlink():
        raise ConversionError(f"refusing existing output: {destination}")


def convert_file(source: Path, destination: Path, output_root: Path, config: dict[str, object]) -> tuple[int, str, str]:
    """Convert one file with bounded memory and atomically publish it without clobbering."""
    Rotation = _rotation_class()
    _prepare_destination(output_root, destination)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    source_hash = _sha256_file(source)
    output_digest = hashlib.sha256()
    frames = 0
    previous_frame: int | None = None
    try:
        with source.open(encoding="utf-8", newline="") as text, os.fdopen(fd, "wb") as output:
            reader = csv.reader(text, strict=True)
            try:
                header = next(reader, None)
                indices = _validate_header(header, source)
                for rows in _iter_chunks(reader, int(config["chunk_rows"])):
                    values = np.empty((len(rows), len(EXPECTED_COLUMNS)), dtype=np.float64)
                    for row_offset, row in enumerate(rows):
                        line_number = frames + row_offset + 2
                        if len(row) != len(EXPECTED_COLUMNS):
                            raise ConversionError(
                                f"{source}: row {line_number} has {len(row)} columns, expected {len(EXPECTED_COLUMNS)}"
                            )
                        try:
                            values[row_offset] = [float(row[indices[name]]) for name in EXPECTED_COLUMNS]
                        except ValueError as error:
                            raise ConversionError(f"{source}: non-numeric value at row {line_number}") from error
                    bad = np.argwhere(~np.isfinite(values))
                    if bad.size:
                        row, column = map(int, bad[0])
                        raise ConversionError(
                            f"{source}: non-finite value at row {frames + row + 2}, column {EXPECTED_COLUMNS[column]!r}"
                        )
                    frame_values = values[:, 0]
                    integer_frames = frame_values.astype(np.int64)
                    if not np.array_equal(frame_values, integer_frames.astype(np.float64)):
                        raise ConversionError(f"{source}: Frame values must be integers")
                    expected_start = int(integer_frames[0]) if previous_frame is None else previous_frame + 1
                    expected_frames = np.arange(expected_start, expected_start + len(rows), dtype=np.int64)
                    if not np.array_equal(integer_frames, expected_frames):
                        mismatch = int(np.flatnonzero(integer_frames != expected_frames)[0])
                        raise ConversionError(
                            f"{source}: non-consecutive Frame at row {frames + mismatch + 2}; "
                            f"expected {expected_frames[mismatch]}, found {integer_frames[mismatch]}"
                        )
                    previous_frame = int(integer_frames[-1])
                    translation = values[:, 1:4] * float(config["translation_scale"])
                    euler = values[:, 4:7] * float(config["euler_scale"])
                    quaternion = Rotation.from_euler(str(config["euler_sequence"]), euler, degrees=False).as_quat()
                    joints = values[:, 7:] * float(config["joint_scale"])
                    converted = np.concatenate((translation, quaternion, joints), axis=1)
                    for converted_row in converted:
                        encoded = (",".join(format(value, ".17g") for value in converted_row) + "\n").encode("ascii")
                        output.write(encoded)
                        output_digest.update(encoded)
                    frames += len(rows)
            except (csv.Error, UnicodeError) as error:
                raise ConversionError(f"{source}: malformed CSV: {error}") from error
            if frames < int(config["min_frames"]):
                raise ConversionError(f"{source}: requires at least {config['min_frames']} frames, found {frames}")
            output.flush()
            os.fsync(output.fileno())
        if _sha256_file(source) != source_hash:
            raise ConversionError(f"source changed while converting: {source}")
        try:
            os.link(temporary_name, destination)
        except FileExistsError as error:
            raise ConversionError(f"output appeared during conversion; refusing overwrite: {destination}") from error
        os.unlink(temporary_name)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return frames, source_hash, output_digest.hexdigest()


def _paths(source_text: str, output_text: str) -> tuple[Path, Path]:
    source = Path(source_text).absolute()
    output = Path(output_text).absolute()
    if source.is_symlink() or not source.is_dir():
        raise ConversionError(f"source must be a real directory, not a symlink: {source}")
    source = source.resolve()
    if output.exists() and output.is_symlink():
        raise ConversionError(f"output must not be a symlink: {output}")
    resolved_output = output.resolve(strict=False)
    if resolved_output == source or resolved_output.parent != source.parent:
        raise ConversionError("output must be a distinct sibling directory of source")
    return source, resolved_output


def _inventory(source: Path) -> list[tuple[str, Path]]:
    inventory: list[tuple[str, Path]] = []
    # scandir reuses directory-entry metadata instead of resolving every ancestor
    # of every file across NAS. Reject links rather than following them.
    directories = [source]
    while directories:
        directory = directories.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_symlink():
                    raise ConversionError(f"refusing symlink input: {path}")
                if entry.is_dir(follow_symlinks=False):
                    directories.append(path)
                elif path.suffix == ".csv":
                    if not entry.is_file(follow_symlinks=False):
                        raise ConversionError(f"refusing non-file input: {path}")
                    inventory.append((path.relative_to(source).as_posix(), path))
    inventory.sort(key=lambda item: item[0])
    if not inventory:
        raise ConversionError(f"source contains no CSV files: {source}")
    return inventory


def _read_receipts(path: Path, config_hash: str) -> dict[str, dict[str, object]]:
    receipts: dict[str, dict[str, object]] = {}
    if not path.exists():
        return receipts
    if path.is_symlink():
        raise ConversionError(f"receipt log must not be a symlink: {path}")
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                receipt = json.loads(line)
            except json.JSONDecodeError as error:
                raise ConversionError(f"corrupt receipt log at line {line_number}: {error}") from error
            if receipt.get("config_sha256") != config_hash:
                raise ConversionError(f"receipt config mismatch at line {line_number}")
            receipts[str(receipt["relative_path"])] = receipt
    return receipts


def validate_completed_dataset(output_path: str | Path, expected_source_fps: int = 120) -> dict[str, object]:
    """Validate a completed dataset's metadata and every receipt/output hash."""
    output = Path(output_path).resolve()
    try:
        summary_bytes = (output / SUMMARY_NAME).read_bytes()
        summary = json.loads(summary_bytes)
        config_document = json.loads((output / CONFIG_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConversionError(f"cannot read completed conversion metadata: {error}") from error
    if summary.get("complete") is not True or summary.get("output_root") != str(output):
        raise ConversionError("dataset does not have a valid complete summary for this output root")
    config = config_document.get("config", {})
    if config.get("source_fps") != expected_source_fps:
        raise ConversionError(f"dataset source_fps is {config.get('source_fps')}, expected {expected_source_fps}")
    config_hash = hashlib.sha256(_canonical_json(config)).hexdigest()
    if config_document.get("config_sha256") != config_hash or summary.get("config_sha256") != config_hash:
        raise ConversionError("dataset configuration hash mismatch")
    receipts_path = output / RECEIPTS_NAME
    if _sha256_file(receipts_path) != summary.get("receipts_sha256"):
        raise ConversionError("dataset receipt log hash mismatch")
    receipts = _read_receipts(receipts_path, config_hash)
    if len(receipts) != summary.get("files"):
        raise ConversionError("dataset receipt count does not match summary")
    inventory_hash = hashlib.sha256(_canonical_json(sorted(receipts))).hexdigest()
    if inventory_hash != summary.get("inventory_sha256"):
        raise ConversionError("dataset inventory hash mismatch")
    source_frames = output_frames = 0
    for relative, receipt in receipts.items():
        destination = output / Path(relative)
        if not destination.is_file() or destination.is_symlink() or output not in destination.resolve().parents:
            raise ConversionError(f"unsafe or missing converted output: {destination}")
        if _sha256_file(destination) != receipt.get("output_sha256"):
            raise ConversionError(f"converted output hash mismatch: {destination}")
        source_frames += int(receipt["source_frames"])
        output_frames += int(receipt["output_frames"])
    csv_paths = list(output.rglob("*.csv"))
    if any(path.is_symlink() or not path.is_file() for path in csv_paths):
        raise ConversionError("converted CSV inventory contains a symlink or non-file")
    actual_csvs = {path.relative_to(output).as_posix() for path in csv_paths}
    if actual_csvs != set(receipts):
        raise ConversionError("converted CSV inventory does not match receipts")
    if source_frames != summary.get("source_frames_120fps") or output_frames != summary.get("output_frames_120fps") or source_frames != output_frames:
        raise ConversionError("dataset frame totals are not conserved")
    result = dict(summary)
    result["summary_sha256"] = hashlib.sha256(summary_bytes).hexdigest()
    return result


def run(args: argparse.Namespace) -> dict[str, object]:
    source, output = _paths(args.source, args.output)
    config = {
        "schema_version": 1,
        "source_fps": 120,
        "euler_sequence": args.euler_sequence,
        "translation_unit": args.translation_unit,
        "translation_scale": _unit_scale(args.translation_unit, angle=False),
        "euler_unit": args.euler_unit,
        "euler_scale": _unit_scale(args.euler_unit, angle=True),
        "joint_unit": args.joint_unit,
        "joint_scale": _unit_scale(args.joint_unit, angle=True),
        "coordinate_system": "right-handed Z-up; no axis remap",
        "provenance": SOMA_PROVENANCE,
        "min_frames": args.min_frames,
        "chunk_rows": args.chunk_rows,
        "joint_names": G1_JOINT_NAMES,
    }
    config_hash = hashlib.sha256(_canonical_json(config)).hexdigest()
    config_document = {"config_sha256": config_hash, "config": config}
    config_path = output / CONFIG_NAME
    if output.exists():
        if not args.resume:
            raise ConversionError(f"output already exists; use a new path or --resume: {output}")
        if not output.is_dir() or not config_path.is_file() or config_path.is_symlink():
            raise ConversionError(f"output is not a converter-owned resumable directory: {output}")
        try:
            existing_config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ConversionError(f"cannot read conversion config: {error}") from error
        if existing_config != config_document:
            raise ConversionError("resume configuration does not match the existing conversion")
    else:
        output.mkdir(mode=0o755)
        _atomic_json(config_path, config_document)

    inventory = _inventory(source)
    inventory_names = {relative for relative, _ in inventory}
    inventory_sha256 = hashlib.sha256(_canonical_json([relative for relative, _ in inventory])).hexdigest()
    receipts_path = output / RECEIPTS_NAME
    receipts = _read_receipts(receipts_path, config_hash)
    extra = set(receipts) - inventory_names
    if extra:
        raise ConversionError(f"receipt inventory no longer matches source; missing source entries: {sorted(extra)[:3]}")
    actual_output_csvs = {
        path.relative_to(output).as_posix()
        for path in output.rglob("*.csv")
        if path.is_file() and not path.is_symlink()
    }
    unsafe_output_csvs = [path for path in output.rglob("*.csv") if path.is_symlink() or not path.is_file()]
    if unsafe_output_csvs:
        raise ConversionError(f"unsafe CSV found in output: {unsafe_output_csvs[0]}")
    unowned = actual_output_csvs - set(receipts)
    if unowned:
        raise ConversionError(f"unowned CSV found in output: {sorted(unowned)[0]}")
    _atomic_json(output / SUMMARY_NAME, {
        "complete": False,
        "config_sha256": config_hash,
        "source_root": str(source),
        "output_root": str(output),
        "inventory_sha256": inventory_sha256,
    })

    total_source_frames = 0
    total_output_frames = 0
    resumed_files = 0
    for file_index, (relative, source_path) in enumerate(inventory, 1):
        destination = output / Path(relative)
        receipt = receipts.get(relative)
        if receipt is not None:
            if not destination.is_file() or destination.is_symlink():
                raise ConversionError(f"resume output missing or unsafe: {destination}")
            if _sha256_file(source_path) != receipt.get("source_sha256"):
                raise ConversionError(f"source changed since conversion: {source_path}")
            if _sha256_file(destination) != receipt.get("output_sha256"):
                raise ConversionError(f"converted output hash mismatch: {destination}")
            frames = int(receipt["source_frames"])
            if int(receipt["output_frames"]) != frames:
                raise ConversionError(f"receipt frame conservation failed: {relative}")
            resumed_files += 1
        else:
            if destination.exists() or destination.is_symlink():
                raise ConversionError(f"refusing unowned existing output: {destination}")
            frames, source_hash, output_hash = convert_file(source_path, destination, output, config)
            receipt = {
                "config_sha256": config_hash,
                "relative_path": relative,
                "source_sha256": source_hash,
                "output_sha256": output_hash,
                "source_frames": frames,
                "output_frames": frames,
            }
            _append_receipt(receipts_path, receipt)
            receipts[relative] = receipt
        total_source_frames += frames
        total_output_frames += frames
        if args.progress_every and (file_index % args.progress_every == 0 or file_index == len(inventory)):
            print(
                json.dumps({"progress_files": file_index, "total_files": len(inventory), "source_frames": total_source_frames}),
                file=sys.stderr,
                flush=True,
            )

    control_frames = sum(math.floor((int(receipts[name]["source_frames"]) - 1) * 50 / 120) + 1 for name in inventory_names)
    resident_bytes = control_frames * BYTES_PER_CONTROL_FRAME
    receipts_sha256 = _sha256_file(receipts_path)
    summary = {
        "complete": len(receipts) == len(inventory) and total_source_frames == total_output_frames,
        "config_sha256": config_hash,
        "source_root": str(source),
        "output_root": str(output),
        "inventory_sha256": inventory_sha256,
        "receipts_sha256": receipts_sha256,
        "files": len(inventory),
        "converted_files": len(inventory) - resumed_files,
        "resumed_files": resumed_files,
        "source_frames_120fps": total_source_frames,
        "output_frames_120fps": total_output_frames,
        "resampled_frames_50fps": control_frames,
        "resident_bytes_per_control_frame": BYTES_PER_CONTROL_FRAME,
        "resident_bytes_estimate": resident_bytes,
        "fk_build_peak_bytes_estimate": resident_bytes * 2,
    }
    if not summary["complete"]:
        raise ConversionError("conversion inventory did not complete with conserved rows")
    _atomic_json(output / SUMMARY_NAME, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="source directory containing recursive headered CSVs")
    parser.add_argument("output", help="new sibling output directory")
    parser.add_argument("--euler-sequence", default="xyz", choices=["xyz", "xzy", "yxz", "yzx", "zxy", "zyx", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"], help="SciPy Euler sequence (SOMA default: extrinsic xyz)")
    parser.add_argument("--translation-unit", default="cm", choices=["m", "cm", "mm"], help="input unit (SOMA default: cm)")
    parser.add_argument("--euler-unit", default="deg", choices=["rad", "deg"], help="input unit (SOMA default: degrees)")
    parser.add_argument("--joint-unit", default="deg", choices=["rad", "deg"], help="input unit (SOMA default: degrees)")
    parser.add_argument("--min-frames", type=int, default=2)
    parser.add_argument("--chunk-rows", type=int, default=8192)
    parser.add_argument("--progress-every", type=int, default=100, help="emit JSON progress to stderr every N files; 0 disables")
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.min_frames < 2:
        parser.error("--min-frames must be at least 2")
    if args.chunk_rows < 1:
        parser.error("--chunk-rows must be positive")
    if args.progress_every < 0:
        parser.error("--progress-every must be non-negative")
    try:
        summary = run(args)
    except (ConversionError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
