"""Reference motion library: LAFAN1 G1 retargets resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from .rotations import mat_to_6d, quat_slerp, quat_to_mat, so3_log, yaw_mat

if TYPE_CHECKING:
    from .kinematics import G1Kinematics

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling
_FK_CHUNK_FRAMES = 65536
_MIB = 1024**2


class MotionLib:
    def __init__(
        self,
        files: list[str],
        kin: G1Kinematics,
        device: str,
        src_fps: float = 30.0,
        *,
        names: list[str] | None = None,
        reference_cache_device: str | None = None,
    ):
        if not np.isfinite(src_fps) or src_fps <= 0:
            raise ValueError(f"src_fps must be finite and positive, got {src_fps!r}")
        if not files:
            raise ValueError("no motion CSV files were provided")
        if names is not None and len(names) != len(files):
            raise ValueError("names and files must have the same length")
        self.device = device
        main_device = _resolve_device(device, "motion device")
        cache_device = _resolve_reference_cache_device(reference_cache_device, main_device)
        self.reference_cache_device = cache_device
        self.names = names or [os.path.splitext(os.path.basename(f))[0] for f in files]
        if len(set(self.names)) != len(self.names):
            raise ValueError("motion clip names must be unique; use relative-path names for nested datasets")

        # This first pass only counts lines. It bounds memory independently of the
        # number and total size of clips; the full schema is validated per clip below.
        source_lens = [_count_motion_rows(f) for f in files]
        lens = [_resampled_length(n, src_fps, f) for n, f in zip(source_lens, files)]
        num_frames = sum(lens)
        num_tracked = len(kin.tracked_idx)
        estimates = _cache_estimates(num_frames, lens, num_tracked, max(source_lens), max(lens), kin)
        _report_and_preflight(main_device, cache_device, estimates)

        self.num_frames = num_frames
        lens_cpu = torch.tensor(lens, dtype=torch.long)
        starts_cpu = torch.cumsum(
            torch.cat((torch.zeros(1, dtype=torch.long), lens_cpu[:-1])), 0
        )
        clip_id_cpu = torch.repeat_interleave(torch.arange(len(lens), dtype=torch.long), lens_cpu)
        self.clip_len = lens_cpu.to(main_device)
        self.clip_start = starts_cpu.to(main_device)
        self.clip_end = self.clip_start + self.clip_len - 1
        self.clip_id = clip_id_cpu.to(main_device)

        # Base state is preallocated on the simulation/training device.
        self.root_p = torch.empty((num_frames, 3), dtype=torch.float32, device=main_device)
        self.root_R = torch.empty((num_frames, 3, 3), dtype=torch.float32, device=main_device)
        self.root_v = torch.empty((num_frames, 3), dtype=torch.float32, device=main_device)
        self.root_w = torch.empty((num_frames, 3), dtype=torch.float32, device=main_device)
        self.q = torch.empty((num_frames, 29), dtype=torch.float32, device=main_device)
        self.qd = torch.empty((num_frames, 29), dtype=torch.float32, device=main_device)

        for f, expected_source, expected_control, start in zip(files, source_lens, lens, starts_cpu.tolist()):
            raw = _load_motion_csv(f)
            if raw.shape[0] != expected_source:
                raise ValueError(
                    f"motion CSV {f!r} changed while loading: counted {expected_source} source frames "
                    f"but parsed {raw.shape[0]}"
                )
            p, quat, j = _resample_motion(raw, src_fps, expected_control)
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            w = _angular_velocity(R)
            end = start + expected_control
            self.root_p[start:end].copy_(p)
            self.root_R[start:end].copy_(R)
            self.root_v[start:end].copy_(v)
            self.root_w[start:end].copy_(w)
            self.q[start:end].copy_(j)
            self.qd[start:end].copy_(qd)

        # The large body cache is allocated once and populated directly. FK output
        # for at most one fixed-size chunk exists at a time; there is no full-size cat.
        self.body_p = torch.empty((num_frames, num_tracked, 3), dtype=torch.float32, device=cache_device)
        self.body_R = torch.empty((num_frames, num_tracked, 3, 3), dtype=torch.float32, device=cache_device)
        self.body_v = torch.empty((num_frames, num_tracked, 3), dtype=torch.float32, device=cache_device)
        self.body_w = torch.empty((num_frames, num_tracked, 3), dtype=torch.float32, device=cache_device)
        with torch.no_grad():
            for start in range(0, num_frames, _FK_CHUNK_FRAMES):
                end = min(start + _FK_CHUNK_FRAMES, num_frames)
                out = kin.forward(
                    self.root_p[start:end], self.root_R[start:end], self.root_v[start:end],
                    self.root_w[start:end], self.q[start:end], self.qd[start:end],
                )
                for destination, value in zip(
                    (self.body_p, self.body_R, self.body_v, self.body_w), out
                ):
                    destination[start:end].copy_(value)
                del destination, value, out

        # Fill derived state by chunks as well, avoiding full-size transpose/matmul temporaries.
        self.root_v_local = torch.empty_like(self.root_v)
        self.root_w_local = torch.empty_like(self.root_w)
        self.root_gz = torch.empty((num_frames,), dtype=torch.float32, device=main_device)
        with torch.no_grad():
            for start in range(0, num_frames, _FK_CHUNK_FRAMES):
                end = min(start + _FK_CHUNK_FRAMES, num_frames)
                Rt = self.root_R[start:end].transpose(-1, -2)
                self.root_v_local[start:end] = (Rt @ self.root_v[start:end].unsqueeze(-1)).squeeze(-1)
                self.root_w_local[start:end] = (Rt @ self.root_w[start:end].unsqueeze(-1)).squeeze(-1)
                self.root_gz[start:end] = self.root_R[start:end, 2, 2]

        # Build all bin metadata on the host, then perform one transfer per tensor.
        bin_clip, bin_start = [], []
        frame_bin_cpu = torch.empty(num_frames, dtype=torch.long)
        for clip, (length, clip_start) in enumerate(zip(lens, starts_cpu.tolist())):
            for offset in range(0, length, BIN_FRAMES):
                bin_index = len(bin_start)
                bin_clip.append(clip)
                bin_start.append(clip_start + offset)
                frame_bin_cpu[clip_start + offset : clip_start + min(offset + BIN_FRAMES, length)] = bin_index
        self.bin_clip = torch.tensor(bin_clip, dtype=torch.long).to(main_device)
        self.bin_start = torch.tensor(bin_start, dtype=torch.long).to(main_device)
        self.num_bins = len(bin_start)
        self.frame_bin = frame_bin_cpu.to(main_device)

    @staticmethod
    def from_dir(
        path: str,
        kin: G1Kinematics,
        device: str,
        src_fps: float = 30.0,
        *,
        reference_cache_device: str | None = None,
    ) -> MotionLib:
        root = Path(path)
        if not root.is_dir():
            raise ValueError(f"motion directory does not exist or is not a directory: {path!r}")
        files = sorted(root.rglob("*.csv"), key=lambda file: file.relative_to(root).as_posix())
        if not files:
            raise ValueError(f"motion directory contains no CSV files recursively: {path!r}")
        names = [file.relative_to(root).with_suffix("").as_posix() for file in files]
        return MotionLib(
            [str(file) for file in files], kin, device, src_fps=src_fps, names=names,
            reference_cache_device=reference_cache_device,
        )

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """K future reference frames, holding the final pose with zero velocity beyond the clip."""
        fut = self.future_frames(f, K)
        requested = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        recorded = (requested <= self.clip_end[self.clip_id[f]].unsqueeze(-1)).unsqueeze(-1)
        v = torch.where(recorded, self.root_v_local[fut], 0.0)
        w = torch.where(recorded, self.root_w_local[fut], 0.0)
        qd = torch.where(recorded, self.qd[fut], 0.0)
        H = yaw_mat(self.root_R[f])
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = (Ht @ (self.root_p[fut] - self.root_p[f].unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
        rot = mat_to_6d(Ht @ self.root_R[fut])
        feats = torch.cat((dp, rot, v, w, self.q[fut], qd * 0.1), -1)
        return feats.reshape(f.shape[0], -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]

    def body_reference(self, frames: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return cached body position, rotation and velocities on ``frames.device``."""
        cache_frames = frames.detach().to(device=self.reference_cache_device, dtype=torch.long)
        return tuple(
            value[cache_frames].to(frames.device).detach()
            for value in (self.body_p, self.body_R, self.body_v, self.body_w)
        )

    def body_positions(self, frames: torch.Tensor) -> torch.Tensor:
        """Return cached body positions on ``frames.device`` as detached FP32 values."""
        cache_frames = frames.detach().to(device=self.reference_cache_device, dtype=torch.long)
        return self.body_p[cache_frames].to(frames.device).detach()


def _resolve_device(value: str | torch.device, label: str) -> torch.device:
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"invalid {label} {value!r}: expected 'cpu' or 'cuda:N'") from error
    if device.type not in ("cpu", "cuda") or (device.type == "cpu" and device.index is not None):
        raise ValueError(f"invalid {label} {value!r}: expected 'cpu' or 'cuda:N'")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"{label} {value!r} is unavailable: CUDA is not available")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError(
                f"{label} {value!r} is unavailable: found {torch.cuda.device_count()} CUDA device(s)"
            )
        device = torch.device("cuda", index)
    return device


def _resolve_reference_cache_device(value: str | None, main: torch.device) -> torch.device:
    if value is None or (isinstance(value, str) and value.lower() == "same"):
        return main
    return _resolve_device(value, "reference cache device")


def _count_motion_rows(path: str) -> int:
    try:
        with open(path, "rb") as stream:
            # Match numpy.loadtxt with delimiter=",": only truly empty lines and
            # lines beginning with '#' are skipped. Whitespace-only/indented '#'
            # lines are data and will fail numeric validation in the full pass.
            count = sum(
                bool(line.rstrip(b"\r\n")) and not line.startswith(b"#")
                for line in stream
            )
    except OSError as error:
        raise ValueError(f"cannot read motion CSV {path!r}: {error}") from error
    if count == 0:
        raise ValueError(f"motion CSV {path!r} contains no data rows")
    return count


def _resampled_length(source_frames: int, src_fps: float, path: str) -> int:
    n = int(np.floor(((source_frames - 1) / src_fps) / CONTROL_DT)) + 1
    if n < 2:
        raise ValueError(
            f"motion CSV {path!r} produces only {n} control frame at src_fps={src_fps}; "
            "at least two are required"
        )
    return n


def _resample_motion(raw: torch.Tensor, src_fps: float, expected: int):
    p, q_xyzw, j = raw[:, :3], raw[:, 3:7], raw[:, 7:36]
    quat = torch.cat((q_xyzw[:, 3:4], q_xyzw[:, :3]), -1)
    t = torch.arange(expected, dtype=torch.float32) * CONTROL_DT * src_fps
    i0 = torch.clamp(t.floor().long(), max=raw.shape[0] - 2)
    a = (t - i0.float()).clamp(0, 1)
    p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
    j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
    return p, quat_slerp(quat[i0], quat[i0 + 1], a), j


def _angular_velocity(R: torch.Tensor) -> torch.Tensor:
    w = torch.zeros((R.shape[0], 3), dtype=R.dtype, device=R.device)
    w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
    w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
    w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
    return w


def _cache_estimates(num_frames, lens, num_tracked, max_source, max_control, kin):
    # Exact persistent tensor payloads, excluding allocator overhead.
    num_clips = len(lens)
    num_bins = sum((length + BIN_FRAMES - 1) // BIN_FRAMES for length in lens)
    base = num_frames * ((3 + 9 + 3 + 3 + 29 + 29 + 3 + 3 + 1) * 4)
    body = num_frames * num_tracked * (3 + 9 + 3 + 3) * 4
    # clip_len/start/end/id, frame_bin, bin_clip/start.
    metadata = (num_clips * 3 + num_frames * 2 + num_bins * 2) * 8
    # Upper bound for raw plus principal resampling/derivative tensors for one clip.
    clip_workspace = max_source * 36 * 4 + max_control * (3 + 4 + 29 + 9 + 3 + 29 + 3) * 4
    chunk = min(num_frames, _FK_CHUNK_FRAMES)
    # FK creates per-body P/R/V/W tensors and final tracked outputs. This is an
    # explicit estimate (not an exact allocator peak; autograd is disabled).
    num_bodies = int(getattr(kin, "num_bodies", num_tracked))
    fk_workspace = chunk * ((num_bodies + num_tracked) * (3 + 9 + 3 + 3) * 4)
    return {"base": base + metadata, "body": body, "clip": clip_workspace, "fk": fk_workspace}


def _cgroup_memory_directories(cgroup_text: str, mountinfo_text: str) -> list[tuple[Path, str]]:
    """Resolve this process's cgroup and every constrained ancestor."""
    memberships: dict[str, str] = {}
    for line in cgroup_text.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        controllers, member_path = fields[1], fields[2]
        if not controllers:  # unified cgroup v2 hierarchy
            memberships["cgroup2"] = member_path
        elif "memory" in controllers.split(","):
            memberships["cgroup"] = member_path

    directories: list[tuple[Path, str]] = []
    for line in mountinfo_text.splitlines():
        fields = line.split()
        try:
            separator = fields.index("-")
        except ValueError:
            continue
        if separator + 3 >= len(fields):
            continue
        fs_type = fields[separator + 1]
        if fs_type not in memberships:
            continue
        if fs_type == "cgroup" and "memory" not in fields[separator + 3].split(","):
            continue
        mount_root, mount_point = Path(fields[3]), Path(fields[4])
        member = Path(memberships[fs_type])
        try:
            relative = member.relative_to(mount_root)
        except ValueError:
            continue
        leaf = mount_point / relative
        current = leaf
        while True:
            directories.append((current, fs_type))
            if current == mount_point:
                break
            parent = current.parent
            if parent == current or mount_point not in (parent, *parent.parents):
                break
            current = parent
    return directories


def _memory_stat(path: Path) -> dict[str, int]:
    try:
        return {
            fields[0]: int(fields[1])
            for line in path.read_text(encoding="ascii").splitlines()
            if len(fields := line.split()) >= 2
        }
    except (OSError, ValueError):
        return {}


def _clean_file_credit(stat: dict[str, int], fs_type: str) -> int:
    """Conservative clean page-cache estimate; slab is deliberately excluded."""
    if fs_type == "cgroup2":
        file_bytes = stat.get("file", 0)
        excluded_keys = ("shmem", "file_dirty", "file_writeback", "unevictable")
    else:
        file_bytes = stat.get("total_cache", 0)
        excluded_keys = (
            "total_shmem", "total_dirty", "total_writeback", "total_unevictable"
        )
    return max(0, file_bytes - sum(stat.get(key, 0) for key in excluded_keys))


def _host_available_bytes() -> tuple[int, str]:
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="ascii")
        mem_available_kib = next(
            int(line.split()[1]) for line in meminfo.splitlines() if line.startswith("MemAvailable:")
        )
        available = mem_available_kib * 1024
    except (OSError, StopIteration, ValueError, IndexError) as error:
        raise RuntimeError("cannot determine host MemAvailable from /proc/meminfo") from error
    source = "host MemAvailable (/proc/meminfo)"

    try:
        cgroup_text = Path("/proc/self/cgroup").read_text(encoding="ascii")
        mountinfo_text = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    except OSError:
        return available, source
    for directory, fs_type in _cgroup_memory_directories(cgroup_text, mountinfo_text):
        if fs_type == "cgroup2":
            limit_path, used_path = directory / "memory.max", directory / "memory.current"
        else:
            limit_path = directory / "memory.limit_in_bytes"
            used_path = directory / "memory.usage_in_bytes"
        try:
            limit_text = limit_path.read_text(encoding="ascii").strip()
            if limit_text == "max":
                continue
            limit = int(limit_text)
            current = int(used_path.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            continue
        raw_remaining = max(0, limit - current)
        clean_file_credit = _clean_file_credit(_memory_stat(directory / "memory.stat"), fs_type)
        # Clean page cache is normally reclaimable under pressure. Cap the
        # estimate by the cgroup limit and, below, host MemAvailable. This is an
        # estimate rather than a guarantee; dirty/shmem/unevictable and slab are
        # never credited.
        effective = min(limit, raw_remaining + clean_file_credit)
        if effective < available:
            available = effective
            source = (
                f"estimated cgroup capacity ({limit_path}; "
                f"raw_remaining={raw_remaining} bytes, "
                f"clean_file_credit={clean_file_credit} bytes)"
            )
    return available, source


def _report_and_preflight(main: torch.device, cache: torch.device, estimates: dict[str, int]) -> None:
    print(
        "Motion cache estimate: "
        f"base/metadata={estimates['base'] / _MIB:.1f} MiB, "
        f"body={estimates['body'] / _MIB:.1f} MiB, "
        f"largest-clip workspace={estimates['clip'] / _MIB:.1f} MiB, "
        f"estimated FK chunk workspace={estimates['fk'] / _MIB:.1f} MiB. "
        "Persistent tensor sizes are exact payloads; workspace excludes allocator, simulator, "
        "compiler, replay, and BPTT peaks."
    )
    host_required = estimates["clip"]
    if main.type == "cpu":
        host_required += estimates["base"] + estimates["fk"]
    if cache.type == "cpu":
        host_required += estimates["body"]
    host_available, host_source = _host_available_bytes()
    host_margin = max(256 * _MIB, host_required // 20)
    if host_required + host_margin > host_available:
        raise MemoryError(
            f"insufficient host RAM for motion cache: need {host_required / _MIB:.1f} MiB plus "
            f"{host_margin / _MIB:.1f} MiB safety margin, but {host_available / _MIB:.1f} MiB is "
            f"available from {host_source}; main device={main}, reference cache device={cache}"
        )

    cuda_required: dict[int, int] = {}
    if main.type == "cuda":
        cuda_required[main.index] = estimates["base"] + estimates["fk"]
    if cache.type == "cuda":
        cuda_required[cache.index] = cuda_required.get(cache.index, 0) + estimates["body"]
    for index, required in cuda_required.items():
        with torch.cuda.device(index):
            available, _ = torch.cuda.mem_get_info()
        margin = max(256 * _MIB, required // 20)
        if required + margin > available:
            raise MemoryError(
                f"insufficient GPU memory on cuda:{index} for motion cache: need "
                f"{required / _MIB:.1f} MiB plus {margin / _MIB:.1f} MiB safety margin, but "
                f"{available / _MIB:.1f} MiB is currently free; workspace is an estimate and "
                "does not include simulator, compiler, replay, or BPTT peaks"
            )


def _load_motion_csv(path: str) -> torch.Tensor:
    try:
        with open(path, encoding="utf-8") as stream:
            first_line = next(
                (
                    line.rstrip("\r\n")
                    for line in stream
                    if line.rstrip("\r\n") and not line.startswith("#")
                ),
                "",
            )
    except OSError as error:
        raise ValueError(f"cannot read motion CSV {path!r}: {error}") from error
    if not first_line:
        raise ValueError(f"motion CSV {path!r} contains no data rows")
    first_fields = [field.strip() for field in first_line.split(",")]
    if first_fields[0].lower() == "frame":
        raise ValueError(
            f"unsupported motion CSV schema in {path!r}: header starts with 'Frame' and describes "
            "root translation/Euler rotation plus joint DOFs; MotionLib requires a headerless 36-column "
            "CSV containing root xyz, quaternion xyzw, and 29 joints. Convert the dataset explicitly "
            "before loading; Euler units/order and source FPS must not be guessed."
        )
    try:
        array = np.loadtxt(path, delimiter=",", ndmin=2)
    except ValueError as error:
        raise ValueError(f"invalid numeric motion CSV {path!r}: {error}") from error
    if array.shape[0] < 2:
        raise ValueError(f"motion CSV {path!r} requires at least two frames, found {array.shape[0]}")
    if array.shape[1] != 36:
        raise ValueError(f"motion CSV {path!r} requires exactly 36 columns, found {array.shape[1]}")
    if not np.isfinite(array).all():
        bad = np.argwhere(~np.isfinite(array))[0]
        raise ValueError(
            f"motion CSV {path!r} contains a non-finite value at row {int(bad[0]) + 1}, "
            f"column {int(bad[1]) + 1}"
        )
    quaternion_norm = np.linalg.norm(array[:, 3:7], axis=1)
    invalid = np.flatnonzero((quaternion_norm < 1e-6) | ~np.isfinite(quaternion_norm))
    if invalid.size:
        raise ValueError(f"motion CSV {path!r} has an invalid zero-length quaternion at row {int(invalid[0]) + 1}")
    if not np.allclose(quaternion_norm, 1.0, rtol=1e-3, atol=1e-3):
        row = int(np.argmax(np.abs(quaternion_norm - 1.0)))
        raise ValueError(
            f"motion CSV {path!r} quaternion at row {row + 1} is not unit length "
            f"(norm={quaternion_norm[row]:.6g})"
        )
    return torch.tensor(array, dtype=torch.float32)


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g
