"""Dependency-light checkpoint observation-contract resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

PAPER_SCHEMA = "paper93"
LEGACY_SCHEMA = "legacy99"
_SCHEMA_DIMS = {PAPER_SCHEMA: 93, LEGACY_SCHEMA: 99}


@dataclass(frozen=True)
class CheckpointContract:
    """Policy input contract recovered and validated from a checkpoint."""

    schema: str
    obs_dim: int
    hist: int
    goal_frames: int


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _declared(checkpoint: Mapping[str, Any], args: Mapping[str, Any], name: str) -> Any:
    top = checkpoint.get(name)
    nested = args.get(name)
    if top is not None and nested is not None and top != nested:
        raise ValueError(f"checkpoint {name}={top!r} conflicts with args.{name}={nested!r}")
    return top if top is not None else nested


def resolve_checkpoint_contract(checkpoint: Mapping[str, Any]) -> CheckpointContract:
    """Resolve policy dimensions and schema, including metadata-free legacy checkpoints.

    The observation dimension is checked against normalizer buffers and the first
    decoder layer, so incorrect or stale metadata cannot silently select a schema.
    """
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint must be a mapping")
    args = checkpoint.get("args")
    if not isinstance(args, Mapping):
        raise ValueError("checkpoint must contain an 'args' mapping")
    state = checkpoint.get("pi")
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint must contain a 'pi' state dict")

    hist = _positive_integer(args.get("hist"), "checkpoint args.hist")
    goal_frames = _positive_integer(args.get("goal_frames"), "checkpoint args.goal_frames")
    declared_schema = _declared(checkpoint, args, "observation_schema")
    declared_dim = _declared(checkpoint, args, "observation_dim")
    if declared_schema is not None and declared_schema not in _SCHEMA_DIMS:
        raise ValueError(
            f"unknown observation_schema {declared_schema!r}; expected {PAPER_SCHEMA!r} or {LEGACY_SCHEMA!r}"
        )
    if declared_dim is not None:
        declared_dim = _positive_integer(declared_dim, "checkpoint observation_dim")

    dimensions: list[tuple[str, int]] = []
    for name in ("obs_norm.mean", "obs_norm.var"):
        tensor = state.get(name)
        if isinstance(tensor, torch.Tensor) and tensor.ndim == 1:
            dimensions.append((f"pi {name}", tensor.shape[0]))
        elif tensor is not None:
            raise ValueError(f"pi {name} must be a one-dimensional tensor")
    decoder = state.get("dec.0.weight")
    if isinstance(decoder, torch.Tensor):
        if decoder.ndim != 2:
            raise ValueError("pi dec.0.weight must be a matrix")
        decoder_features = decoder.shape[1] - 32
        if decoder_features <= 0 or decoder_features % hist:
            raise ValueError("pi dec.0.weight input shape is incompatible with checkpoint args.hist")
        dimensions.append(("pi dec.0.weight", decoder_features // hist))
    elif decoder is not None:
        raise ValueError("pi dec.0.weight must be a tensor")

    if declared_dim is not None:
        dimensions.append(("checkpoint observation_dim", declared_dim))
    if declared_schema is not None:
        dimensions.append(("checkpoint observation_schema", _SCHEMA_DIMS[declared_schema]))
    if not dimensions:
        raise ValueError("cannot infer observation dimension: checkpoint has no observation metadata or policy shapes")
    obs_dim = dimensions[0][1]
    conflicts = [f"{name}={dimension}" for name, dimension in dimensions if dimension != obs_dim]
    if conflicts:
        raise ValueError(
            f"checkpoint observation shapes are inconsistent: {dimensions[0][0]}={obs_dim}, " + ", ".join(conflicts)
        )
    if obs_dim not in _SCHEMA_DIMS.values():
        raise ValueError(f"unsupported checkpoint observation dimension {obs_dim}; expected 93 or 99")
    inferred_schema = PAPER_SCHEMA if obs_dim == 93 else LEGACY_SCHEMA
    if declared_schema is not None and declared_schema != inferred_schema:
        raise ValueError(f"checkpoint observation_schema {declared_schema!r} does not match observation dimension {obs_dim}")
    return CheckpointContract(declared_schema or inferred_schema, obs_dim, hist, goal_frames)
