"""Shared helpers for neural agents: checkpoints, devices, spaces and bounds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from gymnasium import spaces


def resolve_device(device: str | torch.device | None) -> torch.device:
    """Resolve ``"auto"``, ``None`` or an explicit device string to a torch device."""
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but torch.cuda.is_available() is False")
    return resolved


def ensure_parent(path: str | Path) -> Path:
    """Create the parent directory of ``path`` if needed and return the path."""
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def save_torch_payload(path: str | Path, payload: dict[str, Any]) -> None:
    """Save a plain-dict checkpoint, creating parent directories."""
    torch.save(payload, ensure_parent(path))


def load_torch_payload(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a trusted checkpoint written by this project on ``device``."""
    loaded = torch.load(Path(path), map_location=torch.device(device), weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"Checkpoint {path} does not contain a mapping")
    return loaded


def box_observation_dim(observation_space: spaces.Space[Any]) -> int:
    """Validate a Box observation space and return its flattened dimension."""
    if not isinstance(observation_space, spaces.Box):
        raise NotImplementedError(
            f"Expected a Box observation space, got {type(observation_space).__name__}"
        )
    if getattr(observation_space, "is_np_array", None) is not None:
        raise NotImplementedError("Array-backed Box observation spaces are not supported")
    dim = int(np.prod(observation_space.shape, dtype=np.int64))
    if dim <= 0:
        raise ValueError(
            f"Observation space must have positive dimension, got {observation_space.shape}"
        )
    return dim


def continuous_action_bounds(
    action_space: spaces.Space[Any],
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate a finite 1-D Box action space and return scaling coefficients.

    Returns:
        ``(action_dim, low, high, scale, bias)`` where
        ``action = tanh(raw) * scale + bias`` maps ``[-1, 1]`` onto the Box bounds.
    """
    if not isinstance(action_space, spaces.Box):
        raise NotImplementedError(f"Expected a Box action space, got {type(action_space).__name__}")
    if len(action_space.shape) != 1:
        raise NotImplementedError(
            f"Only 1-D Box action spaces are supported, got shape {action_space.shape}"
        )
    low = np.asarray(action_space.low, dtype=np.float32).reshape(-1)
    high = np.asarray(action_space.high, dtype=np.float32).reshape(-1)
    action_dim = int(action_space.shape[0])
    if action_dim <= 0:
        raise ValueError("Action space must have positive dimension")
    if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
        raise ValueError("Continuous agents require finite Box action bounds")
    if np.any(low > high):
        raise ValueError("Action space lower bounds must not exceed upper bounds")
    scale = ((high - low) / 2.0).astype(np.float32)
    bias = ((high + low) / 2.0).astype(np.float32)
    return action_dim, low, high, scale, bias


def space_to_dict(space: spaces.Space[Any]) -> dict[str, Any]:
    """Serialize the Box/Discrete spaces used by this project into plain Python data."""
    if isinstance(space, spaces.Box):
        return {
            "type": "Box",
            "shape": list(space.shape),
            "low": np.asarray(space.low, dtype=np.float64).reshape(-1).tolist(),
            "high": np.asarray(space.high, dtype=np.float64).reshape(-1).tolist(),
            "dtype": np.dtype(space.dtype).name,
        }
    if isinstance(space, spaces.Discrete):
        return {"type": "Discrete", "n": int(space.n)}
    raise NotImplementedError(f"Cannot serialize space of type {type(space).__name__}")


def space_from_dict(data: dict[str, Any]) -> spaces.Space[Any]:
    """Rebuild a space previously encoded with :func:`space_to_dict`."""
    space_type = data.get("type")
    if space_type == "Discrete":
        return spaces.Discrete(int(data["n"]))
    if space_type == "Box":
        dtype = np.dtype(str(data["dtype"]))
        shape = tuple(int(size) for size in data["shape"])
        low = np.asarray(data["low"], dtype=dtype).reshape(shape)
        high = np.asarray(data["high"], dtype=dtype).reshape(shape)
        return spaces.Box(low=low, high=high, shape=shape, dtype=dtype)
    raise ValueError(f"Unknown serialized space type: {space_type!r}")
