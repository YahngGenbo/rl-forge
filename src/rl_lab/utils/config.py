"""YAML configuration loading, saving and recursive merging."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

Config = dict[str, Any]


def load_config(path: str | Path) -> Config:
    """Load a YAML mapping from ``path``. An empty file yields ``{}``."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Config root must be a mapping, got {type(data).__name__} in {config_path}"
        )
    return data


def save_config(config: Mapping[str, Any], path: str | Path) -> None:
    """Write ``config`` to ``path`` as human-readable YAML, creating parent directories."""
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(dict(config), file, sort_keys=False, allow_unicode=True)


def merge_config(base: Mapping[str, Any], updates: Mapping[str, Any]) -> Config:
    """Recursively merge ``updates`` into a deep copy of ``base``.

    Nested mappings are merged key by key; any other value in ``updates`` replaces
    the corresponding value in ``base``. Neither input is modified.
    """
    merged: Config = deepcopy(dict(base))
    for key, value in updates.items():
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, Mapping):
            merged[key] = merge_config(current, value)
        else:
            merged[key] = deepcopy(value)
    return merged
