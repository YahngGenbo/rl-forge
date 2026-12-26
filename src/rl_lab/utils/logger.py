"""Lightweight experiment logger for scalar metrics."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


class Logger:
    """Write scalar metrics to CSV and optionally TensorBoard.

    Scalars are appended to ``<log_dir>/metrics.csv`` with columns
    ``step,tag,value``. A config snapshot is written to ``<log_dir>/config.json``.
    TensorBoard is optional and only imported when ``use_tensorboard=True``.
    """

    def __init__(
        self,
        log_dir: str | Path,
        *,
        use_tensorboard: bool = False,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_file = (self.log_dir / "metrics.csv").open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._metrics_file)
        self._writer.writerow(["step", "tag", "value"])
        self._metrics_file.flush()
        self._closed = False
        self._tb_writer: Any = None

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb_writer = SummaryWriter(log_dir=str(self.log_dir / "tensorboard"))
            except Exception:
                self._metrics_file.close()
                self._closed = True
                raise

        if config is not None:
            self.log_config(config)

    @property
    def metrics_path(self) -> Path:
        """Path of the CSV file receiving scalar metrics."""
        return self.log_dir / "metrics.csv"

    def log_config(self, config: Mapping[str, Any]) -> None:
        """Save a JSON snapshot of the run configuration."""
        config_path = self.log_dir / "config.json"
        with config_path.open("w", encoding="utf-8") as file:
            json.dump(dict(config), file, ensure_ascii=False, indent=2, default=str)

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        """Record a mapping of ``tag -> scalar`` at the given global ``step``."""
        if self._closed:
            raise RuntimeError("Cannot log to a closed Logger")
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
            raise TypeError(f"step must be an integer, got {type(step).__name__}")
        step = int(step)
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")

        rows: list[tuple[int, str, float]] = []
        for tag, value in metrics.items():
            scalar = float(value)
            rows.append((step, str(tag), scalar))
        if not rows:
            return
        self._writer.writerows(rows)
        self._metrics_file.flush()
        if self._tb_writer is not None:
            for row_step, tag, scalar in rows:
                self._tb_writer.add_scalar(tag, scalar, row_step)

    def finish(self) -> None:
        """Flush and close all writers. Calling it more than once is safe."""
        if self._closed:
            return
        self._metrics_file.flush()
        self._metrics_file.close()
        if self._tb_writer is not None:
            self._tb_writer.close()
        self._closed = True

    def __enter__(self) -> Logger:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.finish()
