"""Hyperparameter schedules as simple callables of the global step."""

from __future__ import annotations

import math
from collections.abc import Callable


def linear_schedule(start: float, end: float, duration: int) -> Callable[[int], float]:
    """Return a linear schedule from ``start`` at step 0 to ``end`` at ``duration``.

    Values after ``duration`` are clamped to ``end``. Useful for epsilon-greedy
    exploration or learning-rate decay.
    """
    start = float(start)
    end = float(end)
    if not math.isfinite(start) or not math.isfinite(end):
        raise ValueError("start and end must be finite numbers")
    if isinstance(duration, bool) or not isinstance(duration, int):
        raise TypeError("duration must be an integer")
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")

    def schedule(step: int) -> float:
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")
        progress = min(step / duration, 1.0)
        return start + (end - start) * progress

    return schedule
