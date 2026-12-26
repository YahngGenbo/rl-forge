"""Common interface for all trainable agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

Action = int | np.ndarray


class Agent(ABC):
    """Minimal interface that every algorithm in ``rl_lab`` implements.

    The training loop only relies on these four methods, so new algorithms can be
    plugged in without changing the loop or the evaluation code.
    """

    @abstractmethod
    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> Action:
        """Return an action for a single environment observation.

        Args:
            observation: Observation returned by the environment.
            deterministic: If ``True``, disable exploration noise / stochastic
                sampling and return the greedy or mean action. Used for evaluation.
        """

    @abstractmethod
    def update(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """Run one learning update and return scalar metrics for logging.

        Off-policy and on-policy algorithms receive different arguments here; the
        concrete signature belongs to each implementation.
        """

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist weights and any metadata needed for later inference."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path, **kwargs: Any) -> Agent:
        """Restore an agent previously written by :meth:`save`."""
