"""Small, composable environment wrappers used across algorithms."""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray


class RewardScale(gym.RewardWrapper):
    """Multiply rewards by ``scale`` and optionally clip them to ``[-clip, clip]``.

    Clipping is applied after scaling.
    """

    def __init__(self, env: gym.Env, scale: float = 1.0, clip: float | None = None) -> None:
        super().__init__(env)
        scale = float(scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"scale must be a finite positive number, got {scale}")
        if clip is not None:
            clip = float(clip)
            if not np.isfinite(clip) or clip <= 0:
                raise ValueError(f"clip must be a finite positive number or None, got {clip}")
        self.scale = scale
        self.clip = clip

    def reward(self, reward: float) -> float:
        scaled = float(reward) * self.scale
        if self.clip is not None:
            scaled = float(np.clip(scaled, -self.clip, self.clip))
        return scaled


class FrameStack(gym.ObservationWrapper):
    """Stack the most recent ``num_stack`` Box observations on a trailing axis.

    For an observation of shape ``(d,)`` the wrapped observation has shape
    ``(d, num_stack)``, with the newest frame in the last column. This targets
    vector-state environments; image stacking with channel-first layouts is not
    handled yet and will be added when an algorithm needs it.
    """

    def __init__(self, env: gym.Env, num_stack: int = 4) -> None:
        super().__init__(env)
        if isinstance(num_stack, bool) or not isinstance(num_stack, (int, np.integer)):
            raise TypeError("num_stack must be an integer")
        num_stack = int(num_stack)
        if num_stack < 1:
            raise ValueError(f"num_stack must be at least 1, got {num_stack}")
        if not isinstance(self.observation_space, spaces.Box):
            raise TypeError(
                "FrameStack currently supports Box observation spaces only, "
                f"got {type(self.observation_space).__name__}"
            )

        self.num_stack = num_stack
        low = np.repeat(np.asarray(self.observation_space.low)[..., None], num_stack, axis=-1)
        high = np.repeat(np.asarray(self.observation_space.high)[..., None], num_stack, axis=-1)
        self.observation_space = spaces.Box(low=low, high=high, dtype=self.observation_space.dtype)
        self._frames: deque[NDArray[Any]] = deque(maxlen=num_stack)

    def reset(self, **kwargs: Any) -> tuple[NDArray[Any], dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self._frames = deque(
            [np.asarray(observation, dtype=self.observation_space.dtype)] * self.num_stack,
            maxlen=self.num_stack,
        )
        return self.observation(observation), info

    def observation(self, observation: NDArray[Any]) -> NDArray[Any]:
        self._frames.append(np.asarray(observation, dtype=self.observation_space.dtype))
        return np.stack(self._frames, axis=-1)


class SeedOnFirstReset(gym.Wrapper):
    """Seed an environment on its first ``reset`` call and seed its action space."""

    def __init__(self, env: gym.Env, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("seed must be an integer")
        super().__init__(env)
        self._seed = int(seed)
        self._has_seeded = False
        self.action_space.seed(self._seed)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[Any], dict[str, Any]]:
        if not self._has_seeded:
            if seed is None:
                seed = self._seed
            self._has_seeded = True
        return self.env.reset(seed=seed, options=options)
