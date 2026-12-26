"""Fixed-horizon rollout storage with Generalized Advantage Estimation (GAE)."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray


class RolloutBuffer:
    """Store ``capacity`` on-policy transitions and compute GAE advantages.

    Observations are stored as float32 with their original Box shape. Actions are
    stored as int64 indices for ``Discrete`` spaces and as float32 vectors with the
    flattened Box shape otherwise. ``terminated`` and ``truncated`` are kept as
    separate float32 masks; GAE bootstraps through truncations and only masks true
    terminations, matching :class:`rl_lab.ReplayBuffer`.
    """

    def __init__(
        self,
        capacity: int,
        observation_space: spaces.Space[Any],
        action_space: spaces.Space[Any],
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)):
            raise TypeError("capacity must be an integer")
        capacity = int(capacity)
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if not isinstance(observation_space, spaces.Box):
            raise NotImplementedError(
                "RolloutBuffer supports Box observation spaces only, "
                f"got {type(observation_space).__name__}"
            )

        self._capacity = capacity
        self.observation_space = observation_space
        self.action_space = action_space
        self._observation_shape: tuple[int, ...] = tuple(observation_space.shape)
        self._position = 0

        self.observations: NDArray[np.float32] = np.zeros(
            (capacity, *self._observation_shape), dtype=np.float32
        )
        if isinstance(action_space, spaces.Box):
            self._action_kind = "box"
            self._action_shape: tuple[int, ...] = tuple(action_space.shape)
            self._action_dim = int(np.prod(self._action_shape, dtype=np.int64))
            self.actions: NDArray[Any] = np.zeros((capacity, self._action_dim), dtype=np.float32)
        elif isinstance(action_space, spaces.Discrete):
            self._action_kind = "discrete"
            self._action_shape = ()
            self._action_dim = 1
            self._num_discrete_actions = int(action_space.n)
            self.actions = np.zeros((capacity,), dtype=np.int64)
        else:
            raise NotImplementedError(
                "RolloutBuffer supports Box or Discrete action spaces only, "
                f"got {type(action_space).__name__}"
            )

        self.rewards: NDArray[np.float32] = np.zeros(capacity, dtype=np.float32)
        self.terminated: NDArray[np.float32] = np.zeros(capacity, dtype=np.float32)
        self.truncated: NDArray[np.float32] = np.zeros(capacity, dtype=np.float32)
        self.log_probs: NDArray[np.float32] = np.zeros(capacity, dtype=np.float32)
        self.values: NDArray[np.float32] = np.zeros(capacity, dtype=np.float32)
        self.bootstrap_values: NDArray[np.float32] = np.zeros(capacity, dtype=np.float32)
        self.returns: NDArray[np.float32] = np.zeros(capacity, dtype=np.float32)
        self.advantages: NDArray[np.float32] = np.zeros(capacity, dtype=np.float32)

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return self._position

    @property
    def is_full(self) -> bool:
        return self._position == self._capacity

    def reset(self) -> None:
        """Forget stored transitions and reset the write cursor to zero."""
        self._position = 0

    def add(
        self,
        observation: NDArray[Any],
        action: int | NDArray[Any],
        reward: float,
        terminated: bool,
        truncated: bool,
        log_prob: float,
        value: float,
        bootstrap_value: float = 0.0,
    ) -> None:
        """Append one transition. Raises ``RuntimeError`` when the buffer is full.

        ``bootstrap_value`` is the critic value of the observation *after* a
        time-limit truncation. Store it before resetting the environment so GAE
        bootstraps from the real boundary state rather than the next episode.
        """
        if self._position >= self._capacity:
            raise RuntimeError("RolloutBuffer is full; call reset() before adding more data")
        observation_array = np.asarray(observation, dtype=np.float32)
        if observation_array.shape != self._observation_shape:
            raise ValueError(
                f"observation shape {observation_array.shape} does not match "
                f"expected {self._observation_shape}"
            )
        if self._action_kind == "discrete":
            action_array = np.asarray(action)
            if action_array.ndim != 0 or not np.issubdtype(action_array.dtype, np.integer):
                raise ValueError("Discrete action must be an integer scalar")
            action_value = int(action_array.item())
            if not 0 <= action_value < self._num_discrete_actions:
                upper = self._num_discrete_actions - 1
                raise ValueError(f"Discrete action {action_value} is outside [0, {upper}]")
            self.actions[self._position] = action_value
        else:
            action_array = np.asarray(action, dtype=np.float32)
            if action_array.shape != self._action_shape:
                raise ValueError(
                    f"action shape {action_array.shape} does not match "
                    f"expected {self._action_shape}"
                )
            self.actions[self._position] = action_array.reshape(-1)

        index = self._position
        self.observations[index] = observation_array
        self.rewards[index] = float(reward)
        self.terminated[index] = float(bool(terminated))
        self.truncated[index] = float(bool(truncated))
        self.log_probs[index] = float(log_prob)
        self.values[index] = float(value)
        self.bootstrap_values[index] = float(bootstrap_value)
        self._position += 1

    def compute_gae(
        self, last_value: float, gamma: float, gae_lambda: float
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Compute and store returns and GAE(``gamma``, ``gae_lambda``) advantages.

        Args:
            last_value: Critic value of the observation following the final stored
                transition. It is used when the final transition is neither
                terminated nor truncated. Truncated transitions bootstrap from
                their own stored ``bootstrap_value`` instead.
            gamma: Discount factor in ``[0, 1]``.
            gae_lambda: GAE trace decay in ``[0, 1]``.

        Returns:
            ``(returns, advantages)`` views into the buffer's stored arrays.
        """
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError(f"gae_lambda must be in [0, 1], got {gae_lambda}")
        length = self._position
        if length == 0:
            raise ValueError("Cannot compute GAE on an empty rollout buffer")

        advantages = np.zeros(length, dtype=np.float32)
        running_advantage = 0.0
        for index in reversed(range(length)):
            terminated = float(self.terminated[index])
            truncated = float(self.truncated[index])
            if terminated > 0.0:
                next_value = 0.0
                continuation = 0.0
            elif truncated > 0.0:
                next_value = float(self.bootstrap_values[index])
                continuation = 0.0
            elif index + 1 < length:
                next_value = float(self.values[index + 1])
                continuation = 1.0
            else:
                next_value = float(last_value)
                continuation = 1.0
            delta = float(self.rewards[index]) + gamma * next_value - float(self.values[index])
            running_advantage = delta + gamma * gae_lambda * continuation * running_advantage
            advantages[index] = running_advantage
        returns = advantages + self.values[:length]
        self.advantages[:length] = advantages
        self.returns[:length] = returns
        return self.returns[:length], self.advantages[:length]
