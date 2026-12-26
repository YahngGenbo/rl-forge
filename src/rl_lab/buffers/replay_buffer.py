"""Vectorised ring buffer for off-policy reinforcement learning."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray


class ReplayBuffer:
    """Fixed-capacity replay buffer storing transitions in preallocated NumPy arrays.

    Supported spaces:
        * observations: :class:`gymnasium.spaces.Box` (vectors, images, ...);
        * actions: :class:`gymnasium.spaces.Box` or
          :class:`gymnasium.spaces.Discrete`.

    ``terminated`` and ``truncated`` are stored separately as float32 masks
    (``1.0`` means true). Off-policy bootstrapping must use ``terminated`` only:
    a truncated episode was cut by the time limit, not ended by the environment.
    """

    def __init__(
        self,
        capacity: int,
        observation_space: spaces.Space[Any],
        action_space: spaces.Space[Any],
        *,
        seed: int | None = None,
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)):
            raise TypeError("capacity must be an integer")
        capacity = int(capacity)
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")

        if not isinstance(observation_space, spaces.Box):
            raise NotImplementedError(
                "ReplayBuffer currently supports Box observation spaces only, "
                f"got {type(observation_space).__name__}"
            )
        observation_dtype = np.dtype(observation_space.dtype)
        if observation_dtype.hasobject:
            raise ValueError("observation dtype cannot hold Python objects")

        if isinstance(action_space, spaces.Box):
            self._action_kind = "box"
            action_dtype = np.dtype(action_space.dtype)
            if action_dtype.hasobject:
                raise ValueError("action dtype cannot hold Python objects")
            action_shape: tuple[int, ...] = tuple(action_space.shape)
        elif isinstance(action_space, spaces.Discrete):
            self._action_kind = "discrete"
            action_dtype = np.dtype(np.int64)
            action_shape = ()
            self._num_discrete_actions = int(action_space.n)
        else:
            raise NotImplementedError(
                "ReplayBuffer supports Box or Discrete action spaces only, "
                f"got {type(action_space).__name__}"
            )

        self._capacity = capacity
        self._observation_shape: tuple[int, ...] = tuple(observation_space.shape)
        self._action_shape = action_shape
        self._observation_dtype = observation_dtype
        self._action_dtype = action_dtype

        self._observations = np.empty((capacity, *self._observation_shape), dtype=observation_dtype)
        self._next_observations = np.empty(
            (capacity, *self._observation_shape), dtype=observation_dtype
        )
        self._actions = np.empty((capacity, *action_shape), dtype=action_dtype)
        self._rewards = np.empty(capacity, dtype=np.float32)
        self._terminated = np.empty(capacity, dtype=np.float32)
        self._truncated = np.empty(capacity, dtype=np.float32)

        self._next_index = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    @property
    def capacity(self) -> int:
        """Maximum number of transitions that can be stored."""
        return self._capacity

    @property
    def size(self) -> int:
        """Number of transitions currently stored."""
        return self._size

    @property
    def is_full(self) -> bool:
        """Whether the buffer has reached its capacity."""
        return self._size == self._capacity

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        observation: NDArray[Any],
        action: int | NDArray[Any],
        reward: float,
        next_observation: NDArray[Any],
        terminated: bool,
        truncated: bool = False,
    ) -> None:
        """Store one transition, overwriting the oldest entry when full.

        Args:
            observation: Current observation, shape ``(*observation_shape,)``.
            action: Discrete action index or Box action array.
            reward: Scalar reward for this transition.
            next_observation: Observation after taking the action.
            terminated: True if the episode ended because of the environment.
            truncated: True if the episode was cut short (e.g. time limit).
        """
        observation_array = np.asarray(observation)
        if observation_array.shape != self._observation_shape:
            raise ValueError(
                f"observation shape {observation_array.shape} does not match "
                f"expected shape {self._observation_shape}"
            )
        next_array = np.asarray(next_observation)
        if next_array.shape != self._observation_shape:
            raise ValueError(
                f"next_observation shape {next_array.shape} does not match "
                f"expected shape {self._observation_shape}"
            )

        if self._action_kind == "discrete":
            action_array = np.asarray(action)
            if action_array.ndim != 0 or not np.issubdtype(action_array.dtype, np.integer):
                raise ValueError(
                    "Discrete actions must be an integer scalar, "
                    f"got array with shape {action_array.shape} and dtype {action_array.dtype}"
                )
            action_value = int(action_array.item())
            if not 0 <= action_value < self._num_discrete_actions:
                raise ValueError(
                    f"Discrete action {action_value} is outside "
                    f"[0, {self._num_discrete_actions - 1}]"
                )
            stored_action: int | NDArray[Any] = action_value
        else:
            action_array = np.asarray(action)
            if action_array.shape != self._action_shape:
                raise ValueError(
                    f"action shape {action_array.shape} does not match "
                    f"expected shape {self._action_shape}"
                )
            stored_action = action_array

        index = self._next_index
        self._observations[index] = observation_array
        self._next_observations[index] = next_array
        self._actions[index] = stored_action
        self._rewards[index] = float(reward)
        self._terminated[index] = float(bool(terminated))
        self._truncated[index] = float(bool(truncated))

        self._next_index = (index + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(
        self,
        batch_size: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> dict[str, NDArray[Any]]:
        """Sample transitions uniformly with replacement.

        Args:
            batch_size: Number of transitions to draw.
            rng: Optional NumPy generator. Defaults to the buffer's own generator
                seeded in ``__init__``.

        Returns:
            A dict with arrays ``observations``, ``actions``, ``rewards``,
            ``next_observations``, ``terminated`` and ``truncated``. The first
            dimension of every array equals ``batch_size``.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
            raise TypeError("batch_size must be an integer")
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if batch_size > self._size:
            raise ValueError(
                f"Cannot sample {batch_size} transitions from a buffer of size {self._size}"
            )

        generator = self._rng if rng is None else rng
        indices = generator.integers(0, self._size, size=batch_size)
        return {
            "observations": self._observations[indices],
            "actions": self._actions[indices],
            "rewards": self._rewards[indices],
            "next_observations": self._next_observations[indices],
            "terminated": self._terminated[indices],
            "truncated": self._truncated[indices],
        }
