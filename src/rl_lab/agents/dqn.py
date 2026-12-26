"""Deep Q-Network family: vanilla DQN, Double DQN and Dueling DQN."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from torch import nn

from rl_lab.agents._utils import (
    box_observation_dim,
    load_torch_payload,
    resolve_device,
    save_torch_payload,
    space_from_dict,
    space_to_dict,
)
from rl_lab.agents.base import Agent
from rl_lab.deploy.mlp import LinearLayer
from rl_lab.deploy.torch_export import mlp_to_linear_layers
from rl_lab.networks import make_mlp


class _DuelingQNetwork(nn.Module):
    """Shared trunk with separate state-value and action-advantage heads."""

    def __init__(
        self,
        obs_dim: int,
        hidden_sizes: Sequence[int],
        action_dim: int,
        *,
        orthogonal_init: bool = False,
    ) -> None:
        super().__init__()
        widths = list(hidden_sizes)
        if not widths:
            raise ValueError("Dueling DQN requires at least one hidden layer")
        self.trunk = make_mlp(
            obs_dim,
            widths[:-1],
            widths[-1],
            hidden_activation="relu",
            output_activation="relu",
            orthogonal_init=orthogonal_init,
            output_gain=1.0,
        )
        self.value_head = nn.Linear(widths[-1], 1)
        self.advantage_head = nn.Linear(widths[-1], action_dim)
        if orthogonal_init:
            for head in (self.value_head, self.advantage_head):
                nn.init.orthogonal_(head.weight, gain=1.0)
                nn.init.zeros_(head.bias)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        features = self.trunk(observation)
        values = self.value_head(features)
        advantages = self.advantage_head(features)
        return values + advantages - advantages.mean(dim=-1, keepdim=True)


class DQN(Agent):
    """Deep Q-Network learner for Box observations and Discrete actions.

    ``double=True`` uses the online network to select the next greedy action and
    the target network to evaluate it. ``dueling=True`` switches to a dueling
    architecture. The replay buffer is owned by the training loop; ``update``
    consumes a batch sampled from :class:`rl_lab.ReplayBuffer`.

    Epsilon decays linearly from ``epsilon_start`` to ``epsilon_end`` over
    ``epsilon_decay_steps`` stochastic ``act`` calls. The target network is
    synchronised every ``target_update_interval`` gradient updates.
    """

    def __init__(
        self,
        observation_space: spaces.Space[Any],
        action_space: spaces.Space[Any],
        *,
        hidden_sizes: Sequence[int] = (128, 128),
        learning_rate: float = 5e-4,
        gamma: float = 0.99,
        batch_size: int = 128,
        buffer_capacity: int = 100_000,
        learning_starts: int = 1000,
        train_frequency: int = 1,
        target_update_interval: int = 500,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 10_000,
        double: bool = True,
        dueling: bool = True,
        max_grad_norm: float = 10.0,
        orthogonal_init: bool = False,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ) -> None:
        obs_dim = box_observation_dim(observation_space)
        if not isinstance(action_space, spaces.Discrete):
            raise NotImplementedError(
                f"DQN requires a Discrete action space, got {type(action_space).__name__}"
            )
        widths = [int(size) for size in hidden_sizes]
        if not widths or any(size <= 0 for size in widths):
            raise ValueError(f"hidden_sizes must be positive integers, got {hidden_sizes!r}")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if buffer_capacity <= 0:
            raise ValueError("buffer_capacity must be positive")
        if learning_starts < 0:
            raise ValueError("learning_starts must be non-negative")
        if train_frequency < 1 or target_update_interval < 1:
            raise ValueError("train_frequency and target_update_interval must be >= 1")
        if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
            raise ValueError("epsilon values must satisfy 0 <= epsilon_end <= epsilon_start <= 1")
        if epsilon_decay_steps < 1:
            raise ValueError("epsilon_decay_steps must be >= 1")
        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")

        self.observation_space = observation_space
        self.action_space = action_space
        self.observation_dim = obs_dim
        self.action_dim = int(action_space.n)
        self.hidden_sizes = widths
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.buffer_capacity = int(buffer_capacity)
        self.learning_starts = int(learning_starts)
        self.train_frequency = int(train_frequency)
        self.target_update_interval = int(target_update_interval)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay_steps = int(epsilon_decay_steps)
        self.double = bool(double)
        self.dueling = bool(dueling)
        self.max_grad_norm = float(max_grad_norm)
        self.orthogonal_init = bool(orthogonal_init)
        self.device = resolve_device(device)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._online_steps = 0
        self._gradient_steps = 0

        if self.dueling:
            self.q_network: nn.Module = _DuelingQNetwork(
                obs_dim, widths, self.action_dim, orthogonal_init=self.orthogonal_init
            )
        else:
            self.q_network = make_mlp(
                obs_dim,
                widths,
                self.action_dim,
                hidden_activation="relu",
                orthogonal_init=self.orthogonal_init,
                output_gain=1.0,
            )
        self.q_network = self.q_network.to(self.device)
        self.target_network = self._build_target_copy()
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=self.learning_rate)

    def _build_target_copy(self) -> nn.Module:
        if self.dueling:
            target: nn.Module = _DuelingQNetwork(
                self.observation_dim,
                self.hidden_sizes,
                self.action_dim,
                orthogonal_init=self.orthogonal_init,
            )
        else:
            target = make_mlp(
                self.observation_dim,
                self.hidden_sizes,
                self.action_dim,
                hidden_activation="relu",
                orthogonal_init=self.orthogonal_init,
                output_gain=1.0,
            )
        target.load_state_dict(self.q_network.state_dict())
        target.requires_grad_(False)
        return target.to(self.device)

    @property
    def exploration_rate(self) -> float:
        """Current epsilon for the next stochastic action selection."""
        progress = min(self._online_steps / self.epsilon_decay_steps, 1.0)
        return float(self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress)

    def _obs_tensor(self, observation: np.ndarray) -> torch.Tensor:
        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> int:
        if not deterministic:
            epsilon = self.exploration_rate
            self._online_steps += 1
            if self._rng.random() < epsilon:
                return int(self._rng.integers(self.action_dim))
        with torch.no_grad():
            q_values = self.q_network(self._obs_tensor(observation).unsqueeze(0))
            return int(torch.argmax(q_values, dim=-1).item())

    def update(self, batch: Mapping[str, np.ndarray]) -> dict[str, float]:
        """Perform one TD update on a batch sampled from the replay buffer."""
        rewards_np = np.asarray(batch["rewards"], dtype=np.float32).reshape(-1)
        batch_size = int(rewards_np.shape[0])
        if batch_size == 0:
            raise ValueError("Cannot update DQN from an empty batch")
        observations_np = np.asarray(batch["observations"], dtype=np.float32)
        next_observations_np = np.asarray(batch["next_observations"], dtype=np.float32)
        if (
            observations_np.ndim < 2
            or observations_np.shape[0] != batch_size
            or int(np.prod(observations_np.shape[1:], dtype=np.int64)) != self.observation_dim
        ):
            raise ValueError(
                f"Observation batch must have shape ({batch_size}, *obs_shape) with "
                f"{self.observation_dim} flattened features, got {observations_np.shape}"
            )
        if (
            next_observations_np.ndim < 2
            or next_observations_np.shape[0] != batch_size
            or int(np.prod(next_observations_np.shape[1:], dtype=np.int64)) != self.observation_dim
        ):
            raise ValueError(
                f"Next-observation batch must have {self.observation_dim} flattened features, "
                f"got {next_observations_np.shape}"
            )

        observations = torch.as_tensor(
            observations_np.reshape(batch_size, -1),
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(
            np.asarray(batch["actions"], dtype=np.int64).reshape(-1),
            dtype=torch.long,
            device=self.device,
        )
        rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device)
        next_observations = torch.as_tensor(
            next_observations_np.reshape(batch_size, -1),
            dtype=torch.float32,
            device=self.device,
        )
        terminated = torch.as_tensor(
            np.asarray(batch["terminated"], dtype=np.float32).reshape(-1),
            dtype=torch.float32,
            device=self.device,
        )
        if (
            actions.shape[0] != batch_size
            or rewards.shape[0] != batch_size
            or terminated.shape[0] != batch_size
        ):
            raise ValueError("Batch arrays must share the same batch dimension")

        with torch.no_grad():
            if self.double:
                next_actions = self.q_network(next_observations).argmax(dim=1, keepdim=True)
                next_q = self.target_network(next_observations).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_network(next_observations).max(dim=1).values
            targets = rewards + self.gamma * (1.0 - terminated) * next_q

        q_values = self.q_network(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self._gradient_steps += 1
        if self._gradient_steps % self.target_update_interval == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return {
            "loss": float(loss.item()),
            "q_mean": float(q_values.mean().item()),
            "epsilon": float(self.exploration_rate),
        }

    def _config(self) -> dict[str, Any]:
        return {
            "observation_space": space_to_dict(self.observation_space),
            "action_space": space_to_dict(self.action_space),
            "hidden_sizes": list(self.hidden_sizes),
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "batch_size": self.batch_size,
            "buffer_capacity": self.buffer_capacity,
            "learning_starts": self.learning_starts,
            "train_frequency": self.train_frequency,
            "target_update_interval": self.target_update_interval,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay_steps": self.epsilon_decay_steps,
            "double": self.double,
            "dueling": self.dueling,
            "max_grad_norm": self.max_grad_norm,
            "orthogonal_init": self.orthogonal_init,
            "seed": self.seed,
        }

    def save(self, path: str | Path) -> None:
        save_torch_payload(
            path,
            {
                "algorithm": "dqn",
                "version": 1,
                "config": self._config(),
                "state_dict": self.q_network.state_dict(),
            },
        )

    @classmethod
    def load(cls, path: str | Path, *, device: str | torch.device = "cpu", **kwargs: Any) -> DQN:
        payload = load_torch_payload(path, device=device)
        if payload.get("algorithm") != "dqn":
            raise ValueError(f"{path} is not a DQN checkpoint")
        config = dict(payload["config"])
        observation_space = space_from_dict(config.pop("observation_space"))
        action_space = space_from_dict(config.pop("action_space"))
        agent = cls(observation_space, action_space, device=device, **config)
        agent.q_network.load_state_dict(payload["state_dict"])
        agent.q_network.to(agent.device).eval()
        agent.target_network.load_state_dict(agent.q_network.state_dict())
        return agent

    def export_layers(self) -> list[LinearLayer]:
        """Return the greedy Q-network as exportable dense layers.

        For dueling networks, the two heads and the Q-value recombination are
        represented as two extra linear layers, giving an exactly equivalent MLP.
        """
        if not self.dueling:
            return mlp_to_linear_layers(self.q_network)
        assert isinstance(self.q_network, _DuelingQNetwork)
        trunk_layers = mlp_to_linear_layers(self.q_network.trunk)
        value_weight = self.q_network.value_head.weight.detach().cpu().float().numpy()
        value_bias = self.q_network.value_head.bias.detach().cpu().float().numpy()
        advantage_weight = self.q_network.advantage_head.weight.detach().cpu().float().numpy()
        advantage_bias = self.q_network.advantage_head.bias.detach().cpu().float().numpy()
        combined = LinearLayer(
            weight=np.concatenate([value_weight, advantage_weight], axis=0).astype(np.float32),
            bias=np.concatenate([value_bias, advantage_bias]).astype(np.float32),
            activation="identity",
        )
        n = self.action_dim
        recombination = np.zeros((n, 1 + n), dtype=np.float32)
        recombination[:, 0] = 1.0
        recombination[:, 1:] = np.eye(n, dtype=np.float32) - np.full(
            (n, n), 1.0 / n, dtype=np.float32
        )
        final = LinearLayer(
            weight=recombination,
            bias=np.zeros(n, dtype=np.float32),
            activation="identity",
        )
        return [*trunk_layers, combined, final]
