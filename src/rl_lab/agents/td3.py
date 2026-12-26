"""Twin Delayed DDPG (TD3): clipped double-Q, target smoothing and delayed updates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from torch import nn

from rl_lab.agents._continuous import (
    build_actor,
    build_critic,
    continuous_batch_tensors,
    soft_update,
)
from rl_lab.agents._utils import (
    box_observation_dim,
    continuous_action_bounds,
    load_torch_payload,
    resolve_device,
    save_torch_payload,
    space_from_dict,
    space_to_dict,
)
from rl_lab.agents.base import Agent
from rl_lab.deploy.mlp import LinearLayer
from rl_lab.deploy.torch_export import mlp_to_linear_layers


class TD3(Agent):
    """Twin Delayed DDPG for continuous control."""

    def __init__(
        self,
        observation_space: spaces.Space[Any],
        action_space: spaces.Space[Any],
        *,
        hidden_sizes: Sequence[int] = (128, 128),
        actor_lr: float = 1e-3,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        batch_size: int = 128,
        buffer_capacity: int = 100_000,
        learning_starts: int = 1000,
        train_frequency: int = 1,
        exploration_noise: float = 0.1,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        max_grad_norm: float | None = 0.5,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ) -> None:
        obs_dim = box_observation_dim(observation_space)
        action_dim, action_low, action_high, action_scale, action_bias = continuous_action_bounds(
            action_space
        )
        widths = [int(size) for size in hidden_sizes]
        if not widths or any(size <= 0 for size in widths):
            raise ValueError(f"hidden_sizes must be positive integers, got {hidden_sizes!r}")
        if actor_lr <= 0 or critic_lr <= 0:
            raise ValueError("actor_lr and critic_lr must be positive")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= tau <= 1.0:
            raise ValueError("tau must be in [0, 1]")
        if batch_size <= 0 or buffer_capacity <= 0 or learning_starts < 0 or train_frequency < 1:
            raise ValueError(
                "Invalid batch_size, buffer_capacity, learning_starts or train_frequency"
            )
        for name, value in (
            ("exploration_noise", exploration_noise),
            ("policy_noise", policy_noise),
            ("noise_clip", noise_clip),
        ):
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
        if policy_delay < 1:
            raise ValueError("policy_delay must be >= 1")
        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive or None")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")

        self.observation_space = observation_space
        self.action_space = action_space
        self.observation_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_sizes = widths
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.buffer_capacity = int(buffer_capacity)
        self.learning_starts = int(learning_starts)
        self.train_frequency = int(train_frequency)
        self.exploration_noise = float(exploration_noise)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.policy_delay = int(policy_delay)
        self.max_grad_norm = None if max_grad_norm is None else float(max_grad_norm)
        self.device = resolve_device(device)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        self.action_low = action_low
        self.action_high = action_high
        self.action_scale = action_scale
        self.action_bias = action_bias
        self._scale_tensor = torch.as_tensor(action_scale, dtype=torch.float32, device=self.device)
        self._bias_tensor = torch.as_tensor(action_bias, dtype=torch.float32, device=self.device)

        self.actor = build_actor(obs_dim, action_dim, widths).to(self.device)
        self.actor_target = build_actor(obs_dim, action_dim, widths).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_target.requires_grad_(False)

        self.critic_1 = build_critic(obs_dim, action_dim, widths).to(self.device)
        self.critic_2 = build_critic(obs_dim, action_dim, widths).to(self.device)
        self.critic_target_1 = build_critic(obs_dim, action_dim, widths).to(self.device)
        self.critic_target_2 = build_critic(obs_dim, action_dim, widths).to(self.device)
        self.critic_target_1.load_state_dict(self.critic_1.state_dict())
        self.critic_target_2.load_state_dict(self.critic_2.state_dict())
        self.critic_target_1.requires_grad_(False)
        self.critic_target_2.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            [*self.critic_1.parameters(), *self.critic_2.parameters()], lr=self.critic_lr
        )
        self._gradient_steps = 0

    def _obs_tensor(self, observation: np.ndarray) -> torch.Tensor:
        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        if array.shape[0] != self.observation_dim:
            expected, got = self.observation_dim, array.shape[0]
            raise ValueError(f"Observation dimension mismatch: expected {expected}, got {got}")
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def _scale_raw(self, raw_action: torch.Tensor) -> torch.Tensor:
        return raw_action * self._scale_tensor + self._bias_tensor

    def _actor_action(
        self, observation: torch.Tensor, actor: nn.Module | None = None
    ) -> torch.Tensor:
        network = self.actor if actor is None else actor
        return self._scale_raw(network(observation))

    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> np.ndarray:
        with torch.no_grad():
            action = (
                self._actor_action(self._obs_tensor(observation).unsqueeze(0))
                .squeeze(0)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
        if not deterministic and self.exploration_noise > 0.0:
            action = action + self._rng.normal(
                0.0, self.exploration_noise, size=action.shape
            ).astype(np.float32)
        return np.clip(action, self.action_low, self.action_high).astype(np.float32)

    def update(self, batch: Mapping[str, np.ndarray]) -> dict[str, float]:
        tensors = continuous_batch_tensors(
            batch,
            self.device,
            observation_dim=self.observation_dim,
            action_dim=self.action_dim,
        )
        observations = tensors["observations"]
        actions = tensors["actions"]
        rewards = tensors["rewards"]
        next_observations = tensors["next_observations"]
        terminated = tensors["terminated"]

        with torch.no_grad():
            raw_next_actions = self.actor_target(next_observations)
            noise = torch.as_tensor(
                self._rng.normal(0.0, self.policy_noise, size=tuple(raw_next_actions.shape)).astype(
                    np.float32
                ),
                dtype=torch.float32,
                device=self.device,
            )
            noise = torch.clamp(noise, -self.noise_clip, self.noise_clip)
            smoothed_raw = torch.clamp(raw_next_actions + noise, -1.0, 1.0)
            next_actions = self._scale_raw(smoothed_raw)
            next_input = torch.cat([next_observations, next_actions], dim=-1)
            next_q_1 = self.critic_target_1(next_input).squeeze(-1)
            next_q_2 = self.critic_target_2(next_input).squeeze(-1)
            next_q = torch.minimum(next_q_1, next_q_2)
            target_q = rewards + self.gamma * (1.0 - terminated) * next_q

        critic_input = torch.cat([observations, actions], dim=-1)
        q_1 = self.critic_1(critic_input).squeeze(-1)
        q_2 = self.critic_2(critic_input).squeeze(-1)
        critic_loss = F.mse_loss(q_1, target_q) + F.mse_loss(q_2, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(
                [*self.critic_1.parameters(), *self.critic_2.parameters()], self.max_grad_norm
            )
        self.critic_optimizer.step()

        self._gradient_steps += 1
        metrics = {
            "critic_loss": float(critic_loss.item()),
            "q_mean": float(((q_1 + q_2) * 0.5).mean().item()),
        }
        if self._gradient_steps % self.policy_delay == 0:
            actor_loss = -self.critic_1(
                torch.cat([observations, self._actor_action(observations)], dim=-1)
            ).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            if self.max_grad_norm is not None:
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.actor_optimizer.step()

            soft_update(self.actor_target, self.actor, self.tau)
            soft_update(self.critic_target_1, self.critic_1, self.tau)
            soft_update(self.critic_target_2, self.critic_2, self.tau)
            metrics["actor_loss"] = float(actor_loss.item())
        return metrics

    def _config(self) -> dict[str, Any]:
        return {
            "observation_space": space_to_dict(self.observation_space),
            "action_space": space_to_dict(self.action_space),
            "hidden_sizes": list(self.hidden_sizes),
            "actor_lr": self.actor_lr,
            "critic_lr": self.critic_lr,
            "gamma": self.gamma,
            "tau": self.tau,
            "batch_size": self.batch_size,
            "buffer_capacity": self.buffer_capacity,
            "learning_starts": self.learning_starts,
            "train_frequency": self.train_frequency,
            "exploration_noise": self.exploration_noise,
            "policy_noise": self.policy_noise,
            "noise_clip": self.noise_clip,
            "policy_delay": self.policy_delay,
            "max_grad_norm": self.max_grad_norm,
            "seed": self.seed,
        }

    def _state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic_1": self.critic_1.state_dict(),
            "critic_2": self.critic_2.state_dict(),
            "critic_target_1": self.critic_target_1.state_dict(),
            "critic_target_2": self.critic_target_2.state_dict(),
        }

    def save(self, path: str | Path) -> None:
        save_torch_payload(
            path,
            {
                "algorithm": "td3",
                "version": 1,
                "config": self._config(),
                "state_dict": self._state_dict(),
            },
        )

    @classmethod
    def load(cls, path: str | Path, *, device: str | torch.device = "cpu", **kwargs: Any) -> TD3:
        payload = load_torch_payload(path, device=device)
        if payload.get("algorithm") != "td3":
            raise ValueError(f"{path} is not a TD3 checkpoint")
        config = dict(payload["config"])
        observation_space = space_from_dict(config.pop("observation_space"))
        action_space = space_from_dict(config.pop("action_space"))
        agent = cls(observation_space, action_space, device=device, **config)
        state = payload["state_dict"]
        agent.actor.load_state_dict(state["actor"])
        agent.actor_target.load_state_dict(state["actor_target"])
        agent.critic_1.load_state_dict(state["critic_1"])
        agent.critic_2.load_state_dict(state["critic_2"])
        agent.critic_target_1.load_state_dict(state["critic_target_1"])
        agent.critic_target_2.load_state_dict(state["critic_target_2"])
        for network in (
            agent.actor,
            agent.actor_target,
            agent.critic_1,
            agent.critic_2,
            agent.critic_target_1,
            agent.critic_target_2,
        ):
            network.to(agent.device).eval()
        return agent

    def export_layers(self) -> list[LinearLayer]:
        """Export the deterministic actor with action scaling folded into its output."""
        return mlp_to_linear_layers(
            self.actor, output_scale=self.action_scale, output_bias=self.action_bias
        )
