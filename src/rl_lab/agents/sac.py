"""Soft Actor-Critic (SAC) with twin critics and automatic entropy tuning."""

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
from rl_lab.networks import make_mlp


class SAC(Agent):
    """Maximum-entropy actor-critic for continuous Box action spaces.

    The actor predicts per-dimension Gaussian parameters for a pre-squash variable
    ``z ~ N(mean, std)`` and outputs ``a = tanh(z) * action_scale + action_bias``.
    Its log-probability includes the tanh change-of-variables term and the
    constant action-scale Jacobian term, so entropy is measured in environment
    action units. By default the entropy target is ``-action_dim - sum(log(scale))``,
    which corresponds to ``-action_dim`` in normalized tanh space.
    """

    def __init__(
        self,
        observation_space: spaces.Space[Any],
        action_space: spaces.Space[Any],
        *,
        hidden_sizes: Sequence[int] = (256, 256),
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        batch_size: int = 256,
        buffer_capacity: int = 100_000,
        learning_starts: int = 1000,
        train_frequency: int = 1,
        alpha: float = 0.2,
        automatic_entropy_tuning: bool = True,
        target_entropy: float | None = None,
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
        max_grad_norm: float | None = None,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ) -> None:
        obs_dim = box_observation_dim(observation_space)
        action_dim, action_low, action_high, action_scale, action_bias = continuous_action_bounds(
            action_space
        )
        if np.any(action_scale <= 0.0):
            raise ValueError("SAC requires every action dimension to have a non-zero range")
        widths = [int(size) for size in hidden_sizes]
        if not widths or any(size <= 0 for size in widths):
            raise ValueError(f"hidden_sizes must be positive integers, got {hidden_sizes!r}")
        if actor_lr <= 0 or critic_lr <= 0 or alpha_lr <= 0:
            raise ValueError("actor_lr, critic_lr and alpha_lr must be positive")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= tau <= 1.0:
            raise ValueError("tau must be in [0, 1]")
        if batch_size <= 0 or buffer_capacity <= 0 or learning_starts < 0 or train_frequency < 1:
            raise ValueError(
                "Invalid batch_size, buffer_capacity, learning_starts or train_frequency"
            )
        if not math.isfinite(float(alpha)) or alpha <= 0.0:
            raise ValueError("alpha must be a finite positive number")
        if not (
            math.isfinite(log_std_min) and math.isfinite(log_std_max) and log_std_min < log_std_max
        ):
            raise ValueError("Require finite log_std_min < log_std_max")
        if target_entropy is not None and not math.isfinite(float(target_entropy)):
            raise ValueError("target_entropy must be finite or None")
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
        self.alpha_lr = float(alpha_lr)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.buffer_capacity = int(buffer_capacity)
        self.learning_starts = int(learning_starts)
        self.train_frequency = int(train_frequency)
        self.alpha = float(alpha)
        self.automatic_entropy_tuning = bool(automatic_entropy_tuning)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.max_grad_norm = None if max_grad_norm is None else float(max_grad_norm)
        self.device = resolve_device(device)
        self.seed = int(seed)

        self.action_low = action_low
        self.action_high = action_high
        self.action_scale = action_scale
        self.action_bias = action_bias
        self._scale_tensor = torch.as_tensor(action_scale, dtype=torch.float32, device=self.device)
        self._bias_tensor = torch.as_tensor(action_bias, dtype=torch.float32, device=self.device)
        self._log_scale_sum = float(np.log(action_scale.astype(np.float64)).sum())
        if target_entropy is None:
            self.target_entropy = -float(action_dim) - self._log_scale_sum
        else:
            self.target_entropy = float(target_entropy)

        # Actor outputs [mean (action_dim), log_std (action_dim)].
        self.actor = make_mlp(
            obs_dim,
            widths,
            2 * action_dim,
            hidden_activation="relu",
            output_activation="identity",
        ).to(self.device)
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
        if self.automatic_entropy_tuning:
            self.log_alpha: nn.Parameter | None = nn.Parameter(
                torch.tensor([math.log(self.alpha)], dtype=torch.float32, device=self.device)
            )
            self.alpha_optimizer: torch.optim.Optimizer | None = torch.optim.Adam(
                [self.log_alpha], lr=self.alpha_lr
            )
        else:
            self.log_alpha = None
            self.alpha_optimizer = None

    def _obs_tensor(self, observation: np.ndarray) -> torch.Tensor:
        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        if array.shape[0] != self.observation_dim:
            expected, got = self.observation_dim, array.shape[0]
            raise ValueError(f"Observation dimension mismatch: expected {expected}, got {got}")
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def _current_alpha(self) -> float:
        if self.log_alpha is None:
            return self.alpha
        return float(self.log_alpha.detach().exp().item())

    def _actor_outputs(self, observation_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.actor(observation_tensor)
        mean = output[:, : self.action_dim]
        log_std = torch.clamp(output[:, self.action_dim :], self.log_std_min, self.log_std_max)
        return mean, log_std

    def _sample(
        self, observation_tensor: torch.Tensor, *, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return an action tensor and (unless deterministic) its log-probability."""
        mean, log_std = self._actor_outputs(observation_tensor)
        if deterministic:
            return torch.tanh(mean) * self._scale_tensor + self._bias_tensor, None
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        z = normal.rsample()
        tanh_z = torch.tanh(z)
        action = tanh_z * self._scale_tensor + self._bias_tensor
        # Log-density of a = scale * tanh(z) + bias via change of variables.
        log_prob = normal.log_prob(z) - torch.log(1.0 - tanh_z.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True) - self._log_scale_sum
        return action, log_prob

    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> np.ndarray:
        with torch.no_grad():
            action_tensor, _ = self._sample(
                self._obs_tensor(observation).unsqueeze(0), deterministic=deterministic
            )
            action = action_tensor.squeeze(0).cpu().numpy().astype(np.float32)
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
        alpha = self._current_alpha()

        with torch.no_grad():
            next_actions, next_log_prob = self._sample(next_observations)
            assert next_log_prob is not None
            next_input = torch.cat([next_observations, next_actions], dim=-1)
            next_q = torch.minimum(
                self.critic_target_1(next_input).squeeze(-1),
                self.critic_target_2(next_input).squeeze(-1),
            )
            soft_next_q = next_q - alpha * next_log_prob.squeeze(-1)
            target_q = rewards + self.gamma * (1.0 - terminated) * soft_next_q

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

        new_actions, log_prob = self._sample(observations)
        assert log_prob is not None
        policy_input = torch.cat([observations, new_actions], dim=-1)
        q_pi = torch.minimum(
            self.critic_1(policy_input).squeeze(-1),
            self.critic_2(policy_input).squeeze(-1),
        )
        actor_loss = (alpha * log_prob.squeeze(-1) - q_pi).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        alpha_loss_value = 0.0
        if self.automatic_entropy_tuning:
            assert self.log_alpha is not None and self.alpha_optimizer is not None
            alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha = self._current_alpha()
            alpha_loss_value = float(alpha_loss.item())

        soft_update(self.critic_target_1, self.critic_1, self.tau)
        soft_update(self.critic_target_2, self.critic_2, self.tau)
        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(alpha),
            "alpha_loss": alpha_loss_value,
            "entropy": float(-log_prob.mean().item()),
            "q_mean": float(((q_1 + q_2) * 0.5).mean().item()),
        }

    def _config(self) -> dict[str, Any]:
        return {
            "observation_space": space_to_dict(self.observation_space),
            "action_space": space_to_dict(self.action_space),
            "hidden_sizes": list(self.hidden_sizes),
            "actor_lr": self.actor_lr,
            "critic_lr": self.critic_lr,
            "alpha_lr": self.alpha_lr,
            "gamma": self.gamma,
            "tau": self.tau,
            "batch_size": self.batch_size,
            "buffer_capacity": self.buffer_capacity,
            "learning_starts": self.learning_starts,
            "train_frequency": self.train_frequency,
            "alpha": self.alpha,
            "automatic_entropy_tuning": self.automatic_entropy_tuning,
            "target_entropy": self.target_entropy,
            "log_std_min": self.log_std_min,
            "log_std_max": self.log_std_max,
            "max_grad_norm": self.max_grad_norm,
            "seed": self.seed,
        }

    def _state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "actor": self.actor.state_dict(),
            "critic_1": self.critic_1.state_dict(),
            "critic_2": self.critic_2.state_dict(),
            "critic_target_1": self.critic_target_1.state_dict(),
            "critic_target_2": self.critic_target_2.state_dict(),
        }
        if self.log_alpha is not None:
            state["log_alpha"] = self.log_alpha.detach().cpu().clone()
        return state

    def save(self, path: str | Path) -> None:
        save_torch_payload(
            path,
            {
                "algorithm": "sac",
                "version": 1,
                "config": self._config(),
                "state_dict": self._state_dict(),
            },
        )

    @classmethod
    def load(cls, path: str | Path, *, device: str | torch.device = "cpu", **kwargs: Any) -> SAC:
        payload = load_torch_payload(path, device=device)
        if payload.get("algorithm") != "sac":
            raise ValueError(f"{path} is not a SAC checkpoint")
        config = dict(payload["config"])
        observation_space = space_from_dict(config.pop("observation_space"))
        action_space = space_from_dict(config.pop("action_space"))
        agent = cls(observation_space, action_space, device=device, **config)
        state = payload["state_dict"]
        agent.actor.load_state_dict(state["actor"])
        agent.critic_1.load_state_dict(state["critic_1"])
        agent.critic_2.load_state_dict(state["critic_2"])
        agent.critic_target_1.load_state_dict(state["critic_target_1"])
        agent.critic_target_2.load_state_dict(state["critic_target_2"])
        for network in (
            agent.actor,
            agent.critic_1,
            agent.critic_2,
            agent.critic_target_1,
            agent.critic_target_2,
        ):
            network.to(agent.device).eval()
        if agent.log_alpha is not None and "log_alpha" in state:
            with torch.no_grad():
                agent.log_alpha.copy_(state["log_alpha"].to(agent.device))
        return agent

    def export_layers(self) -> list[LinearLayer]:
        """Export the deterministic squashed-mean actor with action scaling folded in."""
        return mlp_to_linear_layers(
            self.actor,
            output_rows=slice(0, self.action_dim),
            output_activation="tanh",
            output_scale=self.action_scale,
            output_bias=self.action_bias,
        )
