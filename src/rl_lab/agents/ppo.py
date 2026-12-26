"""Proximal Policy Optimization with GAE, clipped surrogate and value clipping."""

from __future__ import annotations

import math
from collections.abc import Sequence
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
from rl_lab.agents.base import Action, Agent
from rl_lab.buffers.rollout_buffer import RolloutBuffer
from rl_lab.deploy.mlp import LinearLayer
from rl_lab.deploy.torch_export import mlp_to_linear_layers
from rl_lab.networks import make_mlp


class PPO(Agent):
    """Actor-critic PPO for Box observations with Discrete or 1-D Box actions.

    The actor outputs action logits for ``Discrete`` spaces. For ``Box`` spaces it
    outputs a Gaussian mean and learns a state-independent diagonal ``log_std``.
    Deterministic evaluation returns the greedy action (discrete) or the clipped
    Gaussian mean (continuous). Rollout collection and GAE live in the training
    loop and :class:`rl_lab.RolloutBuffer`; ``update`` runs ``n_epochs`` passes over
    a filled rollout buffer.
    """

    def __init__(
        self,
        observation_space: spaces.Space[Any],
        action_space: spaces.Space[Any],
        *,
        hidden_sizes: Sequence[int] = (64, 64),
        hidden_activation: str = "tanh",
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        clip_value_loss: bool = True,
        value_coef: float = 0.5,
        entropy_coef: float = 0.0,
        max_grad_norm: float = 0.5,
        n_steps: int = 2048,
        n_epochs: int = 10,
        minibatch_size: int = 64,
        normalize_advantage: bool = True,
        target_kl: float | None = None,
        log_std_init: float = 0.0,
        anneal_lr: bool = True,
        orthogonal_init: bool = True,
        policy_output_gain: float = 0.01,
        critic_output_gain: float = 1.0,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ) -> None:
        obs_dim = box_observation_dim(observation_space)
        if isinstance(action_space, spaces.Discrete):
            self.is_discrete = True
            action_dim = int(action_space.n)
            if action_dim <= 0:
                raise ValueError("Discrete action space must contain at least one action")
            self.action_low = np.zeros(action_dim, dtype=np.float32)
            self.action_high = np.zeros(action_dim, dtype=np.float32)
        elif isinstance(action_space, spaces.Box):
            self.is_discrete = False
            if len(action_space.shape) != 1 or action_space.shape[0] <= 0:
                raise NotImplementedError(
                    f"PPO supports 1-D Box action spaces only, got shape {action_space.shape}"
                )
            action_dim = int(action_space.shape[0])
            self.action_low = np.asarray(action_space.low, dtype=np.float32).reshape(-1)
            self.action_high = np.asarray(action_space.high, dtype=np.float32).reshape(-1)
            if np.any(np.isnan(self.action_low)) or np.any(np.isnan(self.action_high)):
                raise ValueError("Box action bounds must not contain NaN")
            if np.any(self.action_low > self.action_high):
                raise ValueError("Box action lower bounds must not exceed upper bounds")
        else:
            raise NotImplementedError(
                f"PPO requires Discrete or Box actions, got {type(action_space).__name__}"
            )

        widths = [int(size) for size in hidden_sizes]
        if not widths or any(size <= 0 for size in widths):
            raise ValueError(f"hidden_sizes must be positive integers, got {hidden_sizes!r}")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
        if not 0.0 < clip_coef <= 1.0:
            raise ValueError("clip_coef must be in (0, 1]")
        if value_coef < 0 or entropy_coef < 0:
            raise ValueError("value_coef and entropy_coef must be non-negative")
        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if n_steps <= 0 or n_epochs < 1 or not 0 < minibatch_size <= n_steps:
            raise ValueError("Require n_steps > 0, n_epochs >= 1 and 0 < minibatch_size <= n_steps")
        if target_kl is not None and target_kl <= 0:
            raise ValueError("target_kl must be positive or None")
        if not math.isfinite(float(log_std_init)):
            raise ValueError("log_std_init must be finite")
        if policy_output_gain < 0 or critic_output_gain <= 0:
            raise ValueError("policy_output_gain must be >= 0 and critic_output_gain > 0")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")

        self.observation_space = observation_space
        self.action_space = action_space
        self.observation_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_sizes = widths
        self.hidden_activation = hidden_activation
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_coef = float(clip_coef)
        self.clip_value_loss = bool(clip_value_loss)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.n_steps = int(n_steps)
        self.n_epochs = int(n_epochs)
        self.minibatch_size = int(minibatch_size)
        self.normalize_advantage = bool(normalize_advantage)
        self.target_kl = None if target_kl is None else float(target_kl)
        self.log_std_init = float(log_std_init)
        self.anneal_lr = bool(anneal_lr)
        self.orthogonal_init = bool(orthogonal_init)
        self.policy_output_gain = float(policy_output_gain)
        self.critic_output_gain = float(critic_output_gain)
        self.seed = int(seed)
        self.device = resolve_device(device)

        self.actor = make_mlp(
            obs_dim,
            widths,
            action_dim,
            hidden_activation=hidden_activation,
            orthogonal_init=self.orthogonal_init,
            output_gain=self.policy_output_gain,
        ).to(self.device)
        self.critic = make_mlp(
            obs_dim,
            widths,
            1,
            hidden_activation=hidden_activation,
            orthogonal_init=self.orthogonal_init,
            output_gain=self.critic_output_gain,
        ).to(self.device)
        if self.is_discrete:
            self.log_std: nn.Parameter | None = None
            parameters: list[nn.Parameter] = list(self.actor.parameters())
        else:
            self.log_std = nn.Parameter(
                torch.full(
                    (action_dim,), self.log_std_init, dtype=torch.float32, device=self.device
                )
            )
            parameters = [*self.actor.parameters(), self.log_std]
        self.optimizer = torch.optim.Adam(parameters, lr=self.learning_rate)

    def set_progress(self, progress: float) -> None:
        """Linearly anneal the learning rate to zero when ``anneal_lr`` is enabled.

        Args:
            progress: Fraction of training completed in ``[0, 1]``. Values outside
                the interval are clamped.
        """
        if not self.anneal_lr:
            return
        fraction = min(max(float(progress), 0.0), 1.0)
        learning_rate = self.learning_rate * (1.0 - fraction)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

    def _obs_tensor(self, observation: np.ndarray) -> torch.Tensor:
        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        if array.shape[0] != self.observation_dim:
            expected, got = self.observation_dim, array.shape[0]
            raise ValueError(f"Observation dimension mismatch: expected {expected}, got {got}")
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def _distribution(self, observation_tensor: torch.Tensor) -> torch.distributions.Distribution:
        if self.is_discrete:
            return torch.distributions.Categorical(logits=self.actor(observation_tensor))
        mean = self.actor(observation_tensor)
        assert self.log_std is not None
        std = torch.exp(self.log_std).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def act_with_details(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> tuple[Action, float, float]:
        """Select an action and return ``(action, log_prob, value)`` for rollouts."""
        observation_tensor = self._obs_tensor(observation).unsqueeze(0)
        with torch.no_grad():
            value = float(self.critic(observation_tensor).item())
            if self.is_discrete:
                logits = self.actor(observation_tensor)
                distribution = torch.distributions.Categorical(logits=logits)
                if deterministic:
                    action_tensor = torch.argmax(logits, dim=-1)
                else:
                    action_tensor = distribution.sample()
                return (
                    int(action_tensor.item()),
                    float(distribution.log_prob(action_tensor).item()),
                    value,
                )

            mean = self.actor(observation_tensor)
            assert self.log_std is not None
            distribution = torch.distributions.Normal(mean, torch.exp(self.log_std).expand_as(mean))
            if deterministic:
                action_array = np.clip(
                    mean.squeeze(0).cpu().numpy(), self.action_low, self.action_high
                ).astype(np.float32)
            else:
                sample = distribution.sample().squeeze(0).cpu().numpy()
                action_array = np.clip(sample, self.action_low, self.action_high).astype(np.float32)
            action_tensor = torch.as_tensor(action_array, dtype=torch.float32, device=self.device)
            log_prob = float(distribution.log_prob(action_tensor).sum(dim=-1).item())
            return action_array, log_prob, value

    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> Action:
        action, _, _ = self.act_with_details(observation, deterministic=deterministic)
        return action

    def state_value(self, observation: np.ndarray) -> float:
        """Return the critic value ``V(s)`` without tracking gradients."""
        observation_tensor = self._obs_tensor(observation).unsqueeze(0)
        with torch.no_grad():
            return float(self.critic(observation_tensor).item())

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        """Run PPO epochs over a rollout buffer whose returns/advantages are computed."""
        length = len(buffer)
        if length == 0:
            raise ValueError("Cannot update PPO from an empty rollout buffer")
        device = self.device
        observations = torch.as_tensor(
            buffer.observations[:length].reshape(length, -1), dtype=torch.float32, device=device
        )
        if self.is_discrete:
            actions = torch.as_tensor(
                buffer.actions[:length].reshape(-1), dtype=torch.long, device=device
            )
        else:
            actions = torch.as_tensor(
                buffer.actions[:length].reshape(length, self.action_dim),
                dtype=torch.float32,
                device=device,
            )
        old_log_probs = torch.as_tensor(
            buffer.log_probs[:length], dtype=torch.float32, device=device
        )
        old_values = torch.as_tensor(buffer.values[:length], dtype=torch.float32, device=device)
        returns = torch.as_tensor(buffer.returns[:length], dtype=torch.float32, device=device)
        advantages = torch.as_tensor(buffer.advantages[:length], dtype=torch.float32, device=device)
        if self.normalize_advantage and length > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        parameters = list(self.actor.parameters()) + list(self.critic.parameters())
        if self.log_std is not None:
            parameters.append(self.log_std)

        totals = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
        }
        total_samples = 0
        epochs_run = 0
        for _epoch in range(self.n_epochs):
            epoch_stats = {key: 0.0 for key in totals}
            epoch_samples = 0
            permutation = torch.randperm(length, device=device)
            for start in range(0, length, self.minibatch_size):
                indices = permutation[start : start + self.minibatch_size]
                batch_size = int(indices.numel())
                if batch_size == 0:
                    break
                batch_observations = observations[indices]
                batch_actions = actions[indices]
                batch_old_log_probs = old_log_probs[indices]
                batch_old_values = old_values[indices]
                batch_returns = returns[indices]
                batch_advantages = advantages[indices]

                if self.is_discrete:
                    distribution = torch.distributions.Categorical(
                        logits=self.actor(batch_observations)
                    )
                    new_log_probs = distribution.log_prob(batch_actions)
                    entropy = distribution.entropy().mean()
                else:
                    mean = self.actor(batch_observations)
                    assert self.log_std is not None
                    distribution = torch.distributions.Normal(
                        mean, torch.exp(self.log_std).expand_as(mean)
                    )
                    new_log_probs = distribution.log_prob(batch_actions).sum(dim=-1)
                    entropy = distribution.entropy().sum(dim=-1).mean()

                new_values = self.critic(batch_observations).squeeze(-1)
                log_ratio = new_log_probs - batch_old_log_probs
                ratio = torch.exp(log_ratio)

                surrogate_1 = -batch_advantages * ratio
                surrogate_2 = -batch_advantages * torch.clamp(
                    ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef
                )
                policy_loss = torch.max(surrogate_1, surrogate_2).mean()

                if self.clip_value_loss:
                    clipped_values = batch_old_values + torch.clamp(
                        new_values - batch_old_values, -self.clip_coef, self.clip_coef
                    )
                    value_loss_unclipped = (new_values - batch_returns).pow(2)
                    value_loss_clipped = (clipped_values - batch_returns).pow(2)
                    value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
                else:
                    value_loss = 0.5 * F.mse_loss(new_values, batch_returns)

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_fraction = ((ratio - 1.0).abs() > self.clip_coef).float().mean().item()
                batch_stats = {
                    "policy_loss": float(policy_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "entropy": float(entropy.item()),
                    "approx_kl": float(approx_kl),
                    "clip_fraction": float(clip_fraction),
                }
                for key, value in batch_stats.items():
                    epoch_stats[key] += value * batch_size
                epoch_samples += batch_size

            if epoch_samples == 0:
                break
            for key in totals:
                totals[key] += epoch_stats[key]
            total_samples += epoch_samples
            epochs_run += 1
            epoch_kl = epoch_stats["approx_kl"] / epoch_samples
            if self.target_kl is not None and epoch_kl > self.target_kl:
                break

        denominator = max(total_samples, 1)
        return {
            "policy_loss": totals["policy_loss"] / denominator,
            "value_loss": totals["value_loss"] / denominator,
            "entropy": totals["entropy"] / denominator,
            "approx_kl": totals["approx_kl"] / denominator,
            "clip_fraction": totals["clip_fraction"] / denominator,
            "epochs": float(epochs_run),
        }

    def _config(self) -> dict[str, Any]:
        return {
            "observation_space": space_to_dict(self.observation_space),
            "action_space": space_to_dict(self.action_space),
            "hidden_sizes": list(self.hidden_sizes),
            "hidden_activation": self.hidden_activation,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_coef": self.clip_coef,
            "clip_value_loss": self.clip_value_loss,
            "value_coef": self.value_coef,
            "entropy_coef": self.entropy_coef,
            "max_grad_norm": self.max_grad_norm,
            "n_steps": self.n_steps,
            "n_epochs": self.n_epochs,
            "minibatch_size": self.minibatch_size,
            "normalize_advantage": self.normalize_advantage,
            "target_kl": self.target_kl,
            "log_std_init": self.log_std_init,
            "anneal_lr": self.anneal_lr,
            "orthogonal_init": self.orthogonal_init,
            "policy_output_gain": self.policy_output_gain,
            "critic_output_gain": self.critic_output_gain,
            "seed": self.seed,
        }

    def save(self, path: str | Path) -> None:
        state: dict[str, Any] = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }
        if self.log_std is not None:
            state["log_std"] = self.log_std.detach().cpu().clone()
        save_torch_payload(
            path,
            {"algorithm": "ppo", "version": 1, "config": self._config(), "state_dict": state},
        )

    @classmethod
    def load(cls, path: str | Path, *, device: str | torch.device = "cpu", **kwargs: Any) -> PPO:
        payload = load_torch_payload(path, device=device)
        if payload.get("algorithm") != "ppo":
            raise ValueError(f"{path} is not a PPO checkpoint")
        config = dict(payload["config"])
        observation_space = space_from_dict(config.pop("observation_space"))
        action_space = space_from_dict(config.pop("action_space"))
        agent = cls(observation_space, action_space, device=device, **config)
        state = payload["state_dict"]
        agent.actor.load_state_dict(state["actor"])
        agent.critic.load_state_dict(state["critic"])
        agent.actor.to(agent.device).eval()
        agent.critic.to(agent.device).eval()
        if agent.log_std is not None:
            if "log_std" not in state:
                raise ValueError("Continuous PPO checkpoint is missing log_std")
            with torch.no_grad():
                agent.log_std.copy_(state["log_std"].to(agent.device))
        return agent

    def export_layers(self) -> list[LinearLayer]:
        """Export the deterministic actor: greedy logits or Gaussian mean network."""
        return mlp_to_linear_layers(self.actor)
