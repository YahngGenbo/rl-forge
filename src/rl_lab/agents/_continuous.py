"""Building blocks shared by DDPG, TD3 and SAC."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from rl_lab.networks import make_mlp


def build_actor(
    observation_dim: int,
    action_dim: int,
    hidden_sizes: Sequence[int],
) -> nn.Sequential:
    """Deterministic actor mapping observations to ``tanh`` outputs in ``[-1, 1]``."""
    return make_mlp(
        observation_dim,
        hidden_sizes,
        action_dim,
        hidden_activation="relu",
        output_activation="tanh",
    )


def build_critic(
    observation_dim: int,
    action_dim: int,
    hidden_sizes: Sequence[int],
) -> nn.Sequential:
    """Action-value network consuming ``concat(observation, action)``."""
    return make_mlp(
        observation_dim + action_dim,
        hidden_sizes,
        1,
        hidden_activation="relu",
        output_activation="identity",
    )


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """Polyak averaging: ``target = tau * source + (1 - tau) * target``."""
    with torch.no_grad():
        for target_param, source_param in zip(
            target.parameters(), source.parameters(), strict=True
        ):
            target_param.data.mul_(1.0 - tau).add_(source_param.data, alpha=tau)


def continuous_batch_tensors(
    batch: Mapping[str, np.ndarray],
    device: torch.device,
    *,
    observation_dim: int,
    action_dim: int,
) -> dict[str, Tensor]:
    """Convert a replay-buffer batch to validated float32 tensors on ``device``."""
    rewards_np = np.asarray(batch["rewards"], dtype=np.float32).reshape(-1)
    batch_size = int(rewards_np.shape[0])
    if batch_size == 0:
        raise ValueError("Cannot update from an empty batch")
    observations = torch.as_tensor(
        np.asarray(batch["observations"], dtype=np.float32).reshape(batch_size, -1),
        dtype=torch.float32,
        device=device,
    )
    next_observations = torch.as_tensor(
        np.asarray(batch["next_observations"], dtype=np.float32).reshape(batch_size, -1),
        dtype=torch.float32,
        device=device,
    )
    actions = torch.as_tensor(
        np.asarray(batch["actions"], dtype=np.float32).reshape(batch_size, -1),
        dtype=torch.float32,
        device=device,
    )
    rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=device)
    terminated = torch.as_tensor(
        np.asarray(batch["terminated"], dtype=np.float32).reshape(-1),
        dtype=torch.float32,
        device=device,
    )
    if observations.shape[1] != observation_dim or next_observations.shape[1] != observation_dim:
        raise ValueError(
            f"Observation batch width must be {observation_dim}, "
            f"got {observations.shape[1]} and {next_observations.shape[1]}"
        )
    if actions.shape[1] != action_dim:
        raise ValueError(f"Action batch width must be {action_dim}, got {actions.shape[1]}")
    if rewards.shape[0] != batch_size or terminated.shape[0] != batch_size:
        raise ValueError("Batch arrays must share the same batch dimension")
    return {
        "observations": observations,
        "actions": actions,
        "rewards": rewards,
        "next_observations": next_observations,
        "terminated": terminated,
    }
