"""Factory for creating configured Gymnasium environments."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym

from rl_lab.envs.wrappers import FrameStack, RewardScale, SeedOnFirstReset


def make_env(
    env_id: str,
    *,
    seed: int | None = None,
    reward_scale: float = 1.0,
    clip_reward: float | None = None,
    frame_stack: int | None = None,
    **env_kwargs: Any,
) -> gym.Env:
    """Create a Gymnasium environment with optional wrappers.

    Args:
        env_id: Gymnasium environment id, e.g. ``"CartPole-v1"``.
        seed: If given, the first ``reset()`` uses this seed and the action space
            is seeded with it. Later ``reset()`` calls continue the environment RNG.
        reward_scale: Positive multiplier applied to every reward.
        clip_reward: Optional positive bound; rewards are clipped after scaling.
        frame_stack: Optional number of recent observations to stack on a trailing
            axis. Requires a Box observation space.
        **env_kwargs: Forwarded to :func:`gymnasium.make` (e.g. ``render_mode``).

    Returns:
        The wrapped environment. Always call ``env.close()`` when finished.
    """
    if isinstance(reward_scale, bool) or not isinstance(reward_scale, (int, float)):
        raise TypeError("reward_scale must be a number")
    if not math.isfinite(float(reward_scale)) or float(reward_scale) <= 0:
        raise ValueError(f"reward_scale must be a finite positive number, got {reward_scale}")
    if clip_reward is not None:
        if isinstance(clip_reward, bool) or not isinstance(clip_reward, (int, float)):
            raise TypeError("clip_reward must be a number or None")
        if not math.isfinite(float(clip_reward)) or float(clip_reward) <= 0:
            raise ValueError(f"clip_reward must be a finite positive number, got {clip_reward}")
    if frame_stack is not None:
        if isinstance(frame_stack, bool) or not isinstance(frame_stack, int):
            raise TypeError("frame_stack must be an integer or None")
        if frame_stack < 1:
            raise ValueError(f"frame_stack must be at least 1, got {frame_stack}")

    env: gym.Env = gym.make(env_id, **env_kwargs)
    try:
        if reward_scale != 1.0 or clip_reward is not None:
            env = RewardScale(env, scale=reward_scale, clip=clip_reward)
        if frame_stack is not None and frame_stack > 1:
            env = FrameStack(env, num_stack=frame_stack)
        if seed is not None:
            env = SeedOnFirstReset(env, seed)
    except Exception:
        env.close()
        raise
    return env
