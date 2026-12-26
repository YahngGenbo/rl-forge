"""Build environments from the ``env`` section of a YAML run config."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import gymnasium as gym

from rl_lab.envs.make_env import make_env


def build_env_from_config(
    env_config: Mapping[str, Any],
    *,
    seed: int | None = None,
    render_mode: str | None = None,
) -> gym.Env:
    """Create an environment using ``id``, wrapper options and extra Gym kwargs."""
    if not isinstance(env_config, Mapping):
        raise TypeError("env config must be a mapping")
    options = dict(env_config)
    if "id" not in options:
        raise ValueError("env config requires an 'id' field")
    env_id = options.pop("id")
    if not isinstance(env_id, str) or not env_id:
        raise ValueError("env.id must be a non-empty string")
    reward_scale = options.pop("reward_scale", 1.0)
    clip_reward = options.pop("clip_reward", None)
    frame_stack = options.pop("frame_stack", None)
    if render_mode is not None:
        options["render_mode"] = render_mode
    return make_env(
        env_id,
        seed=seed,
        reward_scale=reward_scale,
        clip_reward=clip_reward,
        frame_stack=frame_stack,
        **options,
    )
