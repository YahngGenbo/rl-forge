"""Deterministic policy evaluation helpers and command line entry point."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from rl_lab.agents import Agent, load_agent
from rl_lab.envs import build_env_from_config
from rl_lab.utils import load_config


def evaluate_agent(
    agent: Agent,
    env: gym.Env,
    *,
    episodes: int = 10,
    seed: int = 0,
    deterministic: bool = True,
) -> dict[str, float]:
    """Run complete episodes and aggregate episode returns and lengths.

    Episode ``i`` is reset with ``seed + i`` so repeated calls on the same set
    of initial states are directly comparable. The caller owns and closes ``env``.
    """
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError(f"episodes must be a positive integer, got {episodes!r}")
    returns: list[float] = []
    lengths: list[int] = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        episode_return = 0.0
        episode_length = 0
        while True:
            action = agent.act(observation, deterministic=deterministic)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            episode_length += 1
            if terminated or truncated:
                break
        returns.append(episode_return)
        lengths.append(episode_length)

    returns_array = np.asarray(returns, dtype=np.float64)
    lengths_array = np.asarray(lengths, dtype=np.float64)
    return {
        "mean_return": float(returns_array.mean()),
        "std_return": float(returns_array.std(ddof=0)),
        "min_return": float(returns_array.min()),
        "max_return": float(returns_array.max()),
        "mean_length": float(lengths_array.mean()),
        "episodes": float(episodes),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a saved rl-forge agent.")
    parser.add_argument(
        "--config", type=Path, required=True, help="YAML run config (env section is used)"
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Checkpoint saved by an agent"
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample from the policy instead of using deterministic actions",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if "env" not in config or not isinstance(config["env"], dict):
        raise ValueError(f"{args.config} must define an 'env' mapping")
    agent = load_agent(args.checkpoint, device="cpu")
    env = build_env_from_config(config["env"], seed=args.seed)
    try:
        metrics = evaluate_agent(
            agent,
            env,
            episodes=args.episodes,
            seed=args.seed,
            deterministic=not args.stochastic,
        )
    finally:
        env.close()

    result: dict[str, Any] = {
        "algorithm": type(agent).__name__.lower(),
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "deterministic": not args.stochastic,
        **metrics,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
