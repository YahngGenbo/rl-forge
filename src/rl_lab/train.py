"""Config-driven training entry point for DQN, PPO, DDPG, TD3 and SAC."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from rl_lab.agents import DDPG, DQN, PPO, SAC, TD3, Agent, algorithm_names, make_agent
from rl_lab.buffers import ReplayBuffer, RolloutBuffer
from rl_lab.envs import build_env_from_config
from rl_lab.evaluate import evaluate_agent
from rl_lab.utils import Logger, load_config, seed_everything

OFF_POLICY_ALGORITHMS = ("dqn", "ddpg", "td3", "sac")
ON_POLICY_ALGORITHMS = ("ppo",)


def prepare_train_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a raw YAML config, fill documented defaults and normalise names."""
    resolved: dict[str, Any] = deepcopy(dict(config))
    algorithm = resolved.get("algorithm")
    if not isinstance(algorithm, str) or algorithm.lower() not in algorithm_names():
        raise ValueError(
            f"algorithm must be one of ({', '.join(algorithm_names())}), got {algorithm!r}"
        )
    algorithm = algorithm.lower()
    resolved["algorithm"] = algorithm

    env_config = resolved.get("env")
    if not isinstance(env_config, dict) or not isinstance(env_config.get("id"), str):
        raise ValueError("Config requires an 'env' mapping with a string 'id'")
    env_config = dict(env_config)
    env_config.setdefault("reward_scale", 1.0)
    env_config.setdefault("clip_reward", None)
    env_config.setdefault("frame_stack", None)
    resolved["env"] = env_config

    agent_config = dict(resolved.get("agent") or {})
    agent_config.setdefault("device", "cpu")
    resolved["agent"] = agent_config

    train_config = dict(resolved.get("train") or {})
    train_config.setdefault("seed", 0)
    train_config.setdefault("total_steps", 100_000)
    train_config.setdefault("eval_interval", 10_000)
    train_config.setdefault("eval_episodes", 10)
    train_config.setdefault("log_dir", f"runs/{algorithm}_{env_config['id']}")
    train_config.setdefault("deterministic", False)
    train_config.setdefault("use_tensorboard", False)
    train_config.setdefault("torch_threads", None)
    resolved["train"] = train_config

    for name, value in (
        ("total_steps", train_config["total_steps"]),
        ("eval_interval", train_config["eval_interval"]),
        ("eval_episodes", train_config["eval_episodes"]),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"train.{name} must be an integer, got {value!r}")
    if train_config["total_steps"] <= 0:
        raise ValueError("train.total_steps must be positive")
    if train_config["eval_interval"] < 0:
        raise ValueError(
            "train.eval_interval must be non-negative (0 disables periodic evaluation)"
        )
    if train_config["eval_episodes"] < 1:
        raise ValueError("train.eval_episodes must be at least 1")
    if not isinstance(train_config["seed"], int) or isinstance(train_config["seed"], bool):
        raise TypeError("train.seed must be an integer")
    if not isinstance(train_config["deterministic"], bool):
        raise TypeError("train.deterministic must be a boolean")
    if not isinstance(train_config["use_tensorboard"], bool):
        raise TypeError("train.use_tensorboard must be a boolean")
    threads = train_config["torch_threads"]
    if threads is not None and (
        isinstance(threads, bool) or not isinstance(threads, int) or threads < 1
    ):
        raise ValueError("train.torch_threads must be a positive integer or null")
    return resolved


def _evaluate_and_save(
    agent: Agent,
    eval_env: Any,
    *,
    episodes: int,
    eval_seed: int,
    step: int,
    log_dir: Path,
    logger: Logger,
    state: dict[str, Any],
) -> tuple[dict[str, float], bool]:
    metrics = evaluate_agent(agent, eval_env, episodes=episodes, seed=eval_seed, deterministic=True)
    logger.log(
        {
            "eval/mean_return": metrics["mean_return"],
            "eval/std_return": metrics["std_return"],
            "eval/min_return": metrics["min_return"],
            "eval/max_return": metrics["max_return"],
            "eval/mean_length": metrics["mean_length"],
        },
        step=step,
    )
    agent.save(log_dir / "latest.pt")
    improved = metrics["mean_return"] > state["best_return"]
    if improved:
        state["best_return"] = metrics["mean_return"]
        state["best_step"] = step
        agent.save(log_dir / "best.pt")
    return metrics, improved


def _train_off_policy(
    config: dict[str, Any],
    logger: Logger,
    *,
    log_dir: Path,
    seed: int,
) -> dict[str, Any]:
    algorithm = config["algorithm"]
    env_config = config["env"]
    agent_config = dict(config["agent"])
    train_config = config["train"]
    device = agent_config.pop("device", "cpu")
    agent_config.pop("seed", None)
    total_steps = int(train_config["total_steps"])
    eval_interval = int(train_config["eval_interval"])
    eval_episodes = int(train_config["eval_episodes"])
    eval_seed = seed + 10_000

    env = build_env_from_config(env_config, seed=seed)
    eval_env = None
    try:
        observation, _ = env.reset()
        agent = make_agent(
            algorithm,
            env.observation_space,
            env.action_space,
            device=device,
            seed=seed,
            **agent_config,
        )
        if not isinstance(agent, (DQN, DDPG, TD3, SAC)):
            raise TypeError(f"{algorithm} is not an off-policy agent")
        batch_size = int(agent.batch_size)
        buffer = ReplayBuffer(
            agent.buffer_capacity, env.observation_space, env.action_space, seed=seed
        )
        eval_env = build_env_from_config(env_config, seed=eval_seed)

        state: dict[str, Any] = {"best_return": -math.inf, "best_step": 0}
        global_step = 0
        episode_return = 0.0
        episode_length = 0
        metric_sums: dict[str, float] = {}
        metric_counts: dict[str, int] = {}
        last_eval_step = -1
        last_eval_metrics: dict[str, float] | None = None

        while global_step < total_steps:
            action = agent.act(observation, deterministic=False)
            next_observation, reward, terminated, truncated, _ = env.step(action)
            reward_value = float(reward)
            buffer.add(
                observation,
                action,
                reward_value,
                next_observation,
                bool(terminated),
                bool(truncated),
            )
            observation = next_observation
            global_step += 1
            episode_return += reward_value
            episode_length += 1

            if (
                global_step >= agent.learning_starts
                and len(buffer) >= batch_size
                and global_step % agent.train_frequency == 0
            ):
                batch = buffer.sample(batch_size)
                update_metrics = agent.update(batch)
                for key, value in update_metrics.items():
                    if math.isfinite(float(value)):
                        metric_sums[key] = metric_sums.get(key, 0.0) + float(value)
                        metric_counts[key] = metric_counts.get(key, 0) + 1

            if terminated or truncated:
                episode_metrics: dict[str, float] = {
                    "train/episode_return": episode_return,
                    "train/episode_length": float(episode_length),
                }
                for key, total in metric_sums.items():
                    episode_metrics[f"train/{key}"] = total / metric_counts[key]
                logger.log(episode_metrics, step=global_step)
                episode_return = 0.0
                episode_length = 0
                metric_sums.clear()
                metric_counts.clear()
                observation, _ = env.reset()

            if eval_interval > 0 and global_step % eval_interval == 0:
                last_eval_metrics, _ = _evaluate_and_save(
                    agent,
                    eval_env,
                    episodes=eval_episodes,
                    eval_seed=eval_seed,
                    step=global_step,
                    log_dir=log_dir,
                    logger=logger,
                    state=state,
                )
                last_eval_step = global_step

        if metric_counts:
            logger.log(
                {f"train/{key}": total / metric_counts[key] for key, total in metric_sums.items()},
                step=global_step,
            )

        if last_eval_metrics is None or last_eval_step != global_step:
            last_eval_metrics, _ = _evaluate_and_save(
                agent,
                eval_env,
                episodes=eval_episodes,
                eval_seed=eval_seed,
                step=global_step,
                log_dir=log_dir,
                logger=logger,
                state=state,
            )
        agent.save(log_dir / "final.pt")
        return {
            "algorithm": algorithm,
            "env": env_config["id"],
            "seed": seed,
            "total_steps": global_step,
            "best_eval_return": float(state["best_return"]),
            "best_eval_step": int(state["best_step"]),
            "final_eval_return": float(last_eval_metrics["mean_return"]),
            "final_eval_std": float(last_eval_metrics["std_return"]),
            "final_eval_mean_length": float(last_eval_metrics["mean_length"]),
            "eval_episodes": eval_episodes,
        }
    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()


def _train_ppo(
    config: dict[str, Any],
    logger: Logger,
    *,
    log_dir: Path,
    seed: int,
) -> dict[str, Any]:
    env_config = config["env"]
    agent_config = dict(config["agent"])
    train_config = config["train"]
    device = agent_config.pop("device", "cpu")
    agent_config.pop("seed", None)
    total_steps = int(train_config["total_steps"])
    eval_interval = int(train_config["eval_interval"])
    eval_episodes = int(train_config["eval_episodes"])
    eval_seed = seed + 10_000

    env = build_env_from_config(env_config, seed=seed)
    eval_env = None
    try:
        observation, _ = env.reset()
        agent = make_agent(
            "ppo",
            env.observation_space,
            env.action_space,
            device=device,
            seed=seed,
            **agent_config,
        )
        if not isinstance(agent, PPO):
            raise TypeError("Expected a PPO agent")
        if total_steps % agent.n_steps != 0:
            raise ValueError(
                f"PPO total_steps={total_steps} must be a multiple of agent.n_steps={agent.n_steps}"
            )
        rollout = RolloutBuffer(agent.n_steps, env.observation_space, env.action_space)
        eval_env = build_env_from_config(env_config, seed=eval_seed)
        state: dict[str, Any] = {"best_return": -math.inf, "best_step": 0}
        global_step = 0
        episode_return = 0.0
        episode_length = 0
        last_eval_step = -1
        last_eval_metrics: dict[str, float] | None = None

        for _iteration in range(total_steps // agent.n_steps):
            for _step in range(agent.n_steps):
                action, log_prob, value = agent.act_with_details(observation, deterministic=False)
                next_observation, reward, terminated, truncated, _ = env.step(action)
                reward_value = float(reward)
                bootstrap_value = (
                    agent.state_value(next_observation) if truncated and not terminated else 0.0
                )
                rollout.add(
                    observation,
                    action,
                    reward_value,
                    bool(terminated),
                    bool(truncated),
                    log_prob,
                    value,
                    bootstrap_value=bootstrap_value,
                )
                observation = next_observation
                global_step += 1
                episode_return += reward_value
                episode_length += 1
                if terminated or truncated:
                    logger.log(
                        {
                            "train/episode_return": episode_return,
                            "train/episode_length": float(episode_length),
                        },
                        step=global_step,
                    )
                    episode_return = 0.0
                    episode_length = 0
                    observation, _ = env.reset()

            last_value = agent.state_value(observation)
            rollout.compute_gae(last_value, agent.gamma, agent.gae_lambda)
            agent.set_progress(global_step / total_steps)
            update_metrics = agent.update(rollout)
            logger.log(
                {f"train/{key}": value for key, value in update_metrics.items()}, step=global_step
            )
            rollout.reset()

            if eval_interval > 0 and global_step % eval_interval == 0:
                last_eval_metrics, _ = _evaluate_and_save(
                    agent,
                    eval_env,
                    episodes=eval_episodes,
                    eval_seed=eval_seed,
                    step=global_step,
                    log_dir=log_dir,
                    logger=logger,
                    state=state,
                )
                last_eval_step = global_step

        if last_eval_metrics is None or last_eval_step != global_step:
            last_eval_metrics, _ = _evaluate_and_save(
                agent,
                eval_env,
                episodes=eval_episodes,
                eval_seed=eval_seed,
                step=global_step,
                log_dir=log_dir,
                logger=logger,
                state=state,
            )
        agent.save(log_dir / "final.pt")
        return {
            "algorithm": "ppo",
            "env": env_config["id"],
            "seed": seed,
            "total_steps": global_step,
            "best_eval_return": float(state["best_return"]),
            "best_eval_step": int(state["best_step"]),
            "final_eval_return": float(last_eval_metrics["mean_return"]),
            "final_eval_std": float(last_eval_metrics["std_return"]),
            "final_eval_mean_length": float(last_eval_metrics["mean_length"]),
            "eval_episodes": eval_episodes,
        }
    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()


def train_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Train one agent from a config mapping, write artifacts and return a summary."""
    resolved = prepare_train_config(config)
    train_config = resolved["train"]
    seed = int(train_config["seed"])
    log_dir = Path(str(train_config["log_dir"]))
    start_time = time.perf_counter()

    seed_everything(seed, deterministic=bool(train_config["deterministic"]))
    if train_config["torch_threads"] is not None:
        torch.set_num_threads(int(train_config["torch_threads"]))

    with Logger(
        log_dir,
        config=resolved,
        use_tensorboard=bool(train_config["use_tensorboard"]),
    ) as logger:
        if resolved["algorithm"] in ON_POLICY_ALGORITHMS:
            summary = _train_ppo(resolved, logger, log_dir=log_dir, seed=seed)
        elif resolved["algorithm"] in OFF_POLICY_ALGORITHMS:
            summary = _train_off_policy(resolved, logger, log_dir=log_dir, seed=seed)
        else:  # pragma: no cover - guarded by prepare_train_config
            raise ValueError(f"Unsupported algorithm {resolved['algorithm']!r}")

    summary["log_dir"] = str(log_dir)
    summary["wall_time_sec"] = round(time.perf_counter() - start_time, 3)
    (log_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a reinforcement learning agent.")
    parser.add_argument("--config", type=Path, required=True, help="YAML config path")
    parser.add_argument("--seed", type=int, default=None, help="Override train.seed")
    parser.add_argument("--total-steps", type=int, default=None, help="Override train.total_steps")
    parser.add_argument("--log-dir", type=str, default=None, help="Override train.log_dir")
    parser.add_argument(
        "--device", type=str, default=None, help="Override agent.device (cpu/auto/cuda)"
    )
    parser.add_argument(
        "--eval-interval", type=int, default=None, help="Override train.eval_interval"
    )
    parser.add_argument(
        "--eval-episodes", type=int, default=None, help="Override train.eval_episodes"
    )
    parser.add_argument("--threads", type=int, default=None, help="Override train.torch_threads")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_config(args.config)
    train_overrides = {
        "seed": args.seed,
        "total_steps": args.total_steps,
        "log_dir": args.log_dir,
        "eval_interval": args.eval_interval,
        "eval_episodes": args.eval_episodes,
        "torch_threads": args.threads,
    }
    train_section = config.setdefault("train", {})
    if not isinstance(train_section, dict):
        raise ValueError("Config 'train' section must be a mapping")
    for key, value in train_overrides.items():
        if value is not None:
            train_section[key] = value
    if args.device is not None:
        agent_section = config.setdefault("agent", {})
        if not isinstance(agent_section, dict):
            raise ValueError("Config 'agent' section must be a mapping")
        agent_section["device"] = args.device

    summary = train_from_config(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
