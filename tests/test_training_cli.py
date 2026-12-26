import csv
import json
from pathlib import Path

import numpy as np
import pytest

from rl_lab.agents import DQN, load_agent
from rl_lab.envs import make_env
from rl_lab.evaluate import evaluate_agent
from rl_lab.evaluate import main as evaluate_main
from rl_lab.train import main as train_main
from rl_lab.train import prepare_train_config, train_from_config
from rl_lab.utils import save_config


def read_metrics(log_dir: Path) -> list[dict[str, str]]:
    with (log_dir / "metrics.csv").open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def dqn_smoke_config(log_dir: Path) -> dict:
    return {
        "algorithm": "dqn",
        "env": {"id": "CartPole-v1"},
        "agent": {
            "hidden_sizes": [8],
            "learning_rate": 0.001,
            "batch_size": 4,
            "buffer_capacity": 100,
            "learning_starts": 5,
            "train_frequency": 1,
            "target_update_interval": 2,
            "epsilon_decay_steps": 10,
            "double": True,
            "dueling": True,
            "device": "cpu",
        },
        "train": {
            "seed": 0,
            "total_steps": 24,
            "eval_interval": 12,
            "eval_episodes": 1,
            "log_dir": str(log_dir),
            "torch_threads": 1,
        },
    }


def test_prepare_train_config_fills_defaults_and_validates():
    resolved = prepare_train_config({"algorithm": "DQN", "env": {"id": "CartPole-v1"}})
    assert resolved["algorithm"] == "dqn"
    assert resolved["env"] == {
        "id": "CartPole-v1",
        "reward_scale": 1.0,
        "clip_reward": None,
        "frame_stack": None,
    }
    assert resolved["agent"]["device"] == "cpu"
    assert resolved["train"]["seed"] == 0
    assert resolved["train"]["total_steps"] == 100_000
    assert resolved["train"]["eval_interval"] == 10_000
    assert resolved["train"]["eval_episodes"] == 10
    assert resolved["train"]["log_dir"] == "runs/dqn_CartPole-v1"
    assert resolved["train"]["deterministic"] is False
    assert resolved["train"]["torch_threads"] is None

    with pytest.raises(ValueError, match="algorithm must be one of"):
        prepare_train_config({"algorithm": "a2c", "env": {"id": "CartPole-v1"}})
    with pytest.raises(ValueError, match="'env' mapping"):
        prepare_train_config({"algorithm": "dqn"})
    with pytest.raises(ValueError, match="total_steps"):
        prepare_train_config(
            {"algorithm": "dqn", "env": {"id": "CartPole-v1"}, "train": {"total_steps": 0}}
        )
    with pytest.raises(ValueError, match="eval_interval"):
        prepare_train_config(
            {"algorithm": "dqn", "env": {"id": "CartPole-v1"}, "train": {"eval_interval": -1}}
        )
    with pytest.raises(TypeError):
        prepare_train_config(
            {"algorithm": "dqn", "env": {"id": "CartPole-v1"}, "train": {"seed": "zero"}}
        )
    with pytest.raises(ValueError, match="torch_threads"):
        prepare_train_config(
            {"algorithm": "dqn", "env": {"id": "CartPole-v1"}, "train": {"torch_threads": 0}}
        )


def test_train_dqn_end_to_end_and_evaluate_loaded_agent(tmp_path: Path):
    log_dir = tmp_path / "dqn_run"
    config = dqn_smoke_config(log_dir)
    summary = train_from_config(config)

    assert summary["algorithm"] == "dqn"
    assert summary["env"] == "CartPole-v1"
    assert summary["total_steps"] == 24
    assert summary["seed"] == 0
    assert summary["wall_time_sec"] > 0
    assert summary["best_eval_return"] >= summary["final_eval_return"]
    for name in (
        "metrics.csv",
        "config.json",
        "summary.json",
        "best.pt",
        "latest.pt",
        "final.pt",
    ):
        assert (log_dir / name).is_file(), name

    rows = read_metrics(log_dir)
    tags = {row["tag"] for row in rows}
    assert {
        "train/episode_return",
        "train/episode_length",
        "train/loss",
        "train/q_mean",
        "train/epsilon",
        "eval/mean_return",
        "eval/std_return",
        "eval/mean_length",
    } <= tags
    eval_steps = sorted({int(row["step"]) for row in rows if row["tag"] == "eval/mean_return"})
    assert eval_steps == [12, 24]
    saved_config = json.loads((log_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_config["train"]["total_steps"] == 24
    assert saved_config["train"]["torch_threads"] == 1
    assert isinstance(json.loads((log_dir / "summary.json").read_text(encoding="utf-8")), dict)

    loaded = load_agent(log_dir / "best.pt")
    assert isinstance(loaded, DQN)
    env = make_env("CartPole-v1", seed=0)
    try:
        metrics = evaluate_agent(loaded, env, episodes=2, seed=5)
    finally:
        env.close()
    assert metrics["episodes"] == 2.0
    assert 1.0 <= metrics["mean_length"] <= 500.0
    assert metrics["min_return"] <= metrics["mean_return"] <= metrics["max_return"]
    assert metrics["std_return"] >= 0.0


def test_train_from_config_does_not_mutate_caller_config(tmp_path: Path):
    config = dqn_smoke_config(tmp_path / "unchanged")
    original = json.loads(json.dumps(config))
    train_from_config(config)
    assert config == original


def test_train_ppo_smoke_with_gae_and_annealing(tmp_path: Path):
    log_dir = tmp_path / "ppo_run"
    config = {
        "algorithm": "ppo",
        "env": {"id": "CartPole-v1"},
        "agent": {
            "hidden_sizes": [8, 8],
            "hidden_activation": "tanh",
            "learning_rate": 0.0003,
            "n_steps": 8,
            "n_epochs": 1,
            "minibatch_size": 4,
            "anneal_lr": True,
            "orthogonal_init": False,
            "device": "cpu",
        },
        "train": {
            "seed": 0,
            "total_steps": 16,
            "eval_interval": 8,
            "eval_episodes": 1,
            "log_dir": str(log_dir),
            "torch_threads": 1,
        },
    }
    summary = train_from_config(config)
    assert summary["algorithm"] == "ppo"
    assert summary["total_steps"] == 16
    for name in ("best.pt", "latest.pt", "final.pt", "summary.json", "metrics.csv"):
        assert (log_dir / name).is_file(), name
    rows = read_metrics(log_dir)
    tags = {row["tag"] for row in rows}
    assert {
        "train/policy_loss",
        "train/value_loss",
        "train/entropy",
        "train/approx_kl",
        "train/clip_fraction",
        "train/epochs",
        "eval/mean_return",
        "eval/std_return",
        "eval/mean_length",
    } <= tags
    assert sorted({int(row["step"]) for row in rows if row["tag"] == "eval/mean_return"}) == [
        8,
        16,
    ]
    loaded = load_agent(log_dir / "final.pt")
    assert type(loaded).__name__ == "PPO"


def test_train_ppo_requires_total_steps_multiple_of_rollout(tmp_path: Path):
    config = {
        "algorithm": "ppo",
        "env": {"id": "CartPole-v1"},
        "agent": {
            "hidden_sizes": [8],
            "n_steps": 8,
            "n_epochs": 1,
            "minibatch_size": 4,
        },
        "train": {"total_steps": 10, "eval_interval": 0, "log_dir": str(tmp_path / "bad_ppo")},
    }
    with pytest.raises(ValueError, match="multiple"):
        train_from_config(config)


@pytest.mark.parametrize(
    ("algorithm", "extra"),
    [
        ("ddpg", {}),
        ("td3", {}),
        ("sac", {"alpha": 0.2, "automatic_entropy_tuning": True}),
    ],
)
def test_train_continuous_agents_smoke(tmp_path: Path, algorithm: str, extra: dict):
    log_dir = tmp_path / f"{algorithm}_run"
    config = {
        "algorithm": algorithm,
        "env": {"id": "Pendulum-v1"},
        "agent": {
            "hidden_sizes": [8, 8],
            "batch_size": 4,
            "buffer_capacity": 100,
            "learning_starts": 4,
            "train_frequency": 1,
            "device": "cpu",
            **extra,
        },
        "train": {
            "seed": 0,
            "total_steps": 10,
            "eval_interval": 0,
            "eval_episodes": 1,
            "log_dir": str(log_dir),
            "torch_threads": 1,
        },
    }
    summary = train_from_config(config)
    assert summary["algorithm"] == algorithm
    assert summary["total_steps"] == 10
    rows = read_metrics(log_dir)
    tags = {row["tag"] for row in rows}
    assert {"train/critic_loss", "eval/mean_return", "eval/std_return", "eval/mean_length"} <= tags
    assert (log_dir / "best.pt").is_file() and (log_dir / "final.pt").is_file()
    loaded = load_agent(log_dir / "final.pt")
    assert type(loaded).__name__.lower() == algorithm


def test_train_cli_overrides_and_summary_output(tmp_path: Path, capsys):
    config_path = tmp_path / "dqn_cli.yaml"
    config = dqn_smoke_config(tmp_path / "unused_log_dir")
    config["train"]["total_steps"] = 1000
    save_config(config, config_path)
    log_dir = tmp_path / "cli_run"
    exit_code = train_main(
        [
            "--config",
            str(config_path),
            "--total-steps",
            "16",
            "--eval-interval",
            "8",
            "--eval-episodes",
            "1",
            "--log-dir",
            str(log_dir),
            "--threads",
            "1",
        ]
    )
    assert exit_code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["total_steps"] == 16
    assert printed["eval_episodes"] == 1
    saved_config = json.loads((log_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_config["train"]["log_dir"] == str(log_dir)
    assert saved_config["train"]["torch_threads"] == 1


def test_evaluate_cli_writes_json(tmp_path: Path, capsys):
    env = make_env("CartPole-v1", seed=0)
    try:
        agent = DQN(
            env.observation_space,
            env.action_space,
            hidden_sizes=(8,),
            epsilon_start=0.0,
            epsilon_end=0.0,
            seed=0,
        )
    finally:
        env.close()
    checkpoint = tmp_path / "agent.pt"
    agent.save(checkpoint)
    config_path = tmp_path / "eval_config.yaml"
    save_config({"env": {"id": "CartPole-v1"}}, config_path)
    output_path = tmp_path / "metrics" / "eval.json"

    exit_code = evaluate_main(
        [
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--episodes",
            "2",
            "--seed",
            "3",
            "--output",
            str(output_path),
        ]
    )
    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["algorithm"] == "dqn"
    assert result["deterministic"] is True
    assert result["episodes"] == 2.0
    assert result["mean_return"] == pytest.approx(result["mean_length"])
    assert json.loads(output_path.read_text(encoding="utf-8")) == result
    assert np.isfinite(result["mean_return"])
