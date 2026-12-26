from pathlib import Path

import pytest

from rl_lab.utils import load_config, merge_config, save_config


def test_load_config_reads_nested_yaml(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "algorithm: dqn\n"
        "env:\n"
        "  id: CartPole-v1\n"
        "  clip_reward: null\n"
        "train:\n"
        "  seed: 0\n"
        "  notes: 中文\n",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config == {
        "algorithm": "dqn",
        "env": {"id": "CartPole-v1", "clip_reward": None},
        "train": {"seed": 0, "notes": "中文"},
    }


def test_load_empty_config_returns_empty_dict(tmp_path: Path):
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("# only a comment\n", encoding="utf-8")
    assert load_config(config_path) == {}


def test_load_config_rejects_non_mapping_root(tmp_path: Path):
    config_path = tmp_path / "list.yaml"
    config_path.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(config_path)


def test_load_config_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_save_config_creates_parent_and_roundtrips(tmp_path: Path):
    config = {"env": {"id": "CartPole-v1"}, "notes": "中文保留", "seed": 7}
    path = tmp_path / "nested" / "run" / "config.yaml"

    save_config(config, path)

    assert path.is_file()
    assert load_config(path) == config


def test_merge_config_recurses_without_mutating_inputs():
    base = {"env": {"id": "CartPole-v1", "seed": 0}, "train": {"steps": 100}}
    updates = {"env": {"seed": 42, "clip_reward": 1.0}, "train": {"steps": 500}}

    merged = merge_config(base, updates)

    assert merged == {
        "env": {"id": "CartPole-v1", "seed": 42, "clip_reward": 1.0},
        "train": {"steps": 500},
    }
    assert base == {"env": {"id": "CartPole-v1", "seed": 0}, "train": {"steps": 100}}

    merged["env"]["seed"] = 999
    assert updates["env"]["seed"] == 42


def test_merge_config_replaces_non_mapping_with_mapping():
    merged = merge_config({"env": "CartPole-v1"}, {"env": {"id": "LunarLander-v3"}})
    assert merged == {"env": {"id": "LunarLander-v3"}}


def test_merge_config_replaces_mapping_with_scalar():
    merged = merge_config({"env": {"id": "CartPole-v1"}}, {"env": None})
    assert merged == {"env": None}
