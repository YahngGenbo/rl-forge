import math
from pathlib import Path

import numpy as np
import pytest
import torch
from gymnasium import spaces

from rl_lab.agents import (
    DDPG,
    DQN,
    PPO,
    SAC,
    TD3,
    algorithm_names,
    load_agent,
    make_agent,
)
from rl_lab.buffers import RolloutBuffer

OBS_SPACE = spaces.Box(-10.0, 10.0, shape=(3,), dtype=np.float32)
DISCRETE_SPACE = spaces.Discrete(2)
CONTINUOUS_SPACE = spaces.Box(-2.0, 2.0, shape=(1,), dtype=np.float32)


def forward_layers(layers, observation) -> np.ndarray:
    x = np.asarray(observation, dtype=np.float32).reshape(-1)
    for layer in layers:
        weight = np.asarray(layer.weight, dtype=np.float32)
        bias = np.asarray(layer.bias, dtype=np.float32)
        x = (weight @ x + bias).astype(np.float32)
        if layer.activation == "relu":
            x = np.maximum(x, np.float32(0.0))
        elif layer.activation == "tanh":
            x = np.tanh(x).astype(np.float32)
    return x


def discrete_batch(batch_size: int = 8, action_dim: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        "observations": rng.normal(size=(batch_size, 3)).astype(np.float32),
        "actions": rng.integers(0, action_dim, size=batch_size).astype(np.int64),
        "rewards": rng.normal(size=batch_size).astype(np.float32),
        "next_observations": rng.normal(size=(batch_size, 3)).astype(np.float32),
        "terminated": np.zeros(batch_size, dtype=np.float32),
        "truncated": np.zeros(batch_size, dtype=np.float32),
    }


def continuous_batch(
    batch_size: int = 8, observation_dim: int = 3, action_dim: int = 1, seed: int = 0
):
    rng = np.random.default_rng(seed)
    return {
        "observations": rng.normal(size=(batch_size, observation_dim)).astype(np.float32),
        "actions": rng.uniform(-2.0, 2.0, size=(batch_size, action_dim)).astype(np.float32),
        "rewards": rng.normal(size=batch_size).astype(np.float32),
        "next_observations": rng.normal(size=(batch_size, observation_dim)).astype(np.float32),
        "terminated": np.zeros(batch_size, dtype=np.float32),
        "truncated": np.zeros(batch_size, dtype=np.float32),
    }


def state_clones(module):
    return [parameter.detach().clone() for parameter in module.parameters()]


def test_algorithm_registry_and_load_agent(tmp_path: Path):
    assert set(algorithm_names()) == {"dqn", "ppo", "ddpg", "td3", "sac"}
    agent = make_agent("DQN", OBS_SPACE, DISCRETE_SPACE, hidden_sizes=(8,), device="cpu", seed=3)
    assert isinstance(agent, DQN)
    checkpoint = tmp_path / "registry.pt"
    agent.save(checkpoint)
    loaded = load_agent(checkpoint)
    assert isinstance(loaded, DQN)
    with pytest.raises(ValueError, match="Unknown algorithm"):
        make_agent("unknown", OBS_SPACE, DISCRETE_SPACE)
    with pytest.raises(ValueError, match="not a PPO checkpoint"):
        PPO.load(checkpoint)
    with pytest.raises(ValueError):
        load_agent(checkpoint, algorithm="unknown")


@pytest.mark.parametrize(
    ("double", "dueling"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_dqn_variants_update_target_sync_export_and_checkpoint(
    tmp_path: Path, double: bool, dueling: bool
):
    agent = DQN(
        OBS_SPACE,
        spaces.Discrete(3),
        hidden_sizes=(16,),
        learning_rate=1e-3,
        batch_size=8,
        target_update_interval=2,
        epsilon_start=1.0,
        epsilon_end=0.0,
        epsilon_decay_steps=1,
        double=double,
        dueling=dueling,
        seed=0,
    )
    observation = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    assert agent.exploration_rate == pytest.approx(1.0)
    first_action = agent.act(observation)
    assert isinstance(first_action, int) and 0 <= first_action < 3
    assert agent.exploration_rate == pytest.approx(0.0)
    greedy_action = agent.act(observation, deterministic=True)
    assert agent.act(observation) == greedy_action

    batch = discrete_batch(action_dim=3)
    online_before = state_clones(agent.q_network)
    metrics = agent.update(batch)
    assert set(metrics) == {"loss", "q_mean", "epsilon"}
    assert all(math.isfinite(value) for value in metrics.values())
    assert agent.optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(online_before, agent.q_network.parameters(), strict=True)
    )
    assert any(
        not torch.equal(online.detach(), target.detach())
        for online, target in zip(
            agent.q_network.parameters(), agent.target_network.parameters(), strict=True
        )
    )
    agent.update(batch)
    for online, target in zip(
        agent.q_network.parameters(), agent.target_network.parameters(), strict=True
    ):
        torch.testing.assert_close(online.detach(), target.detach())

    layers = agent.export_layers()
    exported = forward_layers(layers, observation)
    with torch.no_grad():
        reference = agent.q_network(
            torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
        ).numpy()[0]
    np.testing.assert_allclose(exported, reference, rtol=1e-5, atol=1e-5)
    assert int(np.argmax(exported)) == agent.act(observation, deterministic=True)

    checkpoint = tmp_path / f"dqn_{double}_{dueling}.pt"
    agent.save(checkpoint)
    loaded = load_agent(checkpoint)
    assert isinstance(loaded, DQN)
    assert loaded.double == double and loaded.dueling == dueling
    with torch.no_grad():
        loaded_q = loaded.q_network(
            torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
        ).numpy()[0]
    np.testing.assert_allclose(loaded_q, reference, atol=1e-6)
    assert loaded.act(observation, deterministic=True) == agent.act(observation, deterministic=True)


def test_dqn_validation_and_error_cases():
    with pytest.raises(NotImplementedError):
        DQN(OBS_SPACE, CONTINUOUS_SPACE)
    for kwargs in (
        {"hidden_sizes": []},
        {"epsilon_start": 0.1, "epsilon_end": 0.2},
        {"epsilon_decay_steps": 0},
        {"batch_size": 0},
        {"train_frequency": 0},
    ):
        with pytest.raises(ValueError):
            DQN(OBS_SPACE, DISCRETE_SPACE, **kwargs)

    agent = DQN(
        OBS_SPACE,
        DISCRETE_SPACE,
        hidden_sizes=(8,),
        target_update_interval=100,
        epsilon_start=1.0,
        epsilon_end=1.0,
        seed=0,
    )
    with pytest.raises(ValueError):
        agent.update({**discrete_batch(), "actions": np.zeros(7, dtype=np.int64)})
    with pytest.raises(ValueError):
        agent.update({**discrete_batch(), "observations": np.zeros((8, 2), dtype=np.float32)})
    with pytest.raises(ValueError, match="dimension mismatch"):
        PPO(OBS_SPACE, DISCRETE_SPACE)._obs_tensor(np.zeros(2, dtype=np.float32))


def test_ppo_discrete_update_annealing_export_and_checkpoint(tmp_path: Path):
    agent = PPO(
        OBS_SPACE,
        DISCRETE_SPACE,
        hidden_sizes=(8, 8),
        hidden_activation="tanh",
        n_steps=8,
        n_epochs=2,
        minibatch_size=4,
        learning_rate=3e-4,
        anneal_lr=True,
        seed=0,
    )
    assert agent.log_std is None and agent.is_discrete
    observation = np.array([0.5, -0.25, 0.75], dtype=np.float32)
    action, log_prob, value = agent.act_with_details(observation)
    assert isinstance(action, int) and 0 <= action < 2
    assert math.isfinite(log_prob) and math.isfinite(value)
    assert isinstance(agent.act(observation, deterministic=True), int)
    assert agent.act(observation, deterministic=True) == agent.act(observation, deterministic=True)

    rollout = RolloutBuffer(8, OBS_SPACE, DISCRETE_SPACE)
    rng = np.random.default_rng(4)
    for index in range(8):
        obs = rng.normal(size=3).astype(np.float32)
        sampled_action, sampled_log_prob, sampled_value = agent.act_with_details(obs)
        terminated = index == 3
        truncated = index == 5
        rollout.add(
            obs,
            sampled_action,
            float(rng.normal()),
            terminated,
            truncated,
            sampled_log_prob,
            sampled_value,
            bootstrap_value=0.1 if truncated else 0.0,
        )
    rollout.compute_gae(agent.state_value(observation), agent.gamma, agent.gae_lambda)
    before = state_clones(agent.actor)
    agent.set_progress(0.5)
    assert agent.optimizer.param_groups[0]["lr"] == pytest.approx(3e-4 * 0.5)
    metrics = agent.update(rollout)
    assert set(metrics) == {
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
        "epochs",
    }
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["epochs"] == pytest.approx(2.0)
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, agent.actor.parameters(), strict=True)
    )

    layers = agent.export_layers()
    exported_logits = forward_layers(layers, observation)
    with torch.no_grad():
        reference_logits = agent.actor(
            torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
        ).numpy()[0]
    np.testing.assert_allclose(exported_logits, reference_logits, rtol=1e-5, atol=1e-5)
    assert int(np.argmax(exported_logits)) == agent.act(observation, deterministic=True)

    checkpoint = tmp_path / "ppo_discrete.pt"
    agent.save(checkpoint)
    loaded = load_agent(checkpoint)
    assert isinstance(loaded, PPO) and loaded.is_discrete
    for test_obs in (observation, np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)):
        assert loaded.act(test_obs, deterministic=True) == agent.act(test_obs, deterministic=True)

    fixed_lr = PPO(
        OBS_SPACE,
        DISCRETE_SPACE,
        hidden_sizes=(8,),
        n_steps=8,
        minibatch_size=4,
        anneal_lr=False,
    )
    initial_lr = fixed_lr.optimizer.param_groups[0]["lr"]
    fixed_lr.set_progress(0.9)
    assert fixed_lr.optimizer.param_groups[0]["lr"] == pytest.approx(initial_lr)


def test_ppo_continuous_update_export_and_checkpoint(tmp_path: Path):
    agent = PPO(
        OBS_SPACE,
        CONTINUOUS_SPACE,
        hidden_sizes=(8, 8),
        hidden_activation="tanh",
        n_steps=8,
        n_epochs=2,
        minibatch_size=4,
        learning_rate=3e-4,
        log_std_init=-0.5,
        seed=0,
    )
    assert isinstance(agent.log_std, torch.nn.Parameter)
    assert not agent.is_discrete
    observation = np.array([0.5, -0.25, 0.75], dtype=np.float32)
    deterministic = agent.act(observation, deterministic=True)
    assert isinstance(deterministic, np.ndarray)
    assert deterministic.shape == (1,) and deterministic.dtype == np.float32
    assert -2.0 <= deterministic[0] <= 2.0
    np.testing.assert_array_equal(deterministic, agent.act(observation, deterministic=True))

    action, log_prob, value = agent.act_with_details(observation)
    assert isinstance(action, np.ndarray) and action.shape == (1,)
    assert -2.0 <= action[0] <= 2.0
    assert math.isfinite(log_prob) and math.isfinite(value)

    rollout = RolloutBuffer(8, OBS_SPACE, CONTINUOUS_SPACE)
    rng = np.random.default_rng(5)
    for index in range(8):
        obs = rng.normal(size=3).astype(np.float32)
        sampled_action, sampled_log_prob, sampled_value = agent.act_with_details(obs)
        terminated = index == 2
        truncated = index == 6
        rollout.add(
            obs,
            sampled_action,
            float(rng.normal()),
            terminated,
            truncated,
            sampled_log_prob,
            sampled_value,
            bootstrap_value=-0.2 if truncated else 0.0,
        )
    assert rollout.actions.shape == (8, 1)
    rollout.compute_gae(agent.state_value(observation), agent.gamma, agent.gae_lambda)
    actor_before = state_clones(agent.actor)
    log_std_before = agent.log_std.detach().clone()
    metrics = agent.update(rollout)
    assert all(math.isfinite(value) for value in metrics.values())
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(actor_before, agent.actor.parameters(), strict=True)
    )
    assert not torch.equal(log_std_before, agent.log_std.detach())

    layers = agent.export_layers()
    exported_mean = forward_layers(layers, observation)
    deterministic_after = agent.act(observation, deterministic=True)
    with torch.no_grad():
        raw_mean = agent.actor(
            torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
        ).numpy()[0]
    np.testing.assert_allclose(exported_mean, raw_mean, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.clip(exported_mean, -2.0, 2.0), deterministic_after, atol=1e-6)

    checkpoint = tmp_path / "ppo_continuous.pt"
    agent.save(checkpoint)
    loaded = load_agent(checkpoint)
    assert isinstance(loaded, PPO) and not loaded.is_discrete
    assert loaded.log_std is not None
    torch.testing.assert_close(loaded.log_std.detach(), agent.log_std.detach())
    np.testing.assert_array_equal(
        loaded.act(observation, deterministic=True),
        agent.act(observation, deterministic=True),
    )


def test_ppo_validation_errors():
    with pytest.raises(NotImplementedError):
        PPO(OBS_SPACE, spaces.MultiDiscrete([2, 2]))
    with pytest.raises(NotImplementedError):
        PPO(OBS_SPACE, spaces.Box(-1.0, 1.0, shape=(2, 2), dtype=np.float32))
    for kwargs in (
        {"n_steps": 0},
        {"minibatch_size": 16, "n_steps": 8},
        {"clip_coef": 0.0},
        {"gae_lambda": 1.5},
        {"hidden_sizes": []},
    ):
        with pytest.raises(ValueError):
            PPO(OBS_SPACE, DISCRETE_SPACE, **kwargs)


@pytest.mark.parametrize("agent_class", [DDPG, TD3])
def test_ddpg_and_td3_update_export_and_checkpoint(tmp_path: Path, agent_class):
    kwargs = {"hidden_sizes": (16, 16), "batch_size": 8, "tau": 0.1, "seed": 0}
    if agent_class is TD3:
        kwargs["policy_delay"] = 1
    agent = agent_class(OBS_SPACE, CONTINUOUS_SPACE, **kwargs)
    observation = np.array([0.2, -0.3, 0.4], dtype=np.float32)
    deterministic = agent.act(observation, deterministic=True)
    assert isinstance(deterministic, np.ndarray)
    assert deterministic.shape == (1,) and deterministic.dtype == np.float32
    assert -2.0 <= deterministic[0] <= 2.0
    np.testing.assert_array_equal(deterministic, agent.act(observation, deterministic=True))
    stochastic = agent.act(observation, deterministic=False)
    assert stochastic.shape == (1,) and -2.0 <= stochastic[0] <= 2.0

    actor_before = state_clones(agent.actor)
    target_before = state_clones(agent.actor_target)
    batch = continuous_batch()
    metrics = agent.update(batch)
    assert {"critic_loss", "actor_loss", "q_mean"} <= set(metrics)
    assert all(math.isfinite(value) for value in metrics.values())
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(actor_before, agent.actor.parameters(), strict=True)
    )
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(target_before, agent.actor_target.parameters(), strict=True)
    )
    # Polyak averaging with tau=0.1 moves targets without copying the online weights.
    assert any(
        not torch.equal(online.detach(), target.detach())
        for online, target in zip(
            agent.actor.parameters(), agent.actor_target.parameters(), strict=True
        )
    )

    exported = forward_layers(agent.export_layers(), observation)
    deterministic_after = agent.act(observation, deterministic=True)
    np.testing.assert_allclose(exported, deterministic_after, rtol=1e-5, atol=1e-5)

    checkpoint = tmp_path / f"{agent_class.__name__.lower()}.pt"
    agent.save(checkpoint)
    loaded = agent_class.load(checkpoint)
    assert isinstance(loaded, agent_class)
    np.testing.assert_array_equal(
        loaded.act(observation, deterministic=True),
        agent.act(observation, deterministic=True),
    )


def test_td3_delays_actor_and_target_updates():
    agent = TD3(
        OBS_SPACE,
        CONTINUOUS_SPACE,
        hidden_sizes=(8, 8),
        batch_size=8,
        tau=0.1,
        policy_delay=2,
        seed=0,
    )
    target_before = state_clones(agent.actor_target)
    first = agent.update(continuous_batch())
    assert "actor_loss" not in first and "critic_loss" in first
    for old, new in zip(target_before, agent.actor_target.parameters(), strict=True):
        assert torch.equal(old, new.detach())
    second = agent.update(continuous_batch())
    assert "actor_loss" in second
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(target_before, agent.actor_target.parameters(), strict=True)
    )


def test_sac_update_auto_temperature_export_and_checkpoint(tmp_path: Path):
    agent = SAC(
        OBS_SPACE,
        CONTINUOUS_SPACE,
        hidden_sizes=(16, 16),
        batch_size=8,
        tau=0.1,
        alpha=0.2,
        automatic_entropy_tuning=True,
        log_std_min=-5.0,
        log_std_max=1.0,
        seed=0,
    )
    assert agent.target_entropy == pytest.approx(-1.0 - math.log(2.0))
    assert agent._current_alpha() == pytest.approx(0.2)
    observation = np.array([0.2, -0.3, 0.4], dtype=np.float32)
    deterministic = agent.act(observation, deterministic=True)
    assert isinstance(deterministic, np.ndarray)
    assert deterministic.shape == (1,) and deterministic.dtype == np.float32
    assert -2.0 <= deterministic[0] <= 2.0
    np.testing.assert_array_equal(deterministic, agent.act(observation, deterministic=True))
    stochastic = agent.act(observation, deterministic=False)
    assert stochastic.shape == (1,) and -2.0 <= stochastic[0] <= 2.0
    assert np.isfinite(stochastic).all()

    actor_before = state_clones(agent.actor)
    target_before = state_clones(agent.critic_target_1)
    log_alpha_before = agent.log_alpha.detach().clone()
    metrics = agent.update(continuous_batch())
    assert set(metrics) == {
        "critic_loss",
        "actor_loss",
        "alpha",
        "alpha_loss",
        "entropy",
        "q_mean",
    }
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["alpha"] == pytest.approx(agent._current_alpha())
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(actor_before, agent.actor.parameters(), strict=True)
    )
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(target_before, agent.critic_target_1.parameters(), strict=True)
    )
    assert not torch.equal(log_alpha_before, agent.log_alpha.detach())

    exported = forward_layers(agent.export_layers(), observation)
    deterministic_after = agent.act(observation, deterministic=True)
    np.testing.assert_allclose(exported, deterministic_after, rtol=1e-5, atol=1e-5)

    checkpoint = tmp_path / "sac.pt"
    agent.save(checkpoint)
    loaded = load_agent(checkpoint)
    assert isinstance(loaded, SAC)
    assert loaded._current_alpha() == pytest.approx(agent._current_alpha())
    np.testing.assert_array_equal(
        loaded.act(observation, deterministic=True),
        agent.act(observation, deterministic=True),
    )


def test_sac_fixed_temperature_and_validation():
    agent = SAC(
        OBS_SPACE,
        CONTINUOUS_SPACE,
        hidden_sizes=(8,),
        batch_size=8,
        alpha=0.1,
        automatic_entropy_tuning=False,
        seed=0,
    )
    assert agent.log_alpha is None and agent.alpha_optimizer is None
    metrics = agent.update(continuous_batch())
    assert metrics["alpha"] == pytest.approx(0.1)
    assert metrics["alpha_loss"] == pytest.approx(0.0)
    assert all(math.isfinite(value) for value in metrics.values())

    with pytest.raises(NotImplementedError):
        SAC(OBS_SPACE, DISCRETE_SPACE)
    with pytest.raises(ValueError, match="finite Box action bounds"):
        SAC(OBS_SPACE, spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32))
    for kwargs in (
        {"alpha": 0.0},
        {"log_std_min": 1.0, "log_std_max": 1.0},
        {"hidden_sizes": []},
    ):
        with pytest.raises(ValueError):
            SAC(OBS_SPACE, CONTINUOUS_SPACE, **kwargs)

    with pytest.raises(NotImplementedError):
        DDPG(OBS_SPACE, DISCRETE_SPACE)
    with pytest.raises(ValueError, match="finite Box action bounds"):
        TD3(OBS_SPACE, spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32))
