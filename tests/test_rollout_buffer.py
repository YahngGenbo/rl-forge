import numpy as np
import pytest
from gymnasium import spaces

from rl_lab.buffers import RolloutBuffer

OBS_SPACE = spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32)


def add_manual_transitions(buffer: RolloutBuffer, bootstrap_value: float = 0.0) -> RolloutBuffer:
    transitions = [
        (0.1, 0.0, 1.0, False, False, -0.5, 0.5),
        (0.2, 0.5, 2.0, False, True, -0.6, 0.4),
        (0.8, 1.0, -1.0, True, False, -0.7, 1.0),
        (0.9, 1.5, 0.5, False, False, -0.8, 0.2),
    ]
    for index, (first, second, reward, terminated, truncated, log_prob, value) in enumerate(
        transitions
    ):
        buffer.add(
            np.array([first, second], dtype=np.float32),
            index % 2,
            reward,
            terminated,
            truncated,
            log_prob,
            value,
            bootstrap_value=bootstrap_value if truncated else 0.0,
        )
    return buffer


def test_new_rollout_buffer_is_empty_and_reset_allows_reuse():
    buffer = RolloutBuffer(2, OBS_SPACE, spaces.Discrete(2))
    assert len(buffer) == 0 and buffer.capacity == 2 and not buffer.is_full
    for _index in range(2):
        buffer.add(np.zeros(2), 0, 0.0, False, False, 0.0, 0.0)
    assert buffer.is_full and len(buffer) == 2
    with pytest.raises(RuntimeError, match="full"):
        buffer.add(np.zeros(2), 0, 0.0, False, False, 0.0, 0.0)
    buffer.reset()
    assert len(buffer) == 0
    buffer.add(np.ones(2), 1, 1.0, True, False, -0.1, 0.3)
    assert len(buffer) == 1


def test_gae_matches_manual_calculation_with_truncation_and_termination():
    buffer = add_manual_transitions(RolloutBuffer(4, OBS_SPACE, spaces.Discrete(2)), 0.8)
    returns, advantages = buffer.compute_gae(last_value=2.0, gamma=0.9, gae_lambda=0.5)

    # t3 bootstraps from last_value; t2 is a true terminal and cuts the trace;
    # t1 is truncated and bootstraps from its stored boundary value (0.8) without
    # chaining into t2, which belongs to the next episode.
    np.testing.assert_allclose(advantages, [1.904, 2.32, -2.0, 2.1], atol=1e-6)
    np.testing.assert_allclose(returns, [2.404, 2.72, -1.0, 2.3], atol=1e-6)
    np.testing.assert_array_equal(buffer.advantages[:4], advantages)
    np.testing.assert_array_equal(buffer.returns[:4], returns)


def test_truncated_transition_bootstraps_from_zero_when_not_provided():
    buffer = add_manual_transitions(RolloutBuffer(4, OBS_SPACE, spaces.Discrete(2)), 0.0)
    returns, advantages = buffer.compute_gae(last_value=2.0, gamma=0.9, gae_lambda=0.5)
    np.testing.assert_allclose(advantages, [1.58, 1.6, -2.0, 2.1], atol=1e-6)
    np.testing.assert_allclose(returns, [2.08, 2.0, -1.0, 2.3], atol=1e-6)


def test_gae_does_not_leak_across_consecutive_terminated_episodes():
    buffer = RolloutBuffer(2, OBS_SPACE, spaces.Discrete(2))
    buffer.add(np.zeros(2), 0, 10.0, True, False, 0.0, 1.0)
    buffer.add(np.zeros(2), 0, 0.0, False, False, 0.0, 0.0)
    returns, advantages = buffer.compute_gae(last_value=0.0, gamma=0.9, gae_lambda=0.95)
    np.testing.assert_allclose(advantages, [9.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(returns, [10.0, 0.0], atol=1e-6)

    terminated_last = RolloutBuffer(2, OBS_SPACE, spaces.Discrete(2))
    terminated_last.add(np.zeros(2), 0, 1.0, False, False, 0.0, 0.5)
    terminated_last.add(np.zeros(2), 0, 2.0, True, False, 0.0, 1.0)
    returns, advantages = terminated_last.compute_gae(last_value=999.0, gamma=0.9, gae_lambda=0.95)
    np.testing.assert_allclose(advantages, [2.255, 1.0], atol=1e-6)
    np.testing.assert_allclose(returns, [2.755, 2.0], atol=1e-6)


def test_box_actions_are_stored_as_flat_float_vectors():
    observation_space = spaces.Box(-1, 1, shape=(2, 2), dtype=np.float32)
    action_space = spaces.Box(-2, 2, shape=(3,), dtype=np.float32)
    buffer = RolloutBuffer(2, observation_space, action_space)
    observation = np.arange(4, dtype=np.float32).reshape(2, 2)
    buffer.add(observation, np.array([0.1, 0.2, -0.3]), 1.5, False, True, -0.25, 0.7, 0.4)
    assert buffer.actions.shape == (2, 3)
    np.testing.assert_allclose(buffer.actions[0], [0.1, 0.2, -0.3], atol=1e-6)
    np.testing.assert_array_equal(buffer.observations[0], observation)
    assert buffer.log_probs[0] == pytest.approx(-0.25)
    assert buffer.values[0] == pytest.approx(0.7)
    assert buffer.bootstrap_values[0] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="action shape"):
        buffer.add(observation, np.zeros(2), 0.0, False, False, 0.0, 0.0)


@pytest.mark.parametrize(
    ("observation", "action", "error"),
    [
        (np.zeros(3), 0, ValueError),
        (np.zeros(2), 2, ValueError),
        (np.zeros(2), -1, ValueError),
        (np.zeros(2), 0.5, ValueError),
        (np.zeros(2), np.array([0, 1]), ValueError),
    ],
)
def test_add_validates_observation_and_discrete_action(observation, action, error):
    buffer = RolloutBuffer(2, OBS_SPACE, spaces.Discrete(2))
    with pytest.raises(error):
        buffer.add(observation, action, 0.0, False, False, 0.0, 0.0)
    assert len(buffer) == 0


def test_invalid_constructor_arguments_and_gae_parameters():
    with pytest.raises(ValueError):
        RolloutBuffer(0, OBS_SPACE, spaces.Discrete(2))
    with pytest.raises(TypeError):
        RolloutBuffer(True, OBS_SPACE, spaces.Discrete(2))  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        RolloutBuffer(4, spaces.Discrete(2), spaces.Discrete(2))
    with pytest.raises(NotImplementedError):
        RolloutBuffer(4, OBS_SPACE, spaces.MultiBinary(2))

    buffer = RolloutBuffer(2, OBS_SPACE, spaces.Discrete(2))
    with pytest.raises(ValueError):
        buffer.compute_gae(0.0, 0.99, 0.95)
    buffer.add(np.zeros(2), 0, 0.0, False, False, 0.0, 0.0)
    for gamma, gae_lambda in [(-0.1, 0.95), (1.1, 0.95), (0.99, -0.1), (0.99, 1.1)]:
        with pytest.raises(ValueError):
            buffer.compute_gae(0.0, gamma, gae_lambda)
