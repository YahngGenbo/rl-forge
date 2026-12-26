import gymnasium as gym
import numpy as np
import pytest

from rl_lab.envs import FrameStack, RewardScale, SeedOnFirstReset, make_env


def test_make_env_seed_reproduces_initial_state_and_trajectory():
    env_a = make_env("CartPole-v1", seed=7)
    env_b = make_env("CartPole-v1", seed=7)
    try:
        obs_a, _ = env_a.reset()
        obs_b, _ = env_b.reset()
        np.testing.assert_allclose(obs_a, obs_b)

        for _ in range(10):
            action_a = env_a.action_space.sample()
            action_b = env_b.action_space.sample()
            assert action_a == action_b

            next_a, reward_a, terminated_a, truncated_a, _ = env_a.step(action_a)
            next_b, reward_b, terminated_b, truncated_b, _ = env_b.step(action_b)
            np.testing.assert_allclose(next_a, next_b)
            assert reward_a == pytest.approx(reward_b)
            assert terminated_a == terminated_b
            assert truncated_a == truncated_b
            if terminated_a or truncated_a:
                break
    finally:
        env_a.close()
        env_b.close()


def test_explicit_first_reset_seed_overrides_configured_seed():
    wrapped = SeedOnFirstReset(gym.make("CartPole-v1"), seed=1)
    plain = gym.make("CartPole-v1")
    try:
        obs_wrapped, _ = wrapped.reset(seed=42)
        obs_plain, _ = plain.reset(seed=42)
        np.testing.assert_allclose(obs_wrapped, obs_plain)
    finally:
        wrapped.close()
        plain.close()


@pytest.mark.parametrize(
    ("scale", "clip", "expected"),
    [
        (0.1, 0.05, 0.05),
        (0.25, None, 0.25),
        (10.0, 2.0, 2.0),
        (1.0, 1.0, 1.0),
    ],
)
def test_reward_scale_is_applied_before_clipping(scale, clip, expected):
    env = RewardScale(gym.make("CartPole-v1"), scale=scale, clip=clip)
    try:
        env.reset(seed=0)
        _, reward, _, _, _ = env.step(0)
        # CartPole grants +1 reward for every surviving step.
        assert reward == pytest.approx(expected)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("scale", "clip"),
    [
        (0.0, None),
        (-1.0, None),
        (float("nan"), None),
        (float("inf"), None),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, float("inf")),
    ],
)
def test_reward_scale_rejects_invalid_parameters(scale, clip):
    base = gym.make("CartPole-v1")
    try:
        with pytest.raises(ValueError):
            RewardScale(base, scale=scale, clip=clip)
    finally:
        base.close()


def test_frame_stack_stacks_on_trailing_axis_with_newest_last():
    env = FrameStack(gym.make("CartPole-v1"), num_stack=3)
    reference = gym.make("CartPole-v1")
    try:
        assert env.observation_space.shape == (4, 3)

        stacked, _ = env.reset(seed=11)
        reference_initial, _ = reference.reset(seed=11)
        assert stacked.shape == (4, 3)
        np.testing.assert_allclose(stacked, np.repeat(reference_initial[:, None], 3, axis=1))

        next_stacked, _, _, _, _ = env.step(0)
        next_reference, _, _, _, _ = reference.step(0)

        np.testing.assert_allclose(next_stacked[:, -1], next_reference)
        np.testing.assert_allclose(
            next_stacked[:, :-1], np.repeat(reference_initial[:, None], 2, axis=1)
        )
    finally:
        env.close()
        reference.close()


def test_frame_stack_rejects_non_box_observations():
    base = gym.make("FrozenLake-v1")
    try:
        with pytest.raises(TypeError, match="Box"):
            FrameStack(base, num_stack=2)
    finally:
        base.close()


def test_make_env_composes_wrappers():
    env = make_env(
        "CartPole-v1",
        seed=3,
        reward_scale=0.1,
        clip_reward=0.05,
        frame_stack=2,
    )
    try:
        assert env.observation_space.shape == (4, 2)
        observation, _ = env.reset()
        assert observation.shape == (4, 2)
        _, reward, _, _, _ = env.step(0)
        assert reward == pytest.approx(0.05)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"reward_scale": 0.0}, ValueError),
        ({"reward_scale": -1.0}, ValueError),
        ({"reward_scale": float("nan")}, ValueError),
        ({"reward_scale": "1.0"}, TypeError),
        ({"clip_reward": 0.0}, ValueError),
        ({"clip_reward": -1.0}, ValueError),
        ({"clip_reward": "1.0"}, TypeError),
        ({"frame_stack": 0}, ValueError),
        ({"frame_stack": "4"}, TypeError),
    ],
)
def test_make_env_validates_arguments(kwargs, error):
    with pytest.raises(error):
        make_env("CartPole-v1", **kwargs)
