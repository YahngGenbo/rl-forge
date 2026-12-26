import numpy as np
import pytest
from gymnasium import spaces

from rl_lab.buffers import ReplayBuffer

OBS_SPACE = spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32)


class FixedRng:
    """Deterministic stand-in for numpy's Generator, returning fixed indices."""

    def __init__(self, indices):
        self._indices = np.asarray(indices, dtype=np.int64)

    def integers(self, low, high, size=None):
        assert size == self._indices.size
        return self._indices


def make_discrete_buffer(capacity=5, seed=0):
    return ReplayBuffer(capacity, OBS_SPACE, spaces.Discrete(2), seed=seed)


def obs_for(value: int) -> np.ndarray:
    return np.array([value, value + 0.5, value + 1.0], dtype=np.float32)


def test_new_buffer_is_empty():
    buffer = make_discrete_buffer(capacity=4)
    assert buffer.capacity == 4
    assert buffer.size == 0
    assert len(buffer) == 0
    assert not buffer.is_full

    with pytest.raises(ValueError):
        buffer.sample(1)


def test_add_and_sample_preserves_transition_fields():
    buffer = make_discrete_buffer(capacity=4)
    records = []
    for value in range(3):
        terminated = value == 2
        truncated = value == 1
        buffer.add(
            obs_for(value),
            value % 2,
            float(value) - 0.5,
            obs_for(value + 10),
            terminated=terminated,
            truncated=truncated,
        )
        records.append((value, value % 2, float(value) - 0.5, value + 10, terminated, truncated))

    assert len(buffer) == 3
    assert not buffer.is_full

    order = [2, 0, 1]
    batch = buffer.sample(3, rng=FixedRng(order))
    selected = [records[index] for index in order]

    assert batch["observations"].shape == (3, 3)
    assert batch["observations"].dtype == np.float32
    np.testing.assert_array_equal(
        batch["observations"], np.stack([obs_for(r[0]) for r in selected])
    )
    np.testing.assert_array_equal(
        batch["next_observations"], np.stack([obs_for(r[3]) for r in selected])
    )
    assert batch["actions"].shape == (3,)
    assert batch["actions"].dtype == np.int64
    np.testing.assert_array_equal(batch["actions"], [r[1] for r in selected])
    assert batch["rewards"].dtype == np.float32
    np.testing.assert_allclose(batch["rewards"], [r[2] for r in selected])
    np.testing.assert_array_equal(batch["terminated"], [float(r[4]) for r in selected])
    np.testing.assert_array_equal(batch["truncated"], [float(r[5]) for r in selected])


def test_truncated_defaults_to_false():
    buffer = make_discrete_buffer()
    buffer.add(obs_for(0), 0, 1.0, obs_for(1), terminated=True)
    batch = buffer.sample(1, rng=FixedRng([0]))
    assert batch["terminated"][0] == 1.0
    assert batch["truncated"][0] == 0.0


def test_ring_buffer_overwrites_oldest_transition():
    buffer = make_discrete_buffer(capacity=2)
    for value in range(3):
        buffer.add(obs_for(value), 0, float(value), obs_for(value + 10), terminated=False)

    assert buffer.is_full
    assert len(buffer) == 2
    batch = buffer.sample(2, rng=FixedRng([0, 1]))
    np.testing.assert_array_equal(batch["observations"][:, 0], [2.0, 1.0])
    np.testing.assert_array_equal(batch["rewards"], [2.0, 1.0])

    buffer.add(obs_for(3), 1, 3.0, obs_for(13), terminated=False)
    batch = buffer.sample(2, rng=FixedRng([0, 1]))
    np.testing.assert_array_equal(batch["observations"][:, 0], [2.0, 3.0])
    np.testing.assert_array_equal(batch["actions"], [0, 1])
    np.testing.assert_array_equal(batch["rewards"], [2.0, 3.0])


def test_same_seed_produces_same_samples():
    first = make_discrete_buffer(capacity=16, seed=123)
    second = make_discrete_buffer(capacity=16, seed=123)
    for value in range(16):
        transition = (obs_for(value), value % 2, float(value), obs_for(value + 1), False)
        first.add(*transition)
        second.add(*transition)

    batch_a = first.sample(8)
    batch_b = second.sample(8)
    for key in batch_a:
        np.testing.assert_array_equal(batch_a[key], batch_b[key])

    rng_a = np.random.default_rng(99)
    rng_b = np.random.default_rng(99)
    explicit_a = first.sample(8, rng=rng_a)
    explicit_b = second.sample(8, rng=rng_b)
    for key in explicit_a:
        np.testing.assert_array_equal(explicit_a[key], explicit_b[key])


@pytest.mark.parametrize("action", [0.5, np.array(0.5), 2, -1, np.array([0, 1])])
def test_discrete_action_must_be_valid_integer_scalar(action):
    buffer = make_discrete_buffer()
    with pytest.raises(ValueError):
        buffer.add(obs_for(0), action, 0.0, obs_for(1), terminated=False)
    assert len(buffer) == 0


def test_discrete_action_accepts_numpy_integer():
    buffer = make_discrete_buffer()
    buffer.add(obs_for(0), np.int32(1), 0.0, obs_for(1), terminated=False)
    batch = buffer.sample(1, rng=FixedRng([0]))
    assert batch["actions"][0] == 1
    assert batch["actions"].dtype == np.int64


def test_box_action_buffer_roundtrip():
    obs_space = spaces.Box(-1.0, 1.0, shape=(2, 2), dtype=np.float32)
    action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
    buffer = ReplayBuffer(3, obs_space, action_space)
    observation = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    next_observation = observation + 0.5
    action = np.array([0.25, -0.5], dtype=np.float32)
    buffer.add(observation, action, 1.5, next_observation, terminated=False)

    batch = buffer.sample(1, rng=FixedRng([0]))
    assert batch["observations"].shape == (1, 2, 2)
    assert batch["actions"].shape == (1, 2)
    assert batch["actions"].dtype == np.float32
    np.testing.assert_allclose(batch["actions"][0], action)
    np.testing.assert_allclose(batch["next_observations"][0], next_observation)
    assert float(batch["rewards"][0]) == pytest.approx(1.5)


def test_uint8_observations_are_preserved():
    obs_space = spaces.Box(0, 255, shape=(2, 2, 1), dtype=np.uint8)
    buffer = ReplayBuffer(2, obs_space, spaces.Discrete(2))
    observation = np.array([[[0], [128]], [[255], [7]]], dtype=np.uint8)
    buffer.add(observation, 1, 1.0, observation, terminated=False)

    batch = buffer.sample(1, rng=FixedRng([0]))
    assert batch["observations"].dtype == np.uint8
    np.testing.assert_array_equal(batch["observations"][0], observation)


def test_add_rejects_wrong_shapes():
    buffer = make_discrete_buffer()
    with pytest.raises(ValueError, match="observation shape"):
        buffer.add(np.zeros(2, dtype=np.float32), 0, 0.0, obs_for(1), terminated=False)
    with pytest.raises(ValueError, match="next_observation shape"):
        buffer.add(obs_for(0), 0, 0.0, np.zeros(4, dtype=np.float32), terminated=False)
    assert len(buffer) == 0

    box_buffer = ReplayBuffer(2, OBS_SPACE, spaces.Box(-1.0, 1.0, shape=(2,)))
    with pytest.raises(ValueError, match="action shape"):
        box_buffer.add(obs_for(0), np.zeros(3), 0.0, obs_for(1), terminated=False)


@pytest.mark.parametrize("batch_size", [0, -1, 6])
def test_sample_rejects_invalid_batch_size(batch_size):
    buffer = make_discrete_buffer(capacity=8)
    for value in range(5):
        buffer.add(obs_for(value), 0, 0.0, obs_for(value + 1), terminated=False)
    with pytest.raises(ValueError):
        buffer.sample(batch_size)


def test_sample_rejects_non_integer_batch_size():
    buffer = make_discrete_buffer()
    buffer.add(obs_for(0), 0, 0.0, obs_for(1), terminated=False)
    with pytest.raises(TypeError):
        buffer.sample(1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        buffer.sample(True)


def test_invalid_capacity_and_unsupported_spaces():
    with pytest.raises(ValueError):
        make_discrete_buffer(capacity=0)
    with pytest.raises(TypeError):
        ReplayBuffer(True, OBS_SPACE, spaces.Discrete(2))  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        ReplayBuffer(4, spaces.Discrete(2), spaces.Discrete(2))
    with pytest.raises(NotImplementedError):
        ReplayBuffer(4, OBS_SPACE, spaces.MultiDiscrete([2, 2]))
