import random

import numpy as np
import pytest
import torch

from rl_lab.utils import seed_everything


def draw_random_numbers():
    return random.random(), float(np.random.rand()), torch.rand(4)


def test_same_seed_reproduces_python_numpy_and_torch():
    seed_everything(123)
    first = draw_random_numbers()
    seed_everything(123)
    second = draw_random_numbers()

    assert first[0] == second[0]
    assert first[1] == second[1]
    torch.testing.assert_close(first[2], second[2])


def test_different_seeds_produce_different_numbers():
    seed_everything(1)
    first = draw_random_numbers()
    seed_everything(2)
    second = draw_random_numbers()

    assert first[0] != second[0]
    assert first[1] != second[1]
    assert not torch.equal(first[2], second[2])


def test_deterministic_flag_toggles_pytorch_behaviour():
    try:
        seed_everything(0, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.backends.cudnn.deterministic
        assert not torch.backends.cudnn.benchmark

        seed_everything(0, deterministic=False)
        assert not torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cudnn.deterministic
        assert not torch.backends.cudnn.benchmark
    finally:
        seed_everything(0, deterministic=False)


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_seed_out_of_range(seed):
    with pytest.raises(ValueError):
        seed_everything(seed)


@pytest.mark.parametrize("seed", [True, 1.5, "123", None])
def test_seed_must_be_integer(seed):
    with pytest.raises(TypeError):
        seed_everything(seed)
