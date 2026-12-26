"""Random seed control for Python, NumPy and PyTorch."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch random number generators.

    Args:
        seed: Integer in ``[0, 2**32)``.
        deterministic: If ``True``, also request deterministic PyTorch algorithms
            and cuDNN behaviour. This is a process-wide PyTorch switch and may
            raise a ``RuntimeError`` for operators without a deterministic kernel.
            Passing ``False`` turns the switch back off.

    Note:
        Seeding makes runs reproducible on identical hardware, software and
        environment versions. Full determinism can additionally require
        deterministic environment reset options and evaluation protocols.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    seed = int(seed)
    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must be in [0, 2**32), got {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(deterministic)
    cudnn = torch.backends.cudnn
    cudnn.deterministic = deterministic
    cudnn.benchmark = False
