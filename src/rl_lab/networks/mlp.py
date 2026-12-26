"""Configurable multilayer perceptrons with optional orthogonal initialisation."""

from __future__ import annotations

import math
from collections.abc import Sequence

from torch import nn

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "identity": nn.Identity,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
}


def get_activation(name: str) -> type[nn.Module]:
    """Return the activation module class for ``name``."""
    if not isinstance(name, str) or name not in _ACTIVATIONS:
        supported = ", ".join(sorted(_ACTIVATIONS))
        raise ValueError(f"Unsupported activation {name!r}; expected one of ({supported})")
    return _ACTIVATIONS[name]


def make_mlp(
    input_dim: int,
    hidden_sizes: Sequence[int],
    output_dim: int,
    *,
    hidden_activation: str = "relu",
    output_activation: str = "identity",
    orthogonal_init: bool = False,
    output_gain: float = 1.0,
) -> nn.Sequential:
    """Build ``Linear -> activation`` blocks followed by a final linear output layer.

    Args:
        input_dim: Number of input features (must be positive).
        hidden_sizes: Width of each hidden layer. May be empty for a linear model.
        output_dim: Number of output features (must be positive).
        hidden_activation: Activation after every hidden linear layer.
        output_activation: Activation after the final linear layer.
        orthogonal_init: If ``True``, use orthogonal weights (gain ``sqrt(2)`` for
            hidden layers, ``output_gain`` for the output layer) and zero biases.
    """
    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError(f"input_dim must be a positive integer, got {input_dim!r}")
    if isinstance(output_dim, bool) or not isinstance(output_dim, int) or output_dim <= 0:
        raise ValueError(f"output_dim must be a positive integer, got {output_dim!r}")
    hidden = list(hidden_sizes)
    if any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in hidden):
        raise ValueError(f"hidden_sizes must contain positive integers, got {hidden_sizes!r}")

    hidden_factory = get_activation(hidden_activation)
    get_activation(output_activation)  # validate eagerly

    layers: list[nn.Module] = []
    in_features = input_dim
    for width in hidden:
        linear = nn.Linear(in_features, width)
        if orthogonal_init:
            nn.init.orthogonal_(linear.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(linear.bias)
        layers.append(linear)
        layers.append(hidden_factory())
        in_features = width

    output_layer = nn.Linear(in_features, output_dim)
    if orthogonal_init:
        nn.init.orthogonal_(output_layer.weight, gain=output_gain)
        nn.init.zeros_(output_layer.bias)
    layers.append(output_layer)
    if output_activation != "identity":
        layers.append(get_activation(output_activation)())
    return nn.Sequential(*layers)
