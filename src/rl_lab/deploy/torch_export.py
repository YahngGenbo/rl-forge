"""Convert deterministic PyTorch MLP modules into portable ``LinearLayer`` lists."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from torch import nn

from rl_lab.deploy.mlp import LinearLayer


def _activation_name(module: nn.Module) -> str:
    if isinstance(module, nn.ReLU):
        return "relu"
    if isinstance(module, nn.Tanh):
        return "tanh"
    raise TypeError(
        f"Unsupported activation module {type(module).__name__}; only ReLU and Tanh can be exported"
    )


def mlp_to_linear_layers(
    module: nn.Sequential,
    *,
    output_rows: slice | None = None,
    output_activation: str | None = None,
    output_scale: np.ndarray | Sequence[float] | None = None,
    output_bias: np.ndarray | Sequence[float] | None = None,
) -> list[LinearLayer]:
    """Convert a Sequential MLP (``Linear`` + ``ReLU`` / ``Tanh``) to export layers.

    Args:
        module: Sequential network whose layers are ``nn.Linear``, ``nn.ReLU``,
            ``nn.Tanh`` or ``nn.Identity``, starting with a Linear layer.
        output_rows: Optional slice selecting rows of the final linear layer.
            Used for SAC where the actor predicts mean and log-std together.
        output_activation: Override the final layer's activation name.
        output_scale: Optional per-output scale applied after the final layer's
            activation: ``y = activation(z) * scale + bias``. When provided, an
            extra diagonal ``LinearLayer`` is appended after the activation layer
            (folding scale into pre-activation weights would be incorrect for
            nonlinear outputs such as ``tanh``).
        output_bias: Optional per-output bias for that appended linear layer.

    Returns:
        A list of :class:`~rl_lab.deploy.mlp.LinearLayer` objects in the exact
        computation order of the source module.
    """
    if not isinstance(module, nn.Sequential):
        raise TypeError(f"Expected nn.Sequential, got {type(module).__name__}")

    extracted: list[tuple[np.ndarray, np.ndarray, str]] = []
    pending: tuple[np.ndarray, np.ndarray] | None = None
    for child in module:
        if isinstance(child, nn.Linear):
            if pending is not None:
                extracted.append((*pending, "identity"))
            weight = child.weight.detach().cpu().float().numpy()
            if child.bias is None:
                bias = np.zeros(weight.shape[0], dtype=np.float32)
            else:
                bias = child.bias.detach().cpu().float().numpy()
            pending = (weight, bias)
        elif isinstance(child, nn.Identity):
            continue
        elif isinstance(child, (nn.ReLU, nn.Tanh)):
            if pending is None:
                raise ValueError("Found an activation without a preceding Linear layer")
            extracted.append((*pending, _activation_name(child)))
            pending = None
        else:
            raise TypeError(f"Unsupported module in exportable MLP: {type(child).__name__}")
    if pending is not None:
        extracted.append((*pending, "identity"))
    if not extracted:
        raise ValueError("Module contains no Linear layers")

    weight, bias, activation = extracted[-1]
    weight = np.array(weight, dtype=np.float32, copy=True)
    bias = np.array(bias, dtype=np.float32, copy=True)
    if output_rows is not None:
        weight = weight[output_rows]
        bias = bias[output_rows]
    if output_activation is not None:
        activation = output_activation
    weight = np.ascontiguousarray(weight, dtype=np.float32)
    bias = np.ascontiguousarray(bias, dtype=np.float32)
    extracted[-1] = (weight, bias, activation)
    layers = [
        LinearLayer(weight=layer_weight, bias=layer_bias, activation=layer_activation)
        for layer_weight, layer_bias, layer_activation in extracted
    ]
    if output_scale is not None or output_bias is not None:
        out_dim = weight.shape[0]
        scale = (
            np.ones(out_dim, dtype=np.float32)
            if output_scale is None
            else np.asarray(output_scale, dtype=np.float32).reshape(-1)
        )
        offset = (
            np.zeros(out_dim, dtype=np.float32)
            if output_bias is None
            else np.asarray(output_bias, dtype=np.float32).reshape(-1)
        )
        if scale.shape != (out_dim,) or offset.shape != (out_dim,):
            raise ValueError(
                f"Output scale/bias must have shape ({out_dim},); "
                f"got {scale.shape} and {offset.shape}"
            )
        layers.append(
            LinearLayer(
                weight=np.diag(scale).astype(np.float32),
                bias=offset.astype(np.float32),
                activation="identity",
            )
        )
    return layers
