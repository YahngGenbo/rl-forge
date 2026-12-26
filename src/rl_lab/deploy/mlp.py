"""Portable MLP policy export for the zero-dependency C++ runtime.

Binary format ``RLP1`` (all integers and floats are little-endian):

=====================  =====================================================
Field                  Description
=====================  =====================================================
``magic``              4 ASCII bytes ``RLP1``
``version``            uint32, currently ``1``
``input_dim``          uint32, observation dimension
``output_dim``         uint32, final output dimension
``num_layers``         uint32, number of dense layers (1..64)
per layer:             uint32 ``in_dim``, uint32 ``out_dim``, uint32 ``act``
weights                ``out_dim * in_dim`` float32, row-major ``[out][in]``
bias                   ``out_dim`` float32
=====================  =====================================================

Activation ids: ``0 = identity``, ``1 = relu``, ``2 = tanh``.

Only deterministic MLP inference on flat float32 observation vectors is
covered. Actions of the form ``action = scale * tanh(z) + bias`` are represented
by appending a diagonal linear layer after the tanh layer; folding ``scale``
into pre-activation weights would be incorrect for a nonlinear activation.
``rl_lab.deploy.torch_export.mlp_to_linear_layers`` does this automatically.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RLP_MAGIC = b"RLP1"
RLP_VERSION = 1
_MAX_LAYERS = 64
_ACTIVATION_IDS = {"identity": 0, "relu": 1, "tanh": 2}
_HEADER_STRUCT = struct.Struct("<4sIIII")
_LAYER_STRUCT = struct.Struct("<III")
_PREFIX_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class LinearLayer:
    """One dense layer of an MLP policy.

    Args:
        weight: Float array with shape ``(out_features, in_features)``. Weights
            are stored as ``float32`` in the exported policy.
        bias: Float array with shape ``(out_features,)``.
        activation: ``"identity"``, ``"relu"`` or ``"tanh"``, applied after the
            affine transform.
    """

    weight: np.ndarray
    bias: np.ndarray
    activation: str = "identity"


def _prepare_layers(layers: Sequence[LinearLayer]) -> list[tuple[np.ndarray, np.ndarray, int]]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of LinearLayer")
    if not 1 <= len(layers) <= _MAX_LAYERS:
        raise ValueError(
            f"layers must contain between 1 and {_MAX_LAYERS} layers, got {len(layers)}"
        )

    prepared: list[tuple[np.ndarray, np.ndarray, int]] = []
    previous_out: int | None = None
    for index, layer in enumerate(layers):
        if not isinstance(layer, LinearLayer):
            raise TypeError(f"layers[{index}] must be a LinearLayer, got {type(layer).__name__}")
        if not isinstance(layer.activation, str) or layer.activation not in _ACTIVATION_IDS:
            supported = ", ".join(sorted(_ACTIVATION_IDS))
            raise ValueError(
                f"layers[{index}].activation must be one of ({supported}), got {layer.activation!r}"
            )

        weight = np.asarray(layer.weight, dtype=np.float32)
        bias = np.asarray(layer.bias, dtype=np.float32)
        if weight.ndim != 2:
            raise ValueError(
                f"layers[{index}].weight must be 2-D (out_features, in_features), "
                f"got shape {weight.shape}"
            )
        out_features, in_features = weight.shape
        if out_features == 0 or in_features == 0:
            raise ValueError(f"layers[{index}] dimensions must be positive, got {weight.shape}")
        if bias.ndim != 1 or bias.shape[0] != out_features:
            raise ValueError(
                f"layers[{index}].bias must have shape ({out_features},), got {bias.shape}"
            )
        if previous_out is not None and in_features != previous_out:
            raise ValueError(
                f"layers[{index}] expects {previous_out} input features to match the "
                f"previous layer output, got {in_features}"
            )
        if not np.all(np.isfinite(weight)):
            raise ValueError(f"layers[{index}].weight contains non-finite values")
        if not np.all(np.isfinite(bias)):
            raise ValueError(f"layers[{index}].bias contains non-finite values")

        contiguous_weight = np.ascontiguousarray(weight, dtype=np.dtype("<f4"))
        contiguous_bias = np.ascontiguousarray(bias, dtype=np.dtype("<f4"))
        prepared.append((contiguous_weight, contiguous_bias, _ACTIVATION_IDS[layer.activation]))
        previous_out = out_features
    return prepared


def _serialize_prepared(prepared: list[tuple[np.ndarray, np.ndarray, int]]) -> bytes:
    input_dim = int(prepared[0][0].shape[1])
    output_dim = int(prepared[-1][0].shape[0])
    parts = [_HEADER_STRUCT.pack(RLP_MAGIC, RLP_VERSION, input_dim, output_dim, len(prepared))]
    for weight, bias, activation_id in prepared:
        out_features, in_features = weight.shape
        parts.append(_LAYER_STRUCT.pack(int(in_features), int(out_features), activation_id))
        parts.append(weight.tobytes(order="C"))
        parts.append(bias.tobytes(order="C"))
    return b"".join(parts)


def policy_to_bytes(layers: Sequence[LinearLayer]) -> bytes:
    """Validate ``layers`` and return the serialized ``RLP1`` policy bytes."""
    return _serialize_prepared(_prepare_layers(layers))


def export_policy(path: str | Path, layers: Sequence[LinearLayer]) -> Path:
    """Serialize ``layers`` to a binary ``.rlp`` policy file.

    Missing parent directories are created. Returns the output path.
    """
    payload = policy_to_bytes(layers)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(payload)
    return output_path


def export_policy_header(
    path: str | Path,
    layers: Sequence[LinearLayer],
    *,
    prefix: str = "rl_policy",
) -> Path:
    """Write the serialized policy as a C/C++ header with a byte-array blob.

    The generated header exposes ``<prefix>_data`` and ``<prefix>_data_len``.
    Load it without a filesystem via
    ``MLPPolicy::from_bytes(<prefix>_data, <prefix>_data_len)``.
    """
    if _PREFIX_PATTERN.fullmatch(prefix) is None:
        raise ValueError(
            f"prefix must be a valid C identifier ([A-Za-z_][A-Za-z0-9_]*), got {prefix!r}"
        )
    payload = policy_to_bytes(layers)
    guard = f"RL_DEPLOY_{prefix.upper()}_DATA_H"
    hex_lines = [
        "    " + ", ".join(f"0x{byte:02x}" for byte in payload[offset : offset + 12]) + ","
        for offset in range(0, len(payload), 12)
    ]
    lines = [
        "/* Auto-generated by rl_lab.deploy.export_policy_header. Do not edit by hand. */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stddef.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        f"static const unsigned char {prefix}_data[] = {{",
        *hex_lines,
        "};",
        f"static const size_t {prefix}_data_len = sizeof({prefix}_data);",
        "",
        "#ifdef __cplusplus",
        "}",
        "#endif",
        "",
        f"#endif /* {guard} */",
        "",
    ]
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
