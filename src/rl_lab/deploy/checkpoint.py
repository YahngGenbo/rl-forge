"""Export trained agent checkpoints to the portable C++ inference format."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from rl_lab.deploy.mlp import LinearLayer, export_policy, export_policy_header

if TYPE_CHECKING:
    from rl_lab.agents import Agent


def export_agent_policy(
    agent: Agent,
    output_path: str | Path,
    *,
    header_path: str | Path | None = None,
    prefix: str = "rl_policy",
) -> dict[str, Any]:
    """Export an agent's deterministic policy network to ``.rlp`` (and optionally ``.h``)."""
    export_layers = getattr(agent, "export_layers", None)
    if not callable(export_layers):
        raise TypeError(f"{type(agent).__name__} does not expose export_layers()")
    layers: list[LinearLayer] = export_layers()
    binary_path = export_policy(output_path, layers)
    header_written: Path | None = None
    if header_path is not None:
        header_written = export_policy_header(header_path, layers, prefix=prefix)
    return {
        "algorithm": type(agent).__name__.lower(),
        "binary": str(binary_path),
        "header": None if header_written is None else str(header_written),
        "input_dim": int(layers[0].weight.shape[1]),
        "output_dim": int(layers[-1].weight.shape[0]),
        "num_layers": len(layers),
    }


def export_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    header_path: str | Path | None = None,
    prefix: str = "rl_policy",
    device: str = "cpu",
    algorithm: str | None = None,
) -> dict[str, Any]:
    """Load a checkpoint and export its deterministic network for C++ inference."""
    from rl_lab.agents import load_agent

    agent = load_agent(checkpoint_path, device=device, algorithm=algorithm)
    return export_agent_policy(agent, output_path, header_path=header_path, prefix=prefix)
