"""Export a tiny random MLP to smoke-test the C++ inference runtime.

The exported weights are random, NOT a trained RL policy. Their only purpose is
to verify the export -> C++ inference pipeline end to end.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rl_lab.deploy import LinearLayer, export_policy, export_policy_header


def build_demo_layers(seed: int = 0) -> list[LinearLayer]:
    rng = np.random.default_rng(seed)

    def dense(out_features: int, in_features: int, activation: str) -> LinearLayer:
        bound = 1.0 / np.sqrt(in_features)
        weight = rng.uniform(-bound, bound, size=(out_features, in_features)).astype(np.float32)
        bias = rng.uniform(-bound, bound, size=(out_features,)).astype(np.float32)
        return LinearLayer(weight=weight, bias=bias, activation=activation)

    # Matches a CartPole-like observation (4) and a two-output action head.
    return [
        dense(16, 4, "tanh"),
        dense(2, 16, "tanh"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("build/demo_policy"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    layers = build_demo_layers(args.seed)
    binary_path = export_policy(args.out_dir / "demo_policy.rlp", layers)
    header_path = export_policy_header(args.out_dir / "demo_policy.h", layers, prefix="demo_policy")
    print(f"binary policy: {binary_path}")
    print(f"header policy: {header_path}")


if __name__ == "__main__":
    main()
