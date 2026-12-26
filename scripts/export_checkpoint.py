"""Export a trained checkpoint (DQN/PPO/DDPG/TD3/SAC) to .rlp and optionally .h."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rl_lab.deploy import export_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output .rlp path")
    parser.add_argument(
        "--header", type=Path, default=None, help="Optional C/C++ header output path"
    )
    parser.add_argument("--prefix", type=str, default="rl_policy")
    args = parser.parse_args()

    summary = export_checkpoint(
        args.checkpoint, args.output, header_path=args.header, prefix=args.prefix
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
