"""Plot aggregated benchmark learning curves from ``*_curve.csv`` files."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def plot_all(results_dir: Path, assets_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary_path = results_dir / "summary.csv"
    with summary_path.open("r", newline="", encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    groups: dict[str, list[dict[str, str]]] = {}
    for row in summary:
        groups.setdefault(row["env"], []).append(row)

    assets_dir.mkdir(parents=True, exist_ok=True)
    palette = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#d97706", "#0891b2"]
    saved: list[Path] = []
    for env_id, rows in groups.items():
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        for index, row in enumerate(rows):
            curve_path = results_dir / f"{row['run']}_curve.csv"
            with curve_path.open("r", newline="", encoding="utf-8") as file:
                curve = list(csv.DictReader(file))
            if not curve:
                continue
            steps = [int(item["step"]) for item in curve]
            mean = [float(item["mean_eval_return"]) for item in curve]
            std = [float(item["std_eval_return"]) for item in curve]
            color = palette[index % len(palette)]
            ax.plot(steps, mean, color=color, linewidth=2.0, label=row["label"])
            ax.fill_between(
                steps,
                [m - s for m, s in zip(mean, std, strict=True)],
                [m + s for m, s in zip(mean, std, strict=True)],
                color=color,
                alpha=0.16,
                linewidth=0.0,
            )
        ax.set_title(f"{env_id} — deterministic evaluation", fontsize=13, fontweight="bold")
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Episode return (mean ± std across seeds)")
        ax.grid(True, alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if env_id == "CartPole-v1":
            ax.set_ylim(0.0, 525.0)
        ax.legend(frameon=False, loc="best")
        fig.tight_layout()
        output = assets_dir / f"curves_{_slug(env_id)}.png"
        fig.savefig(output, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(output)
        print(f"Saved plot: {output}")
    return saved


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=root / "benchmarks" / "results")
    parser.add_argument("--assets-dir", type=Path, default=root / "docs" / "assets")
    args = parser.parse_args()
    plot_all(args.results_dir, args.assets_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
