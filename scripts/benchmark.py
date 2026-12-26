"""Run the benchmark suite, aggregate per-seed results and emit curves/plots.

Example:
    python scripts/benchmark.py --workers 8
    python scripts/benchmark.py --only sac_pendulum --seeds 0,1 --force
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from rl_lab.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
NAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")


def load_suite(path: Path) -> tuple[list[dict[str, Any]], list[int]]:
    data = load_config(path)
    raw_runs = data.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ValueError(f"{path} must contain a non-empty 'runs' list")
    seeds = data.get("seeds", [0, 1, 2, 3, 4])
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
    ):
        raise ValueError("Suite 'seeds' must be a non-empty list of integers")

    runs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw_runs:
        if not isinstance(entry, dict):
            raise ValueError("Each suite run must be a mapping")
        name = entry.get("name")
        config = entry.get("config")
        if not isinstance(name, str) or NAME_PATTERN.fullmatch(name) is None:
            raise ValueError(f"Invalid run name: {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate run name: {name}")
        if not isinstance(config, str) or not config:
            raise ValueError(f"Run {name} requires a config path")
        seen.add(name)
        run_config = load_config(ROOT / config)
        run_seeds = entry.get("seeds", seeds)
        if not isinstance(run_seeds, list) or any(
            isinstance(seed, bool) or not isinstance(seed, int) for seed in run_seeds
        ):
            raise ValueError(f"Run {name} seeds must be integers")
        runs.append(
            {
                "name": name,
                "label": entry.get("label", name),
                "config": config,
                "algorithm": run_config.get("algorithm", "unknown"),
                "env": run_config.get("env", {}).get("id", "unknown"),
                "seeds": list(run_seeds),
            }
        )
    return runs, list(seeds)


def _run_job(
    run: dict[str, Any],
    seed: int,
    *,
    runs_dir: Path,
    force: bool,
) -> dict[str, Any]:
    log_dir = runs_dir / run["name"] / f"seed_{seed}"
    summary_path = log_dir / "summary.json"
    if summary_path.is_file() and not force:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return {"run": run["name"], "seed": seed, "summary": summary, "cached": True}

    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    command = [
        sys.executable,
        "-m",
        "rl_lab.train",
        "--config",
        str(ROOT / run["config"]),
        "--seed",
        str(seed),
        "--log-dir",
        str(log_dir),
        "--threads",
        "1",
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0 or not summary_path.is_file():
        tail = (completed.stderr or completed.stdout)[-1500:]
        raise RuntimeError(
            f"Training failed for {run['name']} seed={seed} (exit {completed.returncode}):\n{tail}"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "run": run["name"],
        "seed": seed,
        "summary": summary,
        "cached": False,
        "elapsed": elapsed,
    }


def _read_eval_curve(path: Path) -> dict[int, float]:
    curve: dict[int, float] = {}
    with path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["tag"] == "eval/mean_return":
                curve[int(row["step"])] = float(row["value"])
    return curve


def _fmt(value: float) -> str:
    return f"{value:.6f}"


def aggregate_runs(
    runs: list[dict[str, Any]],
    job_results: list[dict[str, Any]],
    *,
    results_dir: Path,
) -> list[dict[str, Any]]:
    results_dir.mkdir(parents=True, exist_ok=True)
    by_run: dict[str, list[dict[str, Any]]] = {}
    for result in job_results:
        by_run.setdefault(result["run"], []).append(result)

    summary_rows: list[dict[str, Any]] = []
    for run in runs:
        entries = sorted(by_run.get(run["name"], []), key=lambda item: item["seed"])
        if not entries:
            continue
        seeds = [entry["seed"] for entry in entries]
        best_returns = np.asarray(
            [float(entry["summary"]["best_eval_return"]) for entry in entries], dtype=np.float64
        )
        final_returns = np.asarray(
            [float(entry["summary"]["final_eval_return"]) for entry in entries], dtype=np.float64
        )
        final_lengths = np.asarray(
            [float(entry["summary"]["final_eval_mean_length"]) for entry in entries],
            dtype=np.float64,
        )
        wall_times = [
            float(entry.get("elapsed", entry["summary"].get("wall_time_sec", 0.0)))
            for entry in entries
        ]

        seed_rows: list[dict[str, Any]] = []
        curves: dict[int, list[float]] = {}
        for entry in entries:
            seed = int(entry["seed"])
            summary = entry["summary"]
            seed_rows.append(
                {
                    "run": run["name"],
                    "seed": seed,
                    "best_eval_return": _fmt(float(summary["best_eval_return"])),
                    "best_eval_step": int(summary["best_eval_step"]),
                    "final_eval_return": _fmt(float(summary["final_eval_return"])),
                    "final_eval_std": _fmt(float(summary["final_eval_std"])),
                    "final_eval_mean_length": _fmt(float(summary["final_eval_mean_length"])),
                    "wall_time_sec": _fmt(float(entry["summary"].get("wall_time_sec", 0.0))),
                }
            )
            metrics_path = Path(summary["log_dir"]) / "metrics.csv"
            for step, value in _read_eval_curve(metrics_path).items():
                curves.setdefault(step, []).append(value)

        with (results_dir / f"{run['name']}_seeds.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(seed_rows[0]))
            writer.writeheader()
            writer.writerows(seed_rows)

        with (results_dir / f"{run['name']}_curve.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            fieldnames = ["step", "seed_count", "mean_eval_return", "std_eval_return"]
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for step in sorted(curves):
                values = np.asarray(curves[step], dtype=np.float64)
                writer.writerow(
                    {
                        "step": step,
                        "seed_count": len(values),
                        "mean_eval_return": _fmt(float(values.mean())),
                        "std_eval_return": _fmt(float(values.std(ddof=0))),
                    }
                )

        row = {
            "run": run["name"],
            "label": run["label"],
            "algorithm": run["algorithm"],
            "env": run["env"],
            "config": run["config"],
            "seeds": " ".join(str(seed) for seed in seeds),
            "best_return_mean": float(best_returns.mean()),
            "best_return_std": float(best_returns.std(ddof=0)),
            "final_return_mean": float(final_returns.mean()),
            "final_return_std": float(final_returns.std(ddof=0)),
            "final_mean_length": float(final_lengths.mean()),
            "steps_per_seed": int(entries[0]["summary"]["total_steps"]),
            "wall_time_mean_sec": float(np.mean(wall_times)),
        }
        summary_rows.append(row)

    fieldnames = [
        "run",
        "label",
        "algorithm",
        "env",
        "seeds",
        "best_return_mean",
        "best_return_std",
        "final_return_mean",
        "final_return_std",
        "final_mean_length",
        "steps_per_seed",
        "wall_time_mean_sec",
        "config",
    ]
    with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(
                {
                    **row,
                    **{
                        key: _fmt(row[key])
                        for key in (
                            "best_return_mean",
                            "best_return_std",
                            "final_return_mean",
                            "final_return_std",
                            "final_mean_length",
                            "wall_time_mean_sec",
                        )
                    },
                }
            )
    (results_dir / "summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary_rows


def print_markdown(summary_rows: list[dict[str, Any]]) -> None:
    print("\n| Run | Environment | Seeds | Best eval return | Final eval return |")
    print("|---|---|---:|---:|---:|")
    for row in summary_rows:
        seed_count = len(str(row["seeds"]).split())
        print(
            f"| {row['label']} | {row['env']} | {seed_count} | "
            f"{row['best_return_mean']:.1f} ± {row['best_return_std']:.1f} | "
            f"{row['final_return_mean']:.1f} ± {row['final_return_std']:.1f} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=ROOT / "benchmarks" / "suite.yaml")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "benchmarks" / "results")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "benchmarks" / "runs")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "docs" / "assets")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--only", type=str, default=None, help="Comma-separated run names")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds override")
    parser.add_argument("--force", action="store_true", help="Re-run even if summary.json exists")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    runs, _default_seeds = load_suite(args.suite)
    if args.only:
        wanted = [name.strip() for name in args.only.split(",") if name.strip()]
        known = {run["name"] for run in runs}
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise ValueError(f"Unknown run names: {unknown}")
        runs = [run for run in runs if run["name"] in set(wanted)]
    if args.seeds:
        override = [int(token) for token in args.seeds.split(",")]
        for run in runs:
            run["seeds"] = override

    jobs = [(run, seed) for run in runs for seed in run["seeds"]]
    print(f"Running {len(jobs)} jobs ({len(runs)} runs) with {args.workers} workers", flush=True)
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_job = {
            executor.submit(_run_job, run, seed, runs_dir=args.runs_dir, force=args.force): (
                run,
                seed,
            )
            for run, seed in jobs
        }
        for completed_count, future in enumerate(
            concurrent.futures.as_completed(future_to_job), start=1
        ):
            run, seed = future_to_job[future]
            try:
                result = future.result()
            except Exception as error:  # keep running other jobs, report at the end
                errors.append(str(error))
                print(
                    f"[{completed_count}/{len(jobs)}] FAILED {run['name']} seed={seed}: {error}",
                    flush=True,
                )
                continue
            results.append(result)
            summary = result["summary"]
            cache_note = "cached" if result["cached"] else f"{result['elapsed']:.1f}s"
            print(
                f"[{completed_count}/{len(jobs)}] {run['name']} seed={seed} "
                f"({cache_note}) best={summary['best_eval_return']:.1f} "
                f"final={summary['final_eval_return']:.1f}",
                flush=True,
            )
    if errors:
        raise RuntimeError(f"{len(errors)} benchmark job(s) failed:\n" + "\n".join(errors))

    summary_rows = aggregate_runs(runs, results, results_dir=args.results_dir)
    summary_rows.sort(key=lambda row: [run["name"] for run in runs].index(row["run"]))
    print(f"\nBenchmark completed in {time.perf_counter() - started:.1f}s")
    print_markdown(summary_rows)

    if not args.no_plot:
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "plot_curves.py"),
                "--results-dir",
                str(args.results_dir),
                "--assets-dir",
                str(args.assets_dir),
            ],
            cwd=ROOT,
            check=False,
        )
        if completed.returncode != 0:
            print("Warning: plotting failed; result CSVs were still written.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
