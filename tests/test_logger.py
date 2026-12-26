import csv
import json
from pathlib import Path

import numpy as np
import pytest

from rl_lab.utils import Logger


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_logger_writes_metrics_csv_and_config_snapshot(tmp_path: Path):
    log_dir = tmp_path / "run"
    config = {"algorithm": "dqn", "learning_rate": 0.001, "备注": "中文"}

    with Logger(log_dir, config=config) as logger:
        logger.log({"train/loss": 0.5, "train/return": 1.0}, step=1)
        logger.log({"train/loss": 0.25}, step=2)
        logger.log({}, step=3)

    rows = _read_rows(log_dir / "metrics.csv")
    assert [(int(row["step"]), row["tag"], float(row["value"])) for row in rows] == [
        (1, "train/loss", 0.5),
        (1, "train/return", 1.0),
        (2, "train/loss", 0.25),
    ]
    assert logger.metrics_path == log_dir / "metrics.csv"

    saved_config = json.loads((log_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_config == config


def test_logger_accepts_numpy_scalars(tmp_path: Path):
    with Logger(tmp_path) as logger:
        logger.log({"loss": np.float32(0.125)}, step=np.int64(4))

    rows = _read_rows(tmp_path / "metrics.csv")
    assert len(rows) == 1
    assert int(rows[0]["step"]) == 4
    assert float(rows[0]["value"]) == pytest.approx(0.125)


def test_logger_finish_is_idempotent_and_closed_logger_rejects_logs(tmp_path: Path):
    logger = Logger(tmp_path)
    logger.finish()
    logger.finish()

    with pytest.raises(RuntimeError, match="closed"):
        logger.log({"loss": 0.5}, step=0)


def test_logger_rejects_invalid_step(tmp_path: Path):
    with Logger(tmp_path) as logger:
        with pytest.raises(ValueError):
            logger.log({"loss": 0.5}, step=-1)
        with pytest.raises(TypeError):
            logger.log({"loss": 0.5}, step=1.5)  # type: ignore[arg-type]


def test_logger_creates_tensorboard_events_when_available(tmp_path: Path):
    pytest.importorskip("torch.utils.tensorboard")

    tensorboard_dir = tmp_path / "tb_run"
    with Logger(tensorboard_dir, use_tensorboard=True) as logger:
        logger.log({"train/loss": 0.5}, step=1)

    events = list((tensorboard_dir / "tensorboard").glob("events.out.tfevents.*"))
    assert events
