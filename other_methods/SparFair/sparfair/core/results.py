"""Run result containers and their on-disk representation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from datetime import UTC
except ImportError:  # Python < 3.11
    UTC = timezone.utc

from ..config.presets import TUNEDGNN_REVISION


@dataclass
class EpochRecord:
    epoch: int
    loss: float
    task_loss: float
    fairness_loss: float
    train_acc: float
    valid_acc: float
    test_acc: float
    edges_kept: int
    e_usage_pct: float
    training_time_seconds: float
    fairness_terms: dict = field(default_factory=dict)


@dataclass
class RunRecord:
    run: int
    best_epoch: int
    best_valid: float
    training_time_seconds: float
    test_metrics: dict = field(default_factory=dict)
    floor: dict = field(default_factory=dict)
    leakage: dict = field(default_factory=dict)
    weighting_state: dict = field(default_factory=dict)
    epochs: list = field(default_factory=list)


@dataclass
class RunSummary:
    dataset: str
    method: str
    model: str
    fair_terms: str
    target_ratio: float | None
    metric_name: str
    device: str
    config: dict
    runs: list[RunRecord]
    dataset_summary: dict
    split_fingerprints: list[str]
    tag: str = ""
    model_source_revision: str = TUNEDGNN_REVISION
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    def _column(self, name: str) -> list[float]:
        return [
            float(run.test_metrics.get(name, float("nan"))) for run in self.runs
        ]

    def aggregate(self) -> dict:
        """Mean and std of every numeric test metric across runs."""

        if not self.runs:
            return {}
        names = {
            key
            for run in self.runs
            for key, value in run.test_metrics.items()
            if isinstance(value, (int, float, np.floating))
        }
        aggregated: dict[str, float] = {}
        for name in sorted(names):
            values = np.array(self._column(name), dtype=float)
            finite = values[np.isfinite(values)]
            aggregated[f"{name}_mean"] = float(finite.mean()) if finite.size else float("nan")
            aggregated[f"{name}_std"] = float(finite.std()) if finite.size else float("nan")
        aggregated["training_time_seconds"] = float(
            sum(run.training_time_seconds for run in self.runs)
        )
        return aggregated

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["aggregate"] = self.aggregate()
        return payload


def _json_safe(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def save_summary(summary: RunSummary, output_dir: str | Path) -> tuple[Path, Path]:
    """Write ``summary.json`` and append a flat row to ``results.csv``."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "summary.json"
    json_path.write_text(
        json.dumps(summary.to_dict(), indent=2, sort_keys=True, default=_json_safe)
        + "\n",
        encoding="utf-8",
    )

    row = {
        "created_at": summary.created_at,
        "dataset": summary.dataset,
        "method": summary.method,
        "model": summary.model,
        "fair_terms": summary.fair_terms,
        "target_ratio": summary.target_ratio,
        "metric": summary.metric_name,
        "device": summary.device,
        "tag": summary.tag,
        "runs": len(summary.runs),
        "model_source_revision": summary.model_source_revision,
        "split_fingerprints": json.dumps(summary.split_fingerprints),
    }
    row.update(summary.aggregate())
    row["config"] = json.dumps(summary.config, sort_keys=True, default=_json_safe)

    csv_path = output_dir / "results.csv"
    pd.DataFrame([row]).to_csv(
        csv_path, mode="a", index=False, header=not csv_path.exists()
    )
    return json_path, csv_path
