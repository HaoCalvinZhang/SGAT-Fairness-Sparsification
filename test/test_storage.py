import csv
import json
from pathlib import Path

import pytest

from src import storage
from src.cli import main
from src.config import resolve
from src.data import load_graph
from src.evaluate import evaluate
from src.runner import execute
from src.storage import catalog_records, public_record, scratch_root


def test_thinned_replay_keeps_scalar_metrics_and_terminal_decision():
    cfg = resolve(
        dict(
            graph="karate",
            method="full",
            device="cpu",
            threads=1,
            epochs=6,
            log_every=2,
            frame_every=2,
            trace="full",
            defer_test=True,
        )
    )
    result = execute(cfg)
    directory = Path(result["run_dir"])
    with (directory / "metrics.csv").open() as f:
        epochs = {
            int(r["epoch"]) for r in csv.DictReader(f) if r["phase"] == "validation"
        }
    assert epochs == {2, 4, 6}
    header, *frames = map(
        json.loads, (directory / "events.ndjson").read_text().splitlines()
    )
    assert header["cfg"]["frame_every"] == 2
    assert [r["epoch"] for r in frames if not r["done"]] == [2, 6]
    assert frames[-1]["done"] and all(all(r["mask"]) for r in frames)
    assert catalog_records()[0]["metric_split"] == "validation"


def test_small_public_replay_and_large_scratch_dataset(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    monkeypatch.setattr(storage, "ROOT", checkout)
    main(
        [
            "run",
            "--graph",
            "karate",
            "--task",
            "partition",
            "--method",
            "learned",
            "--epochs",
            "1",
            "--parts",
            "3",
            "--trace",
            "full",
            "--threads",
            "1",
            "--device",
            "cpu",
        ]
    )
    entry = catalog_records()[0]
    assert entry["replay"] and entry["status"] == "completed"
    small = Path(entry["run_path"])
    assert small == scratch_root() / "runs" / entry["run_id"]
    assert (small / "metrics.csv").is_file() and (small / "owners.npy").is_file()
    assert (small / "checkpoint.pt").is_file() and (small / "selected.pt").is_file()
    assert (small / "events.ndjson").is_file() and not (
        checkout / "visual/runs"
    ).exists()
    assert public_record(entry["run_id"])["frames"][-1]["done"]

    cfg = resolve(
        {
            "task": "partition",
            "graph": "star",
            "nodes": 1030,
            "parts": 3,
            "method": "random",
            "w_cluster": 0.0,
            "cluster_mode": "off",
            "device": "cpu",
            "threads": 1,
        }
    )
    result = execute(cfg)
    assert Path(result["run_dir"]).parent == scratch_root() / "runs"
    manifest = json.loads((Path(result["run_dir"]) / "manifest.json").read_text())
    data = Path(manifest["dataset_cache"])
    assert (
        data.parent == scratch_root() / "datasets"
        and (data / "metadata.json").is_file()
    )
    cfg.graph, cfg.nodes = str(data), None
    rebuilt = load_graph(cfg)
    assert rebuilt.audit["hashes"] == manifest["graph"]["hashes"]
    assert evaluate(result["run_dir"])["metrics"]["cut"] == result["metrics"]["cut"]
    cfg.out = str(checkout / "analysis" / "star-second")
    second = execute(cfg)
    assert (
        Path(second["run_dir"]) == scratch_root() / "runs" / "analysis" / "star-second"
    )
    assert not (checkout / "analysis" / "star-second").exists()
    assert json.loads((Path(second["run_dir"]) / "manifest.json").read_text())[
        "dataset_cache"
    ] == str(data)
    recent = catalog_records()[0]
    assert (
        recent["nodes"] == 1030
        and not recent["replay"]
        and recent["data_path"] == str(data)
    )
    with pytest.raises(FileNotFoundError):
        public_record(recent["run_id"])


def test_legacy_relative_catalog_path_still_replays(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    monkeypatch.setattr(storage, "ROOT", checkout)
    # An existing catalog can point to a run folder relative to its checkout.
    run = checkout / "visual/runs/old"
    execute(
        resolve(
            {
                "graph": "karate",
                "task": "partition",
                "parts": 3,
                "method": "random",
                "out": str(run),
                "trace": "full",
                "threads": 1,
                "device": "cpu",
            }
        )
    )
    entry = catalog_records()[0]
    assert entry["run_path"] == "visual/runs/old"
    assert public_record(entry["run_id"])["frames"][-1]["done"]
