import json
from pathlib import Path

import pytest

from src.cli import main
from src.config import resolve
from src.data import load_graph
from src.evaluate import evaluate
from src.runner import execute
from src.storage import ROOT, catalog_records, public_record, scratch_root


def test_small_public_replay_and_large_scratch_dataset(tmp_path):
    small = tmp_path / "karate"
    main(
        [
            "run",
            "--graph",
            "karate",
            "--task",
            "partition",
            "--method",
            "random",
            "--parts",
            "3",
            "--trace",
            "full",
            "--threads",
            "1",
            "--device",
            "cpu",
            "--out",
            str(small),
        ]
    )
    entry = catalog_records()[0]
    assert entry["replay"] and entry["status"] == "completed"
    assert public_record(entry["run_id"])["frames"][-1]["done"]

    cfg = resolve(
        dict(
            task="partition",
            graph="star",
            nodes=1030,
            parts=3,
            method="random",
            w_cluster=0.0,
            cluster_mode="off",
            device="cpu",
            threads=1,
            out=str(ROOT / "runs" / "star-test"),
        )
    )
    result = execute(cfg)
    assert Path(result["run_dir"]) == scratch_root() / "runs" / "star-test"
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
    cfg.out = str(ROOT / "runs" / "star-second")
    second = execute(cfg)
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
