"""Locate run artifacts, stage canonical datasets and index results for the lab."""

from collections import deque
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_FIXTURES = frozenset(("blocks", "hubs", "ring", "star", "karate"))
MAX_REPLAY_BYTES = 32 * 1024**2


def scratch_root():
    return (
        Path(os.environ.get("FAIRSPARSEPART_SCRATCH", "/rcfs/scratch/dass304/Fair"))
        .expanduser()
        .resolve()
    )


def catalog_path():
    return (
        Path(os.environ.get("FAIRSPARSEPART_CATALOG", ROOT / "visual/catalog.jsonl"))
        .expanduser()
        .resolve()
    )


def _location(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def tiny_educational(cfg, graph):
    return (
        cfg.graph in PUBLIC_FIXTURES
        and graph.n <= 1024
        and graph.m <= 4096
        and graph.x.numel() * graph.x.element_size() <= 4 * 1024**2
    )


def choose_run_path(cfg, graph, run_id):
    """Default run artifacts to scratch and keep large outputs out of the checkout."""
    runs = scratch_root() / "runs"
    if not cfg.out:
        return runs / run_id
    requested = Path(cfg.out).expanduser().resolve()
    if not requested.is_relative_to(ROOT):
        return requested
    checkpoint_bytes = 48 * (2 * cfg.hidden * graph.x.shape[1] + 8 * cfg.hidden**2)
    if cfg.task == "sparse" and cfg.backbone == "tuned_gcn":
        width, depth = cfg.gnn_hidden, cfg.gnn_layers
        checkpoint_bytes += 48 * (graph.x.shape[1] * width + (depth - 1) * width**2)
    frame_bytes = 4 * graph.m + 8 * graph.n + 2048
    trace_bytes = (cfg.epochs + 2) * frame_bytes if cfg.trace == "full" else 0
    if (
        tiny_educational(cfg, graph)
        and checkpoint_bytes + trace_bytes < MAX_REPLAY_BYTES
    ):
        return requested
    relative = requested.relative_to(ROOT)
    if relative.parts[:2] == ("visual", "runs"):
        relative = Path(*relative.parts[2:])
    elif relative.parts[:1] == ("runs",):
        relative = Path(*relative.parts[1:])
    return runs / (relative if relative.parts else run_id)


def stage_graph(cfg, graph):
    """Create one immutable canonical dataset per population/topology/feature/split digest."""
    if tiny_educational(cfg, graph):
        return None
    hashes = graph.audit["hashes"]
    key = hashlib.sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    datasets = scratch_root() / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    target = datasets / key
    metadata = {
        "schema_version": 1,
        "dataset_sha256": key,
        "source": cfg.graph,
        "description": graph.description,
        "nodes": graph.n,
        "edges": graph.m,
        "hashes": hashes,
        "audit": graph.audit,
    }
    if not target.exists():
        staging = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=datasets))
        try:
            arrays = {
                "x": graph.x,
                "u": graph.edges[0],
                "v": graph.edges[1],
                "group": graph.group,
                "train": graph.train,
                "val": graph.val,
                "test": graph.test,
                "ids": graph.ids,
                "y": graph.y,
            }
            for name, array in arrays.items():
                if array is not None:
                    np.save(
                        staging / (name + ".npy"), np.asarray(array), allow_pickle=False
                    )
            (staging / "metadata.json").write_text(
                json.dumps(metadata, allow_nan=False, indent=2) + "\n"
            )
            try:
                staging.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    saved = json.loads((target / "metadata.json").read_text())
    if saved.get("hashes") != hashes or saved.get("dataset_sha256") != key:
        raise ValueError(
            f"canonical dataset metadata disagrees with input fingerprints at {target}"
        )
    return str(target)


def load_staged(folder):
    """Load the exact analyzed feature view, including any recorded column exclusions."""
    from .data import from_arrays

    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text())
    arrays = {
        p.stem: np.load(p, mmap_mode="c", allow_pickle=False)
        for p in folder.glob("*.npy")
    }
    graph = from_arrays(arrays)
    if graph.audit["hashes"] != metadata["hashes"]:
        raise ValueError(f"canonical dataset arrays disagree with metadata at {folder}")
    graph.audit = metadata["audit"]
    graph.description = metadata["description"]
    return graph


def _small_public(config, manifest, folder):
    events = folder / "events.ndjson"
    return (
        config.get("trace") == "full"
        and config.get("graph") in PUBLIC_FIXTURES
        and config.get("nodes") is None
        and manifest["plan"]["n"] <= 1024
        and manifest["plan"]["m"] <= 4096
        and events.is_file()
        and events.stat().st_size <= MAX_REPLAY_BYTES
        and (
            manifest["status"] == "completed"
            or (
                config.get("task") == "partition"
                and manifest["status"] == "no_feasible_candidate_found"
            )
        )
    )


def register_run(folder, *, stage_missing=False):
    """Index an existing, finalized run; repeated registration updates the same run ID."""
    folder = Path(folder).resolve()
    cfg = json.loads((folder / "config.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    result_file = folder / "result.json"
    result = json.loads(result_file.read_text()) if result_file.is_file() else {}
    allowed = (
        "acc",
        "dp",
        "eo",
        "eod",
        "kept",
        "cut",
        "retention",
        "size_violations",
        "mixing_rate",
        "mixing_worst_rate",
    )
    metrics = {
        k: v
        for k, v in result.get("metrics", {}).items()
        if k in allowed and isinstance(v, (float, int, type(None)))
    }
    data_path = manifest.get("dataset_cache")
    if not data_path and stage_missing:
        from .config import resolve
        from .data import load_graph

        settings = resolve({"config": folder / "config.json"})
        graph = load_graph(settings)
        if graph.audit["hashes"] != manifest["graph"]["hashes"]:
            raise ValueError(f"cannot backfill changed input graph for {folder}")
        data_path = stage_graph(settings, graph)
    if not data_path:
        data_path = (
            "Resource/FairGNN_Lab.html#" + cfg["graph"]
            if cfg["graph"] in PUBLIC_FIXTURES and cfg.get("nodes") is None
            else cfg["graph"]
        )
    timestamp = datetime.fromtimestamp(
        (folder / "manifest.json").stat().st_mtime, timezone.utc
    ).isoformat()
    entry = {
        "schema_version": 1,
        "run_id": manifest["run_id"],
        "graph": cfg["graph"],
        "method": cfg["method"],
        "task": cfg["task"],
        "status": manifest["status"],
        "nodes": manifest["plan"]["n"],
        "edges": manifest["plan"]["m"],
        "metrics": metrics,
        "data_path": str(data_path),
        "run_path": _location(folder),
        "finished_utc": timestamp,
        "replay": _small_public(cfg, manifest, folder),
    }
    if cfg.get("mixing_target", "off") != "off":
        entry["mixing"] = {
            "target": cfg["mixing_target"],
            "metric": cfg["mixing_metric"],
            "attribute": cfg["mixing_attribute"],
            "minimum": cfg["min_part_mixing"],
        }
    if cfg["task"] == "sparse":
        entry["backbone"] = cfg.get("backbone", "gcn")
        entry["metric_split"] = result.get("metrics_split")
    path = catalog_path()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a+", encoding="utf8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if stage_missing:
            handle.seek(0)
            previous = None
            for line in handle:
                item = json.loads(line)
                if item["run_id"] == entry["run_id"]:
                    previous = item
            if previous == entry:
                return entry
        handle.write(json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n")
        handle.flush()
    return entry


def catalog_records(limit=100):
    path = catalog_path()
    if not path.exists():
        return []
    with path.open(encoding="utf8") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        recent = deque(handle, maxlen=limit)
    by_id = {}
    for line in reversed(recent):
        item = json.loads(line)
        by_id.setdefault(item["run_id"], item)
    return list(by_id.values())


def public_record(run_id):
    """Only registered public fixture runs can serve per-frame graph data."""
    entry = next(
        (r for r in catalog_records() if r["run_id"] == run_id and r["replay"]), None
    )
    if not entry:
        raise FileNotFoundError("public recording not found")
    folder = ROOT / entry["run_path"]
    cfg = json.loads((folder / "config.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["run_id"] != run_id or not _small_public(cfg, manifest, folder):
        raise ValueError("registered run is ineligible for replay")
    from .evaluate import verify_record

    verify_record(folder)
    with (folder / "events.ndjson").open() as source:
        return {
            "meta": json.loads(next(source)),
            "frames": [json.loads(line) for line in source],
        }
