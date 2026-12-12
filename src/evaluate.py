"""Verify and evaluate a recorded FairSparsePart decision without fitting."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .common import retention
from .config import resolve
from .data import digest, load_graph
from .partition_audit import Reference, capacities, hard_audit
from .predictive import SplitMetrics
from .sparse import edge_budget, plain, predict_frozen


def _load(path):
    return json.loads(path.read_text())


def verify_record(folder):
    """Verify on-disk graph indexing and decision against the run and event log."""
    folder = Path(folder)
    manifest = _load(folder / "manifest.json")
    result = _load(folder / "result.json")
    cfg = resolve({"config": folder / "config.json"})
    diagnostic_partition = (
        cfg.task == "partition" and manifest["status"] == "no_feasible_candidate_found"
    )
    if (
        manifest["status"] not in ("completed", "infeasible")
        and not diagnostic_partition
    ):
        raise ValueError("evaluation requires a finalized run")
    graph_hashes = manifest["graph"]["hashes"]
    edges = np.load(folder / "canonical_edges.npy", mmap_mode="r", allow_pickle=False)
    ids = np.load(folder / "node_ids.npy", mmap_mode="r", allow_pickle=False)
    if digest(edges) != graph_hashes["edges"] or digest(ids) != graph_hashes["ids"]:
        raise ValueError(
            "saved canonical edge table or external node IDs failed hash verification"
        )
    key = "owners" if cfg.task == "partition" else "selected"
    decision = np.load(folder / (key + ".npy"), allow_pickle=False)
    if (
        decision.ndim != 1
        or decision.dtype != np.int64
        or digest(decision) != result["decision_sha256"]
    ):
        raise ValueError("saved decision differs from its SHA-256 digest")
    if key in result and not np.array_equal(result[key], decision):
        raise ValueError("inline and binary decisions differ")
    if cfg.task == "partition":
        cap = capacities(len(ids), cfg.parts)
        if (
            len(decision) != len(ids)
            or np.any(decision < 0)
            or np.any(decision >= cfg.parts)
            or not np.array_equal(np.bincount(decision, minlength=cfg.parts), cap)
        ):
            raise ValueError("partition violates the recorded capacity constraint")
    elif (
        len(decision) != edge_budget(cfg, edges.shape[1])
        or np.any(decision < 0)
        or np.any(decision >= edges.shape[1])
        or np.any(np.diff(decision) <= 0)
    ):
        raise ValueError(
            "selected IDs violate the recorded budget or canonical ordering"
        )
    final = None
    trace_hash = hashlib.sha256()
    with (folder / "events.ndjson").open("rb") as events:
        for seq, line in enumerate(events):
            trace_hash.update(line)
            event = json.loads(line)
            if (
                seq != event["seq"]
                or event["run_id"] != manifest["run_id"]
                or final is not None
            ):
                raise ValueError("replay event sequence or run ID mismatch")
            if seq == 0:
                if (
                    event.get("kind") != "start"
                    or event["graph_hash"] != graph_hashes["edges"]
                ):
                    raise ValueError("replay graph hash or header mismatch")
                if "graph" in event:
                    rendered = (
                        np.asarray(event["graph"]["edges"], dtype=np.int64)
                        .reshape(-1, 2)
                        .T
                    )
                    if not np.array_equal(rendered, edges):
                        raise ValueError("replay edge table mismatch")
            if event.get("done"):
                final = event
    if not final or final["status"] != manifest["status"]:
        raise ValueError("replay missing matching terminal event")
    checksum = trace_hash.hexdigest()
    if manifest.get("events_sha256") and checksum != manifest["events_sha256"]:
        raise ValueError("replay event file failed SHA-256 verification")
    if cfg.trace == "full":
        mask = np.asarray(final.get("mask"))
        if mask.shape != (edges.shape[1],) or not np.isin(mask, (0, 1)).all():
            raise ValueError("invalid replay mask")
        if cfg.task == "partition":
            if not np.array_equal(final["part"], decision) or not np.array_equal(
                mask, decision[edges[0]] == decision[edges[1]]
            ):
                raise ValueError(
                    "replay final owners or induced edges differ from saved decision"
                )
        elif not np.array_equal(decision, np.flatnonzero(mask)):
            raise ValueError("replay final mask differs from saved decision")
    verification = {
        "decision_sha256": result["decision_sha256"],
        "events_sha256": checksum,
        "trace_checksum_recorded": bool(manifest.get("events_sha256")),
        "final_frame_decision_verified": cfg.trace == "full",
    }
    return cfg, manifest, result, decision, verification


@torch.no_grad()
def evaluate(source, split=None, device="cpu"):
    folder = Path(source)
    cfg, manifest, result, decision, verification = verify_record(folder)
    if cfg.task == "partition" and split:
        raise ValueError("partition evaluation uses the whole graph; omit --split")
    if manifest.get("dataset_cache"):
        from .storage import load_staged

        g = load_staged(manifest["dataset_cache"])
    else:
        g = load_graph(cfg)
    if g.audit["hashes"] != manifest["graph"]["hashes"]:
        raise ValueError(
            "current input graph, features, groups, labels or fixed splits differ from the run"
        )
    output = {
        "task": cfg.task,
        "method": cfg.method,
        "run_id": manifest["run_id"],
        "verified": verification,
    }
    if cfg.task == "partition":
        reference = Reference.build(g, cfg)
        output.update(
            scope="graph", metrics=hard_audit(reference, decision, cfg.parts, cfg)
        )
        return output
    mask = torch.zeros(g.m)
    mask[torch.from_numpy(decision)] = 1
    structural = plain(retention(mask, g.edges, g.group, g.n))
    output.update(kept=len(decision), retention=structural)
    if result.get("status") == "infeasible" or not result.get(
        "predictive_objective_active", True
    ):
        if split == "test":
            raise ValueError(
                "test evaluation requires a feasible selected predictive model"
            )
        if not result.get("predictive_objective_active", True):
            output["scope"] = "graph"
            return output
    split = split or "validation"
    if split not in ("validation", "test", "train"):
        raise ValueError("split must be validation, train or test")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested cuda is unavailable in this process")
    target = (
        "cuda:0"
        if device == "cuda" or (device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    path = folder / "sparse_best.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not np.array_equal(state["selected"].numpy(), decision):
        raise ValueError("frozen classifier and run decision use different edges")
    archived_logits = state["logits"]
    del state
    logits = predict_frozen(g, path, device=target, chunk_size=cfg.chunk_size).cpu()
    if not torch.allclose(logits, archived_logits, rtol=1e-4, atol=1e-5):
        raise ValueError("recomputed frozen predictions disagree with archived logits")
    eligible = g.val if split == "validation" else getattr(g, split)
    metrics = SplitMetrics(
        g.y,
        g.group,
        eligible,
        logits.size(1),
        torch.unique(g.group[g.group >= 0]),
        cfg.min_support,
    )
    output.update(
        scope=split, metrics=metrics.evaluate(logits, hard=True, detailed=True)
    )
    return output
