"""Exercise both learned methods and audit the exported decisions independently."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import resolve
from src.data import load_graph
from src.runner import execute


def verify(cfg, g, result):
    folder = Path(result["run_dir"])
    edges = np.load(folder / "canonical_edges.npy")
    u, v = edges
    if cfg.task == "sparse":
        selected = np.load(folder / "selected.npy")
        assert len(np.unique(selected)) == len(selected) == len(u) // 2
        assert (selected >= 0).all() and (selected < len(u)).all()
        keep = np.zeros(len(u), bool)
        keep[selected] = True
    else:
        owners = np.load(folder / "owners.npy")
        assert owners.shape == (g.n,) and np.array_equal(
            np.bincount(owners), result["capacities"]
        )
        keep = owners[u] == owners[v]
        assert np.array_equal(
            np.flatnonzero(~keep), np.load(folder / "cut_edge_ids.npy")
        )
        assert abs(result["metrics"]["cut"] - (1 - keep.mean())) < 1e-6
    deg = np.bincount(np.r_[u, v], minlength=g.n)
    surviving = np.bincount(np.r_[u[keep], v[keep]], minlength=g.n)
    rates = []
    for k in np.unique(g.group):
        select = (g.group.numpy() == k) & (deg > 0)
        if k >= 0 and select.any():
            rates.append(np.mean(surviving[select] / deg[select]))
    assert abs(result["metrics"]["retention"] - (max(rates) - min(rates))) < 1e-5
    meta = json.loads((folder / "manifest.json").read_text())
    assert meta["status"] == "completed"
    return {
        k: meta[k]
        for k in (
            "device",
            "threads",
            "gpu_uuid",
            "fit_and_audit_seconds",
            "wall_seconds",
            "peak_cuda_allocated_bytes",
        )
        if k in meta
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--nodes", type=int)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--graph", default="blocks")
    a = p.parse_args()
    if a.device == "cuda":
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1, (
            "run inside the one-GPU allocation"
        )
        print("CUDA device:", torch.cuda.get_device_properties(0), flush=True)
    rows = []
    for task in ("sparse", "partition"):
        values = dict(
            task=task,
            device=a.device,
            epochs=a.epochs,
            graph=a.graph,
            hidden=32,
            trace="summary" if a.nodes else "full",
            out=str(a.out / task),
        )
        if a.nodes:
            values.update(nodes=a.nodes, chunk_size=16384)
        if task == "partition":
            values.update(parts=4, teacher_steps=0 if a.nodes else 8)
            if a.nodes:
                values.update(cluster_mode="off", w_cluster=0.0)
        cfg = resolve(values)
        g = load_graph(cfg)
        result = execute(cfg)
        measurement = verify(cfg, g, result)
        rows.append(
            dict(
                task=task,
                method=cfg.method,
                n=g.n,
                m=g.m,
                epochs=a.epochs,
                audit="passed",
                retention=result["metrics"]["retention"],
                **measurement,
            )
        )
        print(json.dumps(rows[-1]), flush=True)
    (Path(result["run_dir"]).parent / "verification.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
