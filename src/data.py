"""Canonical graph adapters for the lab fixtures, SGAT, local tables and CSR."""

from dataclasses import dataclass
from functools import lru_cache
import csv
import hashlib
import json
import os
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from src.synthetic import generate_graph, split_indices

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "Resource/FairGNN_Lab.html"
BUILTINS = ("blocks", "karate", "hubs", "ring", "star")
CORA_DIGEST = "1ac38ca581468b1c24a6a14ca30f735f384ff8c643b781c657c3d476e382413f"
_CORA_LOAD_LOCK = Lock()


@lru_cache(maxsize=1)
def fixtures():
    # The supplied lab is also the authoritative source of these five small fixtures.
    return json.JSONDecoder().raw_decode(LAB.read_text().split("const BANK=", 1)[1])[0]


def digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(memoryview(a.reshape(-1)).cast("B"))
    return h.hexdigest()


@dataclass
class Graph:
    x: torch.Tensor
    edges: torch.Tensor
    group: torch.Tensor
    y: torch.Tensor | None
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor
    ids: np.ndarray
    audit: dict
    description: str

    @property
    def n(self):
        return self.x.shape[0]

    @property
    def m(self):
        return self.edges.shape[1]


def integers(a, name):
    a = np.asarray(a)
    if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return a.astype(np.int64, copy=False)


def bundle(x, u, v, group=None, y=None, splits=None, ids=None, description=""):
    x = np.asarray(x, dtype=np.float32, order="C")
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("x must be a nonempty finite [nodes,features] array")
    n = len(x)
    u, v = integers(u, "u"), integers(v, "v")
    if u.shape != v.shape or any(
        a.size and (a.min() < 0 or a.max() >= n) for a in (u, v)
    ):
        raise ValueError("edge endpoint outside node rows")
    valid = u != v
    a, b = np.minimum(u[valid], v[valid]), np.maximum(u[valid], v[valid])
    # 64-bit row keys for the simple undirected union, sorted by original row index.
    if n > 3_037_000_499:
        raise ValueError("row-key capacity exceeded")
    key = np.unique(a * n + b)
    edges = np.stack((key // n, key % n))
    ids = np.arange(n) if ids is None else np.asarray(ids)
    if ids.shape != (n,) or ids.dtype.kind not in "iuUS" or len(np.unique(ids)) != n:
        raise ValueError("node IDs must be unique integer or string row keys")
    group = np.full(n, -1) if group is None else integers(group, "group")
    if group.shape != (n,) or (group < -1).any():
        raise ValueError("group must have one entry per row; -1 denotes missing")
    if y is not None:
        y = integers(y, "y")
        if y.shape != (n,) or (y < -1).any():
            raise ValueError("invalid label vector")
    masks = []
    for split in splits if splits is not None else ([], [], []):
        split = np.asarray(split)
        if split.dtype == bool:
            if split.shape != (n,):
                raise ValueError("incorrect split mask length")
            mask = split.copy()
        else:
            s = integers(split, "split index")
            if s.size and (s.min() < 0 or s.max() >= n or len(np.unique(s)) != len(s)):
                raise ValueError("invalid or duplicated split index")
            mask = np.zeros(n, bool)
            mask[s] = True
        masks.append(mask)
    if len(masks) != 3 or (np.sum(masks, axis=0) > 1).any():
        raise ValueError("three disjoint fixed splits required")
    if y is not None and any((y[m] < 0).any() for m in masks):
        raise ValueError("split contains unlabeled nodes")
    hashes = dict(
        edges=digest(edges),
        ids=digest(ids),
        x=digest(x),
        group=digest(group),
        splits=digest(masks),
        y=digest(y) if y is not None else None,
    )
    audit = dict(
        hashes=hashes,
        raw_arcs=len(u),
        dropped_loops=int((~valid).sum()),
        merged_arcs=int(valid.sum() - len(key)),
        direction="undirected_union",
        weights="unit",
    )
    return Graph(
        torch.from_numpy(x),
        torch.from_numpy(edges),
        torch.from_numpy(group),
        torch.from_numpy(y) if y is not None else None,
        *(torch.from_numpy(m) for m in masks),
        ids,
        audit,
        description,
    )


def from_arrays(d):
    if any(k in d for k in ("weights", "weight", "edge_weight", "data")):
        raise ValueError(
            "weighted inputs require an explicit upstream projection to unit edges"
        )
    if "u" in d and "v" in d:
        u, v = d["u"], d["v"]
    elif "indptr" in d and "indices" in d:
        p = integers(d["indptr"], "indptr")
        v = integers(d["indices"], "indices")
        if (
            len(p) != len(d["x"]) + 1
            or p[0] != 0
            or p[-1] != len(v)
            or (np.diff(p) < 0).any()
        ):
            raise ValueError("invalid CSR indptr")
        u = np.repeat(np.arange(len(p) - 1), np.diff(p))
    else:
        raise ValueError("supply u,v or CSR indptr,indices")
    splits = (
        [d[k] for k in ("train", "val", "test")]
        if any(k in d for k in ("train", "val", "test"))
        else None
    )
    return bundle(
        d["x"],
        u,
        v,
        d.get("s", d.get("group")),
        d.get("y"),
        splits,
        d.get("ids"),
        "Local unweighted graph; groups and fixed splits supplied by data owner.",
    )


def from_tables(folder):
    with (folder / "nodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    if not rows or "id" not in rows[0]:
        raise ValueError("nodes.csv requires unique id and x_* features")
    features = [k for k in rows[0] if k.startswith("x_")]
    ids = [r["id"] for r in rows]
    mapping = {k: i for i, k in enumerate(ids)}

    def integer_field(key):
        return [int(r[key]) if r.get(key) else -1 for r in rows]

    tags = [r.get("split", "") for r in rows]
    if set(tags) - {"", "train", "val", "test"}:
        raise ValueError("unknown node split")
    from array import array

    u, v = array("q"), array("q")
    with (folder / "edges.csv").open() as f:
        reader = csv.DictReader(f)
        if set(reader.fieldnames or []) != {"source", "target"}:
            raise ValueError("edges.csv requires exactly source,target columns")
        for r in reader:
            u.append(mapping[r["source"]])
            v.append(mapping[r["target"]])
    return bundle(
        [[float(r[k]) for k in features] for r in rows],
        u,
        v,
        integer_field("group"),
        integer_field("y") if "y" in rows[0] else None,
        [np.array(tags) == k for k in ("train", "val", "test")],
        ids,
        "Local CSV node and edge tables.",
    )


def tunedgnn_cora_split(y):
    """Reproduce medium_graph/class_rand_splits at seed 123, without changing training RNG."""
    gen = torch.Generator().manual_seed(123)
    train, remainder = [], []
    for label in y.unique(sorted=True):
        ids = torch.where(y == label)[0]
        shuffled = ids[torch.randperm(len(ids), generator=gen)]
        train.append(shuffled[:20])
        remainder.append(shuffled[20:])
    rest = torch.cat(remainder)
    rest = rest[torch.randperm(len(rest), generator=gen)]
    return [torch.cat(train).numpy(), rest[:500].numpy(), rest[500:1500].numpy()]


def cora(custom, *, tunedgnn=False):
    # Only this pinned, known PyG fixture is accepted as a torch serialization.
    from torch_geometric.data import Data

    path = Path(
        os.environ.get(
            "FAIRSPARSEPART_CORA",
            "/rcfs/scratch/dass304/EDSparse/data/Planetoid/Cora/processed/data.pt",
        )
    )
    if (
        not path.is_file()
        or hashlib.sha256(path.read_bytes()).hexdigest() != CORA_DIGEST
    ):
        raise ValueError(
            "Cora needs the verified Planetoid data.pt cache (see README) or a local NPZ adapter"
        )
    # safe_globals modifies a process-wide set shared by concurrent lab requests.
    with _CORA_LOAD_LOCK, torch.serialization.safe_globals([Data]):
        d = torch.load(path, map_location="cpu", weights_only=True)[0]
    u, v = d["edge_index"].numpy()
    group = (np.bincount(u, minlength=len(d["x"])) >= 4).astype(np.int64)
    splits = [d[k + "_mask"].numpy() for k in ("train", "val", "test")]
    split_name = "Planetoid public split."
    if custom:
        splits = stratified(group, d["y"].numpy(), 31415)
        split_name = "fixed custom stratified split."
    elif tunedgnn:
        splits = tunedgnn_cora_split(d["y"])
        split_name = (
            "tunedGNN random-class split (seed 123, 20 train vertices per class)."
        )
    return bundle(
        d["x"],
        u,
        v,
        group,
        d["y"],
        splits,
        description="Cora structural group: original degree ≥4; " + split_name,
    )


def stratified(group, y, seed):
    rng = np.random.default_rng(seed)
    out = [[], [], []]
    cells = np.unique(np.stack((group, y), axis=1), axis=0, return_inverse=True)[1]
    for c in np.unique(cells):
        idx = rng.permutation(np.flatnonzero(cells == c))
        for dest, part in zip(
            out, np.split(idx, [int(0.6 * len(idx)), int(0.8 * len(idx))])
        ):
            dest.extend(part.tolist())
    return out


def _load(cfg):
    if cfg.graph in BUILTINS and cfg.nodes is None:
        d = fixtures()[cfg.graph]
        u, v = np.array(d["edges"]).T
        return bundle(
            d["x"],
            u,
            v,
            d["group"],
            d["y"],
            [d[k] for k in ("train", "val", "test")],
            description=d["desc"],
        )
    if cfg.graph in ("cora", "cora-custom", "cora-tunedgnn"):
        return cora(cfg.graph == "cora-custom", tunedgnn=cfg.graph == "cora-tunedgnn")
    if cfg.graph == "blocks" and cfg.nodes:
        u, v, s, y, x = generate_graph(
            cfg.nodes,
            cfg.degree,
            cfg.hs,
            cfg.hy,
            2,
            cfg.graph_seed,
            label_signal=cfg.label_signal,
            sensitive_signal=cfg.sensitive_signal,
            feature_noise=cfg.feature_noise,
            sensitive_ratio=cfg.group_ratio,
        )
        return bundle(
            x,
            u,
            v,
            s,
            y,
            split_indices(s, y, cfg.split_seed),
            description="Four-block SGAT generator. Simulated groups, labels and feature proxies.",
        )
    if cfg.graph in ("hubs", "ring", "star") and cfg.nodes:
        import networkx as nx

        n = cfg.nodes
        if cfg.graph == "hubs":
            graph = nx.barabasi_albert_graph(n, cfg.attachment, seed=cfg.graph_seed)
        elif cfg.graph == "ring":
            graph = nx.watts_strogatz_graph(
                n, int(cfg.degree), cfg.rewiring, seed=cfg.graph_seed
            )
        else:
            graph = nx.star_graph(n - 1)
        u, v = np.array(graph.edges, dtype=np.int64).reshape(-1, 2).T
        rng = np.random.default_rng(cfg.graph_seed + 1)
        s, y = rng.integers(2, size=(2, n))
        x = rng.normal(scale=cfg.feature_noise, size=(n, 4))
        x[:, 0] += cfg.label_signal * (2 * y - 1)
        return bundle(
            x,
            u,
            v,
            s,
            y,
            stratified(s, y, cfg.split_seed),
            description="Synthetic graph with simulated binary groups and labels.",
        )
    if cfg.nodes is not None:
        raise ValueError("--nodes applies to synthetic families only")
    path = Path(cfg.graph)
    if path.is_dir() and (path / "nodes.csv").exists():
        return from_tables(path)
    if path.is_dir() and (path / "x.npy").exists():
        if (path / "metadata.json").is_file():
            metadata = json.loads((path / "metadata.json").read_text())
            if metadata.get("dataset_sha256") and metadata.get("schema_version") == 1:
                from .storage import load_staged

                return load_staged(path)
        return from_arrays(
            {
                p.stem: np.load(p, mmap_mode="c", allow_pickle=False)
                for p in path.glob("*.npy")
            }
        )
    if path.is_dir():
        path = (
            path / "original/graph.npz"
            if (path / "original").is_dir()
            else path / "graph.npz"
        )
    with np.load(path, allow_pickle=False) as d:
        return from_arrays(d)


def load_graph(cfg):
    g = _load(cfg)
    drop = getattr(cfg, "drop_features", [])
    if drop:
        width = g.x.shape[1]
        if (
            len(set(drop)) != len(drop)
            or any(type(j) != int or not 0 <= j < width for j in drop)
            or len(drop) == width
        ):
            raise ValueError(
                "--drop-features must select distinct input columns and leave at least one feature"
            )
        g.x = g.x[:, [j for j in range(width) if j not in drop]].contiguous()
        g.audit["hashes"]["x"] = digest(g.x.numpy())
        g.audit["excluded_feature_columns"] = drop
    return g
