"""Versioned CLI, browser and JSON configuration."""

import argparse
import json
import math
from pathlib import Path

SPARSE = ("learned", "random", "knn", "mst", "full", "frozen")
BACKBONES = ("gcn", "tuned_gcn")
CORA_GRAPHS = ("cora", "cora-custom", "cora-tunedgnn")
MIXING_TARGETS = ("off", "homophily", "heterophily")
MIXING_METRICS = ("edge", "node")
MIXING_ATTRIBUTES = ("group", "train_label")
PARTITION = (
    "learned",
    "metis",
    "metis_rb",
    "metis_multi",
    "random",
    "stratified",
    "cut",
    "ldg",
    "multilevel",
    "frozen_transfer",
    "stratified_ldg",
    "fennel",
    "teacher",
    "fair_swap",
    "teacher_only",
    "gap_style",
)
WEIGHTS = {
    "sparse": dict(acc=1.0, dp=0.25, eo=0.25, eod=0.0, cegap=0.25, retention=0.25),
    "partition": dict(
        node=1.0,
        edge=1.0,
        degree=1.0,
        cluster=0.5,
        cut=0.5,
        retention=0.5,
        edge_balance=0.0,
        mixing=1.0,
    ),
}
ALIASES = {"sp": "dp", "eopp": "eo", "eodds": "eod", "fs_ce": "cegap"}


def arguments(p):
    """Suppress parser defaults so JSON fields can be overridden individually."""
    p.add_argument("--config", type=Path)
    p.add_argument("--task", choices=list(WEIGHTS))
    p.add_argument("--sparse-policy", choices=["task_guided", "gumbel"])
    p.add_argument(
        "--backbone", choices=BACKBONES, help="classifier used on the selected edges"
    )
    p.add_argument(
        "--gnn-hidden", type=int, help="hidden width of the tuned GCN classifier"
    )
    p.add_argument(
        "--gnn-layers", type=int, help="graph convolution depth of the tuned GCN"
    )
    p.add_argument(
        "--mixing-target",
        choices=MIXING_TARGETS,
        help="within-part preference for matching or differing endpoint attributes",
    )
    p.add_argument(
        "--mixing-metric",
        choices=MIXING_METRICS,
        help="weight each eligible internal edge or each supported node equally",
    )
    p.add_argument(
        "--mixing-attribute",
        choices=MIXING_ATTRIBUTES,
        help="use observed groups or explicitly opt into training class labels",
    )
    p.add_argument(
        "--min-part-mixing",
        type=float,
        help="prioritize partitions meeting this target rate in every part (0 to 1)",
    )
    for name in ("graph", "method", "out", "resume", "frozen_from"):
        p.add_argument("--" + name.replace("_", "-"))
    for name in (
        "edges",
        "nodes",
        "epochs",
        "seed",
        "parts",
        "hidden",
        "chunk_size",
        "threads",
        "knn_k",
        "teacher_steps",
        "teacher_seeds",
        "sinkhorn_iters",
        "triangle_limit",
        "min_support",
        "ldg_passes",
        "graph_seed",
        "split_seed",
        "attachment",
        "patience",
        "log_every",
        "frame_every",
        "coarse_nodes",
        "candidate_parts",
        "refine_steps",
    ):
        p.add_argument("--" + name.replace("_", "-"), type=int)
    for name in (
        "budget",
        "degree",
        "hs",
        "hy",
        "group_ratio",
        "label_signal",
        "sensitive_signal",
        "feature_noise",
        "rewiring",
        "lr",
        "temperature",
        "temperature_end",
        "weight_decay",
        "dropout",
        "gamma",
        "accuracy_floor",
        "teacher_weight",
        "memory_limit_gib",
        "max_cut",
        "min_group_retention",
    ):
        p.add_argument("--" + name.replace("_", "-"), type=float)
    p.add_argument("--trace", choices=["off", "summary", "full"])
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--cluster-mode", choices=["off", "exact"])
    p.add_argument("--affinity", choices=["learned", "shuffled", "unit", "node_only"])
    p.add_argument("--defer-test", action="store_true")
    p.add_argument("--drop-features", type=int, nargs="+")
    p.add_argument("--dry-run", action="store_true")
    for key in sorted(set().union(*WEIGHTS.values(), ALIASES.keys())):
        p.add_argument("--w-" + key.replace("_", "-"), type=float)
    return p


DEFAULTS = dict(
    schema_version=1,
    task="sparse",
    graph="blocks",
    method="learned",
    sparse_policy="task_guided",
    device="auto",
    out=None,
    resume=None,
    frozen_from=None,
    defer_test=False,
    edges=None,
    budget=None,
    nodes=None,
    epochs=40,
    seed=7,
    parts=3,
    hidden=64,
    chunk_size=32768,
    threads=None,
    knn_k=3,
    teacher_steps=0,
    teacher_seeds=2,
    sinkhorn_iters=15,
    coarse_nodes=2048,
    candidate_parts=8,
    refine_steps=0,
    triangle_limit=2_000_000,
    min_support=1,
    ldg_passes=1,
    graph_seed=42,
    split_seed=31415,
    attachment=2,
    patience=0,
    log_every=1,
    frame_every=1,
    degree=12.0,
    hs=0.7,
    hy=0.65,
    group_ratio=0.5,
    label_signal=0.5,
    sensitive_signal=0.5,
    feature_noise=1.0,
    rewiring=0.1,
    lr=0.01,
    temperature=1.0,
    temperature_end=None,
    weight_decay=0.0005,
    dropout=0.3,
    gamma=0.5,
    accuracy_floor=None,
    max_cut=None,
    min_group_retention=None,
    teacher_weight=0.2,
    memory_limit_gib=None,
    trace="summary",
    cluster_mode="exact",
    affinity="learned",
    dry_run=False,
    drop_features=[],
)


def replay_epoch(cfg, epoch):
    """Retain one graph frame per frame_every logged epochs, starting with the first."""
    interval = getattr(cfg, "log_every", 1)
    return (
        epoch % interval == 0
        and (epoch // interval - 1) % getattr(cfg, "frame_every", 1) == 0
    )


def resolve(fields):
    fields = dict(fields)
    path = fields.pop("config", None)
    base = json.loads(Path(path).read_text()) if path else {}
    for layer in (base, fields):
        for alias, key in ALIASES.items():
            if "w_" + alias in layer:
                if "w_" + key in layer:
                    raise ValueError(f"duplicate weight {key} and alias {alias}")
                layer["w_" + key] = layer.pop("w_" + alias)
    opts = {**base, **fields}
    if (
        "method" in fields
        and fields["method"] != "learned"
        and "sparse_policy" not in fields
    ):
        opts.pop("sparse_policy", None)
    if "budget" in fields and "edges" not in fields:
        opts["edges"] = None
    if "edges" in fields and "budget" not in fields:
        opts["budget"] = None
    task = opts.get("task", "sparse")
    defaults = {**DEFAULTS, **{"w_" + k: v for k, v in WEIGHTS[task].items()}}
    if task == "sparse":
        # Old materialized configs have the complete legacy optimizer settings.
        # Short user-authored configs should receive the same defaults as the CLI.
        materialized = {
            "schema_version",
            "task",
            "epochs",
            "hidden",
            "dropout",
            "weight_decay",
            "chunk_size",
            "temperature",
        }
        old_record = "backbone" not in opts and (
            materialized.issubset(base)
            or materialized.issubset(fields)
            or (
                path is not None
                and Path(path).name == "config.json"
                and Path(path).with_name("manifest.json").is_file()
            )
        )
        new_cora = opts.get("graph") in CORA_GRAPHS and not (
            old_record or opts.get("resume")
        )
        backbone = opts.get("backbone", "tuned_gcn" if new_cora else "gcn")
        if backbone not in BACKBONES:
            raise ValueError("unknown sparse classifier backbone")
        defaults.update(backbone=backbone, gnn_hidden=512, gnn_layers=3)
        if backbone == "tuned_gcn":
            defaults.update(epochs=500, lr=0.001, dropout=0.7, weight_decay=0.0005)
            if opts.get("graph") == "cora":
                defaults.update(gnn_hidden=256, lr=0.003, dropout=0.5)
    if task == "partition":
        defaults.update(
            mixing_target="off",
            mixing_metric="edge",
            mixing_attribute="group",
            min_part_mixing=None,
        )
    if opts.keys() - defaults.keys():
        raise ValueError(
            f"unrecognized or inapplicable settings: {sorted(opts.keys() - defaults.keys())}"
        )
    d = argparse.Namespace(**(defaults | opts))
    if task == "sparse" and any(
        type(v) is not int or v < 1 for v in (d.gnn_hidden, d.gnn_layers)
    ):
        raise ValueError("gnn_hidden and gnn_layers must be positive integers")
    if task == "partition":
        if (
            d.mixing_target not in MIXING_TARGETS
            or d.mixing_metric not in MIXING_METRICS
            or d.mixing_attribute not in MIXING_ATTRIBUTES
        ):
            raise ValueError("invalid partition mixing target, metric or attribute")
        if d.min_part_mixing is not None and (
            d.mixing_target == "off"
            or type(d.min_part_mixing) not in (float, int)
            or not 0 <= d.min_part_mixing <= 1
        ):
            raise ValueError(
                "--min-part-mixing requires an active mixing target and a minimum in [0,1]"
            )
    if d.schema_version != 1 or d.method not in (
        SPARSE if task == "sparse" else PARTITION
    ):
        raise ValueError(f"unsupported schema, task or method ({task}/{d.method})")
    if d.device not in ("cpu", "cuda", "auto") or d.trace not in (
        "off",
        "summary",
        "full",
    ):
        raise ValueError("invalid device or trace mode")
    if d.sparse_policy not in ("task_guided", "gumbel") or (
        d.sparse_policy == "gumbel" and (d.task != "sparse" or d.method != "learned")
    ):
        raise ValueError("--sparse-policy gumbel requires learned sparsification")
    for k in (
        "seed",
        "parts",
        "epochs",
        "hidden",
        "chunk_size",
        "log_every",
        "frame_every",
        "knn_k",
        "teacher_seeds",
        "sinkhorn_iters",
        "min_support",
        "ldg_passes",
        "graph_seed",
        "split_seed",
        "attachment",
        "teacher_steps",
        "triangle_limit",
        "threads",
        "nodes",
        "edges",
        "patience",
    ):
        v = getattr(d, k)
        if v is not None and (
            type(v) is not int
            or v
            < (
                0
                if k
                in (
                    "edges",
                    "seed",
                    "graph_seed",
                    "split_seed",
                    "teacher_steps",
                    "triangle_limit",
                    "patience",
                )
                else 1
            )
        ):
            raise ValueError(f"invalid {k}")
    for k, v in vars(d).items():
        if type(v) is float and not math.isfinite(v):
            raise ValueError(f"{k} must be finite")
        if k.startswith("w_") and (type(v) not in (int, float) or v < 0):
            raise ValueError(f"{k} requires a nonnegative weight")
    if not any(
        getattr(d, "w_" + key) > 0
        for key in WEIGHTS[task]
        if key != "mixing" or d.mixing_target != "off"
    ):
        raise ValueError("select at least one positive objective weight")
    if d.budget is not None and (d.edges is not None or not 0 <= d.budget <= 1):
        raise ValueError("specify either --budget in [0,1] or --edges")
    if task == "sparse" and d.budget is None and d.edges is None:
        d.budget = 0.5
    if task == "partition" and (d.budget is not None or d.edges is not None):
        raise ValueError("edge budgets apply to sparsification")
    for name in ("max_cut", "min_group_retention"):
        v = getattr(d, name)
        if v is not None and (
            task != "partition" or type(v) not in (int, float) or not 0 <= v <= 1
        ):
            raise ValueError(f"{name} is a partition constraint in [0,1]")
    if (
        d.lr <= 0
        or d.temperature <= 0
        or not 0 <= d.gamma <= 1
        or not 0 <= d.dropout < 1
        or d.weight_decay < 0
        or d.teacher_weight < 0
    ):
        raise ValueError(
            "invalid optimizer, temperature, gamma, teacher weight or dropout setting"
        )
    if d.memory_limit_gib is not None and d.memory_limit_gib <= 0:
        raise ValueError("memory limit must be positive")
    if d.affinity not in (
        "learned",
        "shuffled",
        "unit",
        "node_only",
    ) or d.cluster_mode not in ("off", "exact"):
        raise ValueError("unknown affinity or clustering mode")
    if (
        type(d.coarse_nodes) != int
        or d.coarse_nodes < 2
        or type(d.candidate_parts) != int
        or d.candidate_parts < 1
        or type(d.refine_steps) != int
        or d.refine_steps < 0
    ):
        raise ValueError("invalid quotient size, candidate count, or refinement count")
    return d
