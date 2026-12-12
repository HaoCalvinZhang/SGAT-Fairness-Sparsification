"""Run a paired FairSparsePart pilot; freeze the validation selections before scoring test.

Example: python -m src sweep --out /rcfs/scratch/dass304/Fair/runs/pilot1 --device cuda
Full controls: --suite controls --graphs blocks karate --seeds 7 13 19 --budgets .1 .3 .5 .7 --parts 2 4 8
"""

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.config import resolve
from src.data import load_graph
from src.predictive import SplitMetrics
from src.runner import execute, write_json
from src.sparse import fingerprint, input_fingerprint

PREDICTIVE = {"w_dp": 0.25, "w_eo": 0.25, "w_eod": 0.0, "w_cegap": 0.25}
CE_ONLY = {**dict.fromkeys(PREDICTIVE, 0.0), "w_retention": 0.0}


def sparse_variants(suite):
    learned = {
        "combined": {"method": "learned"},
        "ce": {"method": "learned", **CE_ONLY},
    }
    if suite == "controls":
        learned.update(
            predictive={"method": "learned", **PREDICTIVE, "w_retention": 0.0},
            retention={"method": "learned", **CE_ONLY, "w_retention": 0.25},
        )
    fixed = ("random", "knn", "mst", "full") if suite == "controls" else ("random",)
    return learned | {m: {"method": m} for m in fixed}


def partition_variants(suite, teacher_steps):
    variants = {"direct": {"method": "learned"}, "random": {"method": "random"}}
    if suite == "controls":
        for name in ("teacher", "teacher_only", "fair_swap"):
            variants[name] = {"method": name, "teacher_steps": teacher_steps}
        variants["supervised"] = {"method": "learned", "teacher_steps": teacher_steps}
        for affinity in ("unit", "shuffled", "node_only"):
            variants[affinity] = {"method": "learned", "affinity": affinity}
        for m in (
            "gap_style",
            "stratified",
            "ldg",
            "stratified_ldg",
            "fennel",
            "cut",
            "metis",
            "metis_rb",
            "metis_multi",
        ):
            variants[m] = {"method": m}
    return variants


def cases(args):
    for graph_idx, graph in enumerate(args.graphs):
        base = {
            "graph": graph,
            "epochs": args.epochs,
            "device": args.device,
            "threads": args.threads,
            "hidden": args.hidden,
            "chunk_size": args.chunk_size,
            "trace": "off",
        }
        if "sparse" in args.tasks:
            for variant, fields in sparse_variants(args.suite).items():
                budgets = [1.0] if variant == "full" else args.budgets
                for budget in budgets:
                    for i, lr in enumerate(args.lrs):
                        for seed in args.seeds:
                            name = f"g{graph_idx}-s-{variant}-b{budget:g}-lr{i}-s{seed}"
                            config = (
                                base
                                | fields
                                | {
                                    "budget": budget,
                                    "task": "sparse",
                                    "seed": seed,
                                    "lr": lr,
                                    "defer_test": True,
                                    "accuracy_floor": args.accuracy_floor,
                                }
                            )
                            yield name, variant, config
        if "partition" in args.tasks:
            for variant, fields in partition_variants(
                args.suite, args.teacher_steps
            ).items():
                for k in args.parts:
                    for seed in args.seeds:
                        name = f"g{graph_idx}-p-{variant}-k{k}-s{seed}"
                        yield (
                            name,
                            variant,
                            base
                            | fields
                            | {
                                "parts": k,
                                "task": "partition",
                                "seed": seed,
                                "lr": args.lrs[0],
                            },
                        )


def unavailable(method):
    if method in ("metis", "metis_rb", "metis_multi") and not shutil.which("gpmetis"):
        return "gpmetis unavailable"
    return None


def write_csv(path, rows):
    if not rows:
        return
    keys = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def scalar(row):
    return {
        k: v for k, v in row.items() if isinstance(v, (float, int, bool)) or v is None
    }


def select_sparse(fits):
    """One learning rate per graph/budget/variant, shared across the specified seeds."""
    cells = defaultdict(lambda: defaultdict(list))
    for fit in fits:
        cells[fit["graph"], fit["variant"], fit["budget"]][fit["lr"]].append(fit)
    selected, frontier = [], []
    for (graph, variant, budget), alternatives in cells.items():
        candidates = []
        for lr, group in alternatives.items():
            if any(row["status"] != "completed" for row in group):
                continue
            acc = np.mean([row["validation"]["acc"] for row in group])
            # Equal weight for supported predictive gaps and the shared retention gap.
            # CE deviation has loss units, so it remains in the table, outside this selector.
            gaps = {
                m: float(np.mean([r["validation"][m] for r in group]))
                for m in ("dp", "eo", "eod", "retention")
                if all(r["validation"].get(m) is not None for r in group)
            }
            candidates.append(
                dict(
                    graph=graph,
                    variant=variant,
                    budget=budget,
                    lr=lr,
                    mean_acc=float(acc),
                    **gaps,
                    score=float(acc - (np.mean(list(gaps.values())) if gaps else 0.0)),
                )
            )
        for c in candidates:
            costs = [m for m in ("dp", "eo", "eod", "retention") if m in c]
            c["nondominated"] = not any(
                d["mean_acc"] >= c["mean_acc"]
                and all(d[m] <= c[m] for m in costs)
                and (d["mean_acc"] > c["mean_acc"] or any(d[m] < c[m] for m in costs))
                for d in candidates
            )
        if candidates:
            chosen = max(
                candidates, key=lambda c: (c["score"], c["mean_acc"], -c["lr"])
            )
            selected.extend(alternatives[chosen["lr"]])
        frontier.extend(candidates)
    return selected, frontier


def score_locked(row):
    path = Path(row["path"])
    source = path / "sparse_best.pt"
    if hash_file(source) != row["checkpoint_sha256"]:
        raise ValueError("selected checkpoint changed after the selection lock")
    cfg = resolve({"config": path / "config.json"})
    cache = json.loads((path / "manifest.json").read_text()).get("dataset_cache")
    if cache:
        from .storage import load_staged

        graph = load_staged(cache)
    else:
        graph = load_graph(cfg)
    saved = torch.load(source, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    if (
        input_fingerprint(graph) != identity["inputs"]
        or fingerprint(
            graph.group,
            graph.train,
            graph.val,
            graph.test,
            graph.y[graph.train],
            graph.y[graph.val],
        )
        != identity["supervision"]
    ):
        raise ValueError(
            "graph, splits or training/validation labels changed after the lock"
        )
    logits = saved["logits"]
    group_ids = graph.group[graph.group >= 0].unique()
    evaluator = SplitMetrics(
        graph.y, graph.group, graph.test, logits.shape[1], group_ids, cfg.min_support
    )
    return evaluator.evaluate(logits, hard=True, detailed=True)


def hash_file(path):
    with path.open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else _digest(f)
        )


def _digest(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(2**20), b""):
        h.update(block)
    return h.hexdigest()


def timing(path):
    manifest = json.loads((path / "manifest.json").read_text())
    return {
        k: manifest.get(k)
        for k in (
            "fit_and_audit_seconds",
            "wall_seconds",
            "peak_cuda_allocated_bytes",
            "device",
        )
    }


MEASURES = (
    "acc",
    "worst_acc",
    "macro_f1",
    "roc_auc",
    "dp",
    "eo",
    "eod",
    "cegap",
    "retention",
    "cut",
    "edge",
    "node",
    "degree",
    "cluster",
    "edge_balance",
    "fit_and_audit_seconds",
    "peak_cuda_allocated_bytes",
)


def paired_summary(rows):
    summaries, differences = [], []
    by_cell = defaultdict(list)
    for row in rows:
        cell = (
            row["graph"],
            row["task"],
            row.get("phase", "graph"),
            row.get("budget"),
            row.get("parts"),
        )
        by_cell[cell].append(row)
    for (graph, task, phase, budget, parts), records in by_cell.items():
        base = "ce" if task == "sparse" else "direct"
        references = {r["seed"]: r for r in records if r["variant"] == base}
        for variant in sorted({r["variant"] for r in records}):
            paired = [r for r in records if r["variant"] == variant]
            keys = {
                "graph": graph,
                "task": task,
                "phase": phase,
                "budget": budget,
                "parts": parts,
                "variant": variant,
            }
            for metric in MEASURES:
                values = [r[metric] for r in paired if r.get(metric) is not None]
                if not values:
                    continue
                q25, median, q75 = np.percentile(values, [25, 50, 75])
                summaries.append(
                    keys
                    | {
                        "metric": metric,
                        "n": len(values),
                        "median": median,
                        "q25": q25,
                        "q75": q75,
                    }
                )
                if variant != base:
                    for r in paired:
                        ref = references.get(r["seed"])
                        if (
                            ref is not None
                            and ref.get(metric) is not None
                            and r.get(metric) is not None
                        ):
                            differences.append(
                                keys
                                | {
                                    "seed": r["seed"],
                                    "reference": base,
                                    "metric": metric,
                                    "difference": r[metric] - ref[metric],
                                }
                            )
    return summaries, differences


def pilot(args):
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    plan = list(cases(args))
    if len({name for name, _, _ in plan}) != len(plan):
        raise ValueError("duplicate requested experimental cells")
    write_json(
        out / "plan.json",
        {
            "runs": [{"name": name, "variant": v, **c} for name, v, c in plan],
            "selection": "Per graph, variant and budget, choose LR across matched seeds by validation accuracy minus the mean of supported DP, EO, EOdds and retention gaps. Tie: higher accuracy, then smaller LR.",
            "fresh_classifier": "Each selected graph gets a new CE-only GCN at paired seed + 1000003 and the first declared LR; validation selects epochs.",
            "partition": "Structural objectives use the whole input graph. No predictive test split applies.",
        },
    )
    if args.plan_only:
        return
    fits, rows, skips = [], [], []
    for name, variant, fields in plan:
        reason = unavailable(fields["method"])
        if reason:
            skips.append({"run": name, "reason": reason})
            continue
        cfg = resolve(fields | {"out": str(out / name)})
        result = execute(cfg)
        meta = {
            "path": result["run_dir"],
            "graph": cfg.graph,
            "variant": variant,
            "seed": cfg.seed,
            "method": cfg.method,
            "task": cfg.task,
            "lr": cfg.lr,
            "status": result.get("status", "completed"),
        }
        meta.update(timing(Path(cfg.out)))
        if cfg.task == "partition":
            rows.append(
                meta
                | {"parts": cfg.parts, "split": "graph"}
                | scalar(result["metrics"])
            )
        else:
            if "test" in result["split_metrics"]:
                raise RuntimeError("test was exposed before selection lock")
            val = scalar(result["split_metrics"]["validation"]) | {
                "retention": result["retention_audit"]["gap"]
            }
            fits.append(
                meta
                | {
                    "budget": cfg.budget,
                    "phase": "joint",
                    "validation": val,
                    "edges": result["metrics"]["kept"],
                }
            )
    selected, candidates = select_sparse(fits)
    write_json(out / "validation_runs.json", fits)
    write_csv(out / "validation_frontier.csv", candidates)
    if args.fresh_classifier:
        fresh = []
        for row in selected:
            orig = Path(row["path"])
            target = out / (orig.name + "-fresh")
            fields = dict(
                task="sparse",
                method="frozen",
                frozen_from=str(orig / "sparse_best.pt"),
                edges=row["edges"],
                graph=row["graph"],
                seed=row["seed"] + 1000003,
                lr=args.lrs[0],
                epochs=args.epochs,
                hidden=args.hidden,
                threads=args.threads,
                chunk_size=args.chunk_size,
                trace="off",
                defer_test=True,
                device=args.device,
                out=str(target),
                **CE_ONLY,
            )
            result = execute(resolve(fields))
            target = Path(result["run_dir"])
            if "test" in result["split_metrics"]:
                raise RuntimeError(
                    "fresh-classifier refit exposed the test split before locking"
                )
            fresh.append(
                row
                | timing(target)
                | {
                    "path": str(target),
                    "lr": args.lrs[0],
                    "phase": "fresh_ce",
                    "classifier_seed": fields["seed"],
                    "validation": scalar(result["split_metrics"]["validation"])
                    | {"retention": result["retention_audit"]["gap"]},
                }
            )
        selected += fresh
    locks = [
        row | {"checkpoint_sha256": hash_file(Path(row["path"]) / "sparse_best.pt")}
        for row in selected
    ]
    write_json(out / "selection_lock.json", locks)
    write_json(out / "skipped.json", skips)
    # Only after the entire sweep and all refits have been locked, read held-out labels.
    details = {}
    for row in json.loads((out / "selection_lock.json").read_text()):
        report = score_locked(row)
        meta = {
            k: v for k, v in row.items() if k not in ("checkpoint_sha256", "validation")
        }
        rows.append(
            meta
            | {"split": "test", "retention": row["validation"]["retention"]}
            | scalar(report)
        )
        details[Path(row["path"]).name] = report
    write_json(out / "test_reports.json", details)
    write_csv(out / "results.csv", rows)
    summaries, differences = paired_summary(rows)
    write_csv(out / "summary.csv", summaries)
    write_csv(out / "paired_differences.csv", differences)


def arguments(p):
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suite", choices=["smoke", "controls"], default="smoke")
    p.add_argument(
        "--tasks",
        nargs="+",
        choices=["sparse", "partition"],
        default=["sparse", "partition"],
    )
    p.add_argument("--graphs", nargs="+", default=["blocks"])
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 13])
    p.add_argument("--budgets", type=float, nargs="+", default=[0.5])
    p.add_argument("--parts", type=int, nargs="+", default=[3])
    p.add_argument("--lrs", type=float, nargs="+", default=[0.01])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--teacher-steps", type=int, default=8)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--chunk-size", type=int, default=32768)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--accuracy-floor", type=float)
    p.add_argument(
        "--fresh-classifier", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--plan-only", action="store_true")
    return p


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    pilot(arguments(p).parse_args())


if __name__ == "__main__":
    main()
