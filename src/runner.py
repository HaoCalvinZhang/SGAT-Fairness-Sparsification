"""One experiment runner for the command line and the live browser lab."""

import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

from .config import CORA_GRAPHS, WEIGHTS, replay_epoch
from .data import BUILTINS, ROOT, digest, fixtures, load_graph
from .sparse import edge_budget
from .storage import choose_run_path, register_run, stage_graph


def jsonable(value):
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(jsonable(data), allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def browser_config(cfg, g):
    c = dict(
        task=cfg.task,
        graph=cfg.graph,
        method=cfg.method,
        seed=cfg.seed,
        epochs=cfg.epochs,
        log_every=cfg.log_every,
        frame_every=cfg.frame_every,
        lr=cfg.lr,
        temperature=cfg.temperature,
        device=cfg.device,
        weights={k: getattr(cfg, "w_" + k) for k in WEIGHTS[cfg.task]},
    )
    if cfg.task == "sparse":
        c.update(B=edge_budget(cfg, g.m), kNN=cfg.knn_k)
        c.update(
            backbone=cfg.backbone, dropout=cfg.dropout, weight_decay=cfg.weight_decay
        )
        if cfg.backbone == "tuned_gcn":
            c.update(gnn_hidden=cfg.gnn_hidden, gnn_layers=cfg.gnn_layers)
        if cfg.method == "learned":
            # Older resumed checkpoints can retain their original gate policy.
            key = "requested_sparse_policy" if cfg.resume else "sparse_policy"
            c[key] = cfg.sparse_policy
    else:
        c.update(
            K=cfg.parts,
            gamma=cfg.gamma,
            teacher_steps=cfg.teacher_steps,
            mixing_target=cfg.mixing_target,
            mixing_metric=cfg.mixing_metric,
            mixing_attribute=cfg.mixing_attribute,
            min_part_mixing=cfg.min_part_mixing,
        )
    return c


def view_graph(cfg, g):
    if cfg.graph in BUILTINS and cfg.nodes is None:
        d = fixtures()[cfg.graph]
        xy, idx = d["xy"], d["ids"]
    else:
        idx = np.arange(min(175, g.n)).tolist()
        angles = np.arange(len(idx)) * 2 * np.pi / max(len(idx), 1)
        xy = np.stack(
            (0.5 + 0.46 * np.cos(angles), 0.5 + 0.46 * np.sin(angles)), axis=1
        ).tolist()
    return dict(
        name=cfg.graph,
        id=cfg.graph,
        n=g.n,
        m=g.m,
        edges=g.edges.T.tolist(),
        ids=idx,
        xy=xy,
        group=g.group.tolist(),
        desc=g.description,
        hash=g.audit["hashes"]["edges"],
    )


def plan(cfg, g, device):
    if cfg.task == "partition" and not 2 <= cfg.parts <= g.n:
        raise ValueError("parts must be in [2,n]")
    shape = (
        {"edges": edge_budget(cfg, g.m)}
        if cfg.task == "sparse"
        else {
            "capacities": [
                g.n // cfg.parts + (j < g.n % cfg.parts) for j in range(cfg.parts)
            ]
        }
    )
    # Working-set planning proxy; solver-specific sort/motif and allocator costs vary.
    neural = cfg.task == "sparse" or cfg.method in (
        "learned",
        "teacher_only",
        "gap_style",
    )
    block = min(cfg.chunk_size, g.m)
    estimate = (
        4 * g.x.numel()
        + 128 * g.m
        + 96 * g.n
        + (48 * g.n * cfg.hidden + 48 * block * cfg.hidden if neural else 0)
    )
    if cfg.task == "partition" and neural:
        estimate += 48 * g.n * cfg.parts + 24 * block * cfg.parts
    if cfg.task == "sparse" and g.y is not None:
        classes = int(g.y[g.train].max()) + 1 if bool(g.train.any()) else 0
        estimate += 32 * g.n * classes
        if cfg.backbone == "tuned_gcn":
            width, layers = cfg.gnn_hidden, cfg.gnn_layers
            # Parameters, gradients, Adam moments and full-batch layer activations.
            estimate += 16 * (
                g.x.shape[1] * width + (layers - 1) * width**2 + width * classes
            )
            estimate += 20 * g.n * width * layers + 24 * block * width
        elif cfg.w_acc > 0:
            # Double-precision readout fit and its temporary hidden-feature rows.
            estimate += 8 * (2 * cfg.hidden**2 + min(g.n, cfg.chunk_size) * cfg.hidden)
        if cfg.method == "learned" and cfg.sparse_policy == "task_guided":
            # The task prior and moving-average edge utility persist during fitting.
            estimate += 8 * g.m
    if cfg.trace == "full" and (
        g.n > 3000
        or g.m > 12000
        or cfg.epochs > 500
        or cfg.graph not in (*BUILTINS, *CORA_GRAPHS)
    ):
        raise ValueError(
            "full traces are limited to public demo graphs ≤3000 nodes, ≤12000 edges and ≤500 epochs; use summary"
        )
    return dict(
        **shape,
        n=g.n,
        m=g.m,
        device=str(device),
        estimated_working_gib=estimate / 2**30,
        scope="in-memory estimate before fitting; graph I/O, motifs, solver workspace and allocator overhead vary",
    )


def execute(cfg, sink=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    requested = cfg.device
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable in this process")
    dev = torch.device(
        "cuda:0"
        if requested == "cuda" or (requested == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    available = min(
        len(os.sched_getaffinity(0)), int(os.environ.get("SLURM_CPUS_PER_TASK", 32)), 32
    )
    threads = min(cfg.threads or available, available)
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    g = load_graph(cfg)
    sizing = plan(cfg, g, dev)
    limit = cfg.memory_limit_gib
    if dev.type == "cuda":
        free, total = torch.cuda.mem_get_info(dev)
        limit = min(limit or float("inf"), 0.82 * free / 2**30)
    if cfg.dry_run:
        return sizing
    if limit is not None and sizing["estimated_working_gib"] > limit:
        raise ValueError(
            f"estimated {sizing['estimated_working_gib']:.2f} GiB exceeds {limit:.2f} GiB allowance; reduce chunk width, hidden width or graph size"
        )
    run_id = uuid.uuid4().hex
    requested_out = str(cfg.out) if cfg.out is not None else None
    out = choose_run_path(cfg, g, run_id)
    dataset_cache = stage_graph(cfg, g)
    out.mkdir(parents=True, exist_ok=False)
    cfg.out = out
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    manifest = dict(
        schema_version=1,
        run_id=run_id,
        status="running",
        host=socket.gethostname(),
        torch=str(torch.__version__),
        python=sys.version.split()[0],
        cuda=torch.version.cuda,
        device=str(dev),
        threads=threads,
        gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        gpu_uuid=str(torch.cuda.get_device_properties(dev).uuid)
        if dev.type == "cuda"
        else None,
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        slurm_step=os.environ.get("SLURM_STEP_ID"),
        plan=sizing,
        graph=g.audit,
        group_definition=g.description,
        git_commit=git.stdout.strip(),
        dtype="float32",
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        data_seconds=time.perf_counter() - t0,
    )
    source_hash = hashlib.sha256()
    for path in sorted((ROOT / "src").glob("*.py")):
        source_hash.update(path.read_bytes())
    manifest["implementation_sha256"] = source_hash.hexdigest()
    manifest.update(
        dataset_cache=dataset_cache, requested_out=requested_out, run_dir=str(out)
    )
    write_json(out / "config.json", vars(cfg))
    write_json(out / "manifest.json", manifest)
    start = time.perf_counter()
    seq = 0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    with (
        (out / "events.ndjson").open("w", buffering=1) as events,
        (out / "metrics.csv").open("w", newline="") as table,
    ):
        writer = csv.writer(table)
        writer.writerow(["epoch", "phase", "metric", "value"])

        def send(obj):
            nonlocal seq
            obj = jsonable(dict(**obj, seq=seq, run_id=run_id))
            seq += 1
            events.write(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
            if sink:
                sink(obj)

        def frame(epoch, metrics, decision=None, *, done=False, status=None):
            if not done and (cfg.trace == "off" or epoch % cfg.log_every):
                return
            phase = (
                (
                    "test"
                    if cfg.task == "sparse"
                    and not cfg.defer_test
                    and status == "completed"
                    else "final"
                )
                if done
                else ("validation" if cfg.task == "sparse" else "fit")
            )
            if done and cfg.defer_test and cfg.task == "sparse":
                phase = "validation_locked"
            flat = jsonable(metrics)
            if cfg.trace == "full" and "edge_counts" in flat:
                flat["counts"] = flat[
                    "edge_counts"
                ]  # Compatibility with the supplied offline lab.
            for k, v in flat.items():
                if isinstance(v, (int, float)) or v is None:
                    writer.writerow([epoch, phase, k, v])
            if cfg.trace == "full" and not done and not replay_epoch(cfg, epoch):
                return
            message = dict(
                kind="frame",
                epoch=epoch,
                phase=phase,
                done=done,
                metrics=flat,
                compute_s=time.perf_counter() - start,
            )
            if cfg.trace == "full" and decision is not None:
                if cfg.task == "sparse":
                    mask = np.zeros(g.m, dtype=np.uint8)
                    mask[np.asarray(decision, dtype=np.int64)] = 1
                    message.update(mask=mask.tolist(), part=None)
                else:
                    owner = np.asarray(decision)
                    u, v = g.edges.numpy()
                    message.update(
                        part=owner.tolist(),
                        mask=(owner[u] == owner[v]).astype(np.uint8).tolist(),
                    )
            if done:
                message["status"] = status
            send(message)

        try:
            header = dict(
                kind="start",
                schema=1,
                source="PyTorch FairSparsePart",
                device=str(dev),
                cfg=browser_config(cfg, g),
                graph_hash=g.audit["hashes"]["edges"],
            )
            if cfg.trace == "full":
                header["graph"] = view_graph(cfg, g)
            send(header)
            if cfg.task == "partition":
                from .partition import run
            else:
                from .sparse import run
            result = run(g, cfg, dev, frame)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                manifest["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(
                    dev
                )
                manifest["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(
                    dev
                )
            manifest["fit_and_audit_seconds"] = time.perf_counter() - start
            key = "owners" if cfg.task == "partition" else "selected"
            hard = np.asarray(result[key], dtype=np.int64)
            np.save(out / (key + ".npy"), hard, allow_pickle=False)
            np.save(out / "node_ids.npy", g.ids, allow_pickle=False)
            np.save(out / "canonical_edges.npy", g.edges.numpy(), allow_pickle=False)
            result["decision_sha256"] = digest(hard)
            if (
                cfg.task == "sparse"
                and len(hard) > 12000
                or cfg.task == "partition"
                and len(hard) > 3000
            ):
                result.pop(key)
                result[key + "_file"] = key + ".npy"
            status = result.get("status", "completed")
            epoch = int(
                result.get(
                    "selection_epoch",
                    result.get(
                        "best_epoch", result.get("backend", {}).get("best_epoch", 0)
                    ),
                )
                or 0
            )
            frame(epoch, result["metrics"], hard, done=True, status=status)
            result["run_dir"] = str(out)
            write_json(out / "result.json", result)
            manifest["status"] = status
            return result
        except BaseException as ex:
            stopped = isinstance(
                ex, (KeyboardInterrupt, BrokenPipeError, ConnectionResetError)
            )
            manifest.update(status="stopped" if stopped else "failed", error=str(ex))
            events.write(
                json.dumps(
                    dict(
                        kind="error",
                        status=manifest["status"],
                        message=str(ex),
                        seq=seq,
                        run_id=run_id,
                    )
                )
                + "\n"
            )
            raise
        finally:
            events.flush()
            with (out / "events.ndjson").open("rb") as event_file:
                event_hash = hashlib.sha256()
                for block in iter(lambda: event_file.read(1 << 20), b""):
                    event_hash.update(block)
                manifest["events_sha256"] = event_hash.hexdigest()
            manifest["wall_seconds"] = time.perf_counter() - t0
            write_json(out / "manifest.json", manifest)
            register_run(out)
