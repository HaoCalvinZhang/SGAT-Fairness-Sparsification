"""Exact-size CPU comparators. METIS is the native solver when explicitly selected."""

import re
import shutil
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np

from .partition_audit import constraint_rank, hard_audit


def balanced(ref, cap, rng, stratified):
    k = len(cap)
    order = rng.permutation(ref.n)
    if stratified:
        order = order[np.argsort(ref.group[order], kind="stable")]
    owner = np.empty(ref.n, dtype=np.int64)
    owner[order] = np.arange(ref.n) % k
    return owner


def streaming(ref, cap, rng, method, passes=1):
    n, k = ref.n, len(cap)
    owner = np.full(n, -1, dtype=np.int64)
    group = (
        np.unique(ref.group, return_inverse=True)[1]
        if method == "stratified_ldg"
        else np.zeros(n, dtype=np.int64)
    )
    # Generate feasible group-by-block quotas by cycling across stratum boundaries.
    quota = np.zeros((int(group.max()) + 1, k), dtype=np.int64)
    np.add.at(quota, (np.sort(group), np.arange(n) % k), 1)
    tie = rng.permutation(k)
    alpha = len(ref.edges[0]) * k**0.5 / n**1.5
    for _ in range(passes):
        loads = np.zeros_like(quota)
        for v in rng.permutation(n):
            ngh = ref.csr.indices[ref.csr.indptr[v] : ref.csr.indptr[v + 1]]
            ids = owner[ngh]
            affinity = np.bincount(ids[ids >= 0], minlength=k)
            load, target = loads[group[v]], quota[group[v]]
            fraction = load / np.maximum(target, 1)
            gain = (
                affinity - 1.5 * alpha * np.sqrt(load)
                if method == "fennel"
                else affinity * (1 - fraction)
            )
            gain[load >= target] = -np.inf
            winners = gain == gain.max()
            lowest = np.min(fraction[winners])
            dest = tie[np.flatnonzero((winners & (fraction == lowest))[tie])[0]]
            owner[v] = dest
            load[dest] += 1
    return owner


def region_grow(ref, cap, rng):
    """Fill each part by BFS; restart from next shuffled seed on disconnected input."""
    owner = np.full(ref.n, -1, dtype=np.int64)
    starts = iter(rng.permutation(ref.n))
    enqueued = np.zeros(ref.n, dtype=np.int64)
    for part, size in enumerate(cap):
        queue = deque()
        for _ in range(size):
            if not queue:
                queue.append(next(v for v in starts if owner[v] < 0))
            v = queue.popleft()
            owner[v] = part
            neighbors = ref.csr.indices[ref.csr.indptr[v] : ref.csr.indptr[v + 1]]
            new = neighbors[(owner[neighbors] < 0) & (enqueued[neighbors] != part + 1)]
            enqueued[new] = part + 1
            queue.extend(new.tolist())
    return owner


def repair(ref, owner, cap):
    owner = owner.copy()
    k = len(cap)
    sizes = np.bincount(owner, minlength=k)
    # Assign larger targets to the native larger parts by relabeling.
    rank = np.argsort(-sizes, kind="stable")
    mapping = np.empty(k, dtype=np.int64)
    mapping[rank] = np.arange(k)
    owner = mapping[owner]
    sizes = sizes[rank]
    moves = 0
    while np.any(sizes > cap):
        deficient = np.flatnonzero(sizes < cap)
        best = None
        for v in np.flatnonzero(sizes[owner] > cap[owner]):
            src = owner[v]
            neighbors = ref.csr.indices[ref.csr.indptr[v] : ref.csr.indptr[v + 1]]
            hist = np.bincount(owner[neighbors], minlength=k)
            dest = deficient[np.argmax(hist[deficient])]
            key = (int(hist[src] - hist[dest]), int(v), int(dest))
            if best is None or key < best:
                best = key
        _, v, dest = best
        sizes[owner[v]] -= 1
        sizes[dest] += 1
        owner[v] = dest
        moves += 1
    return owner, moves


def metis(ref, cap, cfg):
    binary = shutil.which("gpmetis")
    if binary is None:
        raise RuntimeError("native METIS unavailable: install METIS 5 gpmetis on PATH")
    k = len(cap)
    multi = cfg.method == "metis_multi"
    recursive = cfg.method == "metis_rb"
    if max(ref.n, 2 * len(ref.edges[0])) > np.iinfo(np.int32).max:
        raise ValueError(
            "this gpmetis adapter restricts graphs to 32-bit METIS indices"
        )
    with tempfile.TemporaryDirectory(prefix="fairsparsepart-metis-") as tmp:
        graph = Path(tmp) / "input.graph"
        columns = np.unique(ref.group) if multi else []
        with graph.open("w") as file:
            fmt = f" 010 {1 + len(columns)}" if multi else ""
            print(f"{ref.n} {len(ref.edges[0])}{fmt}", file=file)
            for v in range(ref.n):
                weights = (
                    ["1", *map(str, (columns == ref.group[v]).astype(int))]
                    if multi
                    else []
                )
                row = ref.csr.indices[ref.csr.indptr[v] : ref.csr.indptr[v + 1]] + 1
                print(" ".join(weights + list(map(str, row))), file=file)
        args = [
            binary,
            "-ptype=" + ("rb" if recursive else "kway"),
            "-objtype=cut",
            "-ncuts=1",
            "-niter=10",
            "-ufactor=30",
            f"-seed={cfg.seed}",
            str(graph),
            str(k),
        ]
        start = perf_counter()
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            check=False,
            timeout=getattr(cfg, "solver_timeout", 300),
        )
        elapsed = perf_counter() - start
        labels_file = Path(str(graph) + ".part." + str(k))
        if proc.returncode or not labels_file.is_file():
            raise RuntimeError("gpmetis failed: " + (proc.stderr + proc.stdout)[-1500:])
        native = np.loadtxt(labels_file, dtype=np.int64, ndmin=1)
    if native.shape != (ref.n,) or np.any(native < 0) or np.any(native >= k):
        raise RuntimeError("gpmetis returned invalid owners")
    sizes = np.bincount(native, minlength=k)
    cut = int((native[ref.edges[0]] != native[ref.edges[1]]).sum())
    label = re.search(r"Edgecut:\s*(\d+)", proc.stdout)
    if label and cut != int(label.group(1)):
        raise RuntimeError("METIS native edge cut does not match canonical audit")
    np.save(Path(cfg.out) / "native_owners.npy", native, allow_pickle=False)
    repaired, moves = repair(ref, native, cap)
    native_metrics = (
        hard_audit(ref, native, k, cfg)
        if np.all(sizes)
        else {"status": "empty_native_part", "cut_count": cut}
    )
    version = re.search(r"METIS\s+([0-9][^,\s]*)", proc.stdout)
    return repaired, {
        "backend": "gpmetis",
        "version": version.group(1) if version else "unreported",
        "native_sizes": sizes.tolist(),
        "native_cut": cut,
        "native_metrics": native_metrics,
        "native_owners_file": "native_owners.npy",
        "native_capacity_violations": (sizes - cap).tolist(),
        "repair_moves": moves,
        "solve_seconds": elapsed,
        "options": args[1:-2],
        "constraints": (["size"] + ["group=" + str(g) for g in columns])
        if multi
        else ["size"],
    }


def teacher(ref, cap, cfg, steps, *, classical=False):
    """Choose the best of independent seeded candidates and improve by strict swaps."""
    k = len(cap)
    start = perf_counter()
    seeds, initial = [], []
    best = None
    for i in range(getattr(cfg, "teacher_seeds", 2)):
        seed = int(cfg.seed) + 4903 + i
        rng = np.random.default_rng(seed)
        owner = (
            balanced(ref, cap, rng, True)
            if classical
            else streaming(ref, cap, rng, "ldg")
        )
        quality = constraint_rank(hard_audit(ref, owner, k, cfg, details=False))
        initial.append(quality[1])
        seeds.append(seed)
        if best is None or quality < best[0]:
            best = (quality, owner)
    value, owner = best
    rng = np.random.default_rng(int(cfg.seed) + 15313)
    accepted = 0
    for _ in range(steps):
        a, b = rng.choice(ref.n, size=2, replace=False)
        if owner[a] == owner[b]:
            continue
        owner[a], owner[b] = owner[b], owner[a]
        candidate = constraint_rank(hard_audit(ref, owner, k, cfg, details=False))
        if candidate < value:
            value = candidate
            accepted += 1
        else:
            owner[a], owner[b] = owner[b], owner[a]
    return owner, {
        "initial_scores": initial,
        "initial_seeds": seeds,
        "initial_method": "stratified" if classical else "ldg",
        "objective": value[1],
        "constraint_violation": value[0],
        "attempted": int(steps),
        "accepted": accepted,
        "seconds": perf_counter() - start,
    }
