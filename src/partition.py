"""Balanced induced graph partitioning entry point shared by the CLI and lab."""

import copy
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .partition_audit import Reference, capacities, constraint_rank, hard_audit
from .partition_baselines import balanced, metis, region_grow, streaming, teacher
from .partition_model import (
    Assignment,
    InducedObjective,
    gap_loss,
    round_capacity,
    sinkhorn,
)

ALIASES = {"random_balanced": "random", "stratified_random": "stratified"}
METHODS = (
    "multilevel",
    "frozen_transfer",
    "learned",
    "teacher_only",
    "teacher",
    "fair_swap",
    "gap_style",
    "random",
    "stratified",
    "cut",
    "ldg",
    "stratified_ldg",
    "fennel",
    "metis",
    "metis_rb",
    "metis_multi",
)
NEURAL = {"learned", "teacher_only", "gap_style"}


@contextmanager
def deterministic_partition(device, method):
    """CUDA floating-point reductions can otherwise change tied assignment order."""
    if torch.device(device).type != "cuda" or method not in NEURAL | {
        "frozen_transfer",
        "multilevel",
    }:
        yield
        return
    # cuBLAS reads this when first creating its per-device handle. Runner setup
    # also sets it before the first CUDA operation in the process.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def _signature(g, cfg, ref=None):
    stable = (
        "method",
        "parts",
        "seed",
        "hidden",
        "lr",
        "temperature",
        "teacher_steps",
        "teacher_weight",
        "teacher_seeds",
        "affinity",
        "cluster_mode",
        "gamma",
        "w_node",
        "w_edge",
        "w_degree",
        "w_cluster",
        "w_retention",
        "w_cut",
        "w_edge_balance",
        "sinkhorn_iters",
        "chunk_size",
    )
    signature = hashlib.sha256(
        repr([(key, getattr(cfg, key, None)) for key in stable]).encode()
    )
    for key in ("max_cut", "min_group_retention", "selection_graph_hash"):
        if getattr(cfg, key, None) is not None:
            signature.update(repr((key, getattr(cfg, key))).encode())
    if getattr(cfg, "mixing_target", "off") != "off":
        mixing = ref.mixing if ref is not None else Reference.build(g, cfg).mixing
        signature.update(
            repr(
                (
                    mixing.target,
                    mixing.metric,
                    mixing.attribute,
                    getattr(cfg, "w_mixing", 1.0),
                    getattr(cfg, "min_part_mixing", None),
                )
            ).encode()
        )
        for values in (mixing.edges, mixing.equal, mixing.mapping):
            if values is not None:
                signature.update(
                    memoryview(np.ascontiguousarray(values).reshape(-1)).cast("B")
                )
    for value in (g.edges, g.x, g.group, getattr(g, "multiplicity", None)):
        if value is None:
            continue
        array = value.detach().cpu().contiguous().numpy()
        signature.update(str((array.shape, array.dtype)).encode())
        if array.size:
            signature.update(memoryview(array).cast("B"))
    return signature.hexdigest()


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def _float(x):
    return float(x.detach().cpu()) if x is not None else None


def _guard(g, cfg, device):
    if cfg.method not in NEURAL | {"frozen_transfer"}:
        return
    n, m, k, h = g.n, g.m, cfg.parts, cfg.hidden
    # Include preference order, one-hot, Sinkhorn backward, scorer/node activations,
    # contrast/sort workspaces and resident canonical graph. Local edge terms are blocked.
    need = (
        g.x.numel() * g.x.element_size()
        + n * k * (72 + 12 * cfg.sinkhorn_iters)
        + 96 * n * h
        + 128 * m
        + min(m, cfg.chunk_size) * (80 * h + 48 * k)
        + 192 * n
    )
    if device.type == "cuda":
        free = torch.cuda.mem_get_info(device)[0]
    else:
        free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    ceiling = 0.75 * free
    if getattr(cfg, "memory_limit_gib", None) is not None:
        ceiling = min(ceiling, cfg.memory_limit_gib * 2**30)
    if need > ceiling:
        raise ValueError(
            f"full-batch partition estimate {need / 2**30:.2f} GiB exceeds headroom "
            f"{ceiling / 2**30:.2f} GiB; reduce hidden width, chunk size or K, "
            "or use a multilevel or streaming partitioner"
        )
    return int(need)


def _train(g, ref, cap_cpu, cfg, device, emit, selection_audit=None):
    k = cfg.parts
    cap = torch.as_tensor(cap_cpu, device=device)
    edges = g.edges.to(device)
    x = g.x.to(device, dtype=torch.float32)
    obj = InducedObjective(ref, g.group.to(device), edges, cap, cfg)
    model = Assignment(x.size(1), cfg.hidden, k).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    teacher_info = None
    target = None
    if cfg.teacher_steps or cfg.method == "teacher_only":
        if cfg.method == "gap_style" or cfg.affinity != "learned":
            raise ValueError(
                "teacher supervision requires a learned edge affinity and fairness assignment head"
            )
        if not g.m or cfg.teacher_weight <= 0:
            raise ValueError(
                "teacher BCE requires original edges and a positive teacher weight"
            )
        owner, teacher_info = teacher(ref, cap_cpu, cfg, cfg.teacher_steps)
        u, v = ref.edges
        target = torch.as_tensor(owner[u] == owner[v], device=device, dtype=torch.float)
        teacher_info["positive_rate"] = _float(target.mean())
        np.save(Path(cfg.out) / "teacher_owners.npy", owner, allow_pickle=False)
    if (
        cfg.method != "teacher_only"
        and cfg.method != "gap_style"
        and not (ref.mixing is not None and getattr(cfg, "w_mixing", 1.0))
        and not any(
            getattr(cfg, "w_" + key, 0.0)
            for key in (
                "node",
                "edge",
                "degree",
                "cluster",
                "cut",
                "retention",
                "edge_balance",
            )
        )
    ):
        raise ValueError("enable at least one direct partition objective")
    seed = int(cfg.seed)
    perm_rng = torch.Generator(device=device).manual_seed(seed + 631)
    perm = (
        torch.randperm(g.m, generator=perm_rng, device=device)
        if cfg.affinity == "shuffled"
        else None
    )
    start_epoch = 0
    best = float("inf")
    best_epoch = 0
    best_owner = None
    best_violation = best_noisy_violation = float("inf")
    best_noisy = float("inf")
    noisy_owner = None
    state = None
    multiplicity = getattr(g, "multiplicity", None)
    if multiplicity is not None:
        multiplicity = multiplicity.to(device)
    signature = _signature(g, cfg, ref)
    if cfg.resume:
        path = (
            Path(cfg.out) / "checkpoint.pt" if cfg.resume is True else Path(cfg.resume)
        )
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if signature != saved["signature"]:
            raise ValueError("checkpoint graph or partition settings differ")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        best, start_epoch, best_epoch = (
            saved["best"],
            saved["epoch"],
            saved["best_epoch"],
        )
        best_owner = saved.get("best_owner")
        best_violation = saved.get("best_violation", 0.0)
        best_noisy_violation = saved.get("best_noisy_violation", 0.0)
        state, best_noisy, noisy_owner = (
            saved["best_model"],
            saved["best_noisy_score"],
            saved["best_noisy_owner"],
        )
        if start_epoch > cfg.epochs:
            raise ValueError("epochs must be at least the saved epoch")
        if start_epoch == cfg.epochs:
            _save(Path(cfg.out) / "checkpoint.pt", saved)

    def project(logits):
        args = (logits, cap, cfg.temperature, cfg.sinkhorn_iters)
        if torch.is_grad_enabled() and logits.numel() > 1000000:
            return checkpoint(sinkhorn, *args, use_reentrant=False)
        return sinkhorn(*args)

    def predict():
        return model(
            x, obj.structure, edges, cfg.chunk_size, cfg.affinity, perm, multiplicity
        )

    def rank_hard(owner):
        # An integer owner audit uses no K-wide edge tensors or surrogate terms.
        owner = owner.cpu().numpy()
        return (
            selection_audit(owner)
            if selection_audit
            else hard_audit(ref, owner, k, cfg, details=False)
        )

    for epoch in range(start_epoch + 1, cfg.epochs + 1):
        opt.zero_grad(set_to_none=True)
        logits, edge_logits = predict()
        rng = torch.Generator(device=device).manual_seed(seed + 7919 * epoch)
        q = project(
            logits + 0.03 * torch.randn(logits.shape, generator=rng, device=device)
        )
        owners = round_capacity(q.detach(), cap)
        p = F.one_hot(owners, k).to(q.dtype) + (q - q.detach())
        if cfg.method == "gap_style":
            loss = gap_loss(logits, obj)
        elif cfg.method == "teacher_only":
            mask, _ = obj.memberships(q)
            loss = F.binary_cross_entropy(mask.clamp(1e-6, 1 - 1e-6), target)
        else:
            loss, _ = obj(p, mixing_soft=q)
        if target is not None:
            loss = loss + cfg.teacher_weight * F.binary_cross_entropy_with_logits(
                edge_logits, target
            )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite partition loss")
        loss.backward()
        grad = [
            p.grad.detach().square().sum()
            for p in model.scorer.parameters()
            if p.grad is not None
        ]
        grad_norm = _float(torch.stack(grad).sum().sqrt()) if grad else 0.0
        if not np.isfinite(grad_norm):
            raise ValueError("nonfinite edge scorer gradient")
        opt.step()
        with torch.no_grad():
            noisy_rank = constraint_rank(rank_hard(owners))
            if noisy_rank < (best_noisy_violation, best_noisy):
                best_noisy_violation, best_noisy = noisy_rank
                noisy_owner = owners.detach().cpu().clone()
            eval_q = project(predict()[0])
            det = round_capacity(eval_q, cap)
            audit = rank_hard(det)
            candidate = constraint_rank(audit)
            if candidate < (best_violation, best):
                best_violation, best = candidate
                best_epoch, state = epoch, _cpu_state(model)
                best_owner = det.detach().cpu().clone()
            audit.update(
                training_loss=_float(loss),
                scorer_grad=grad_norm,
                scorer_gradient_status=(
                    "disabled by affinity ablation"
                    if cfg.affinity in ("unit", "node_only")
                    else "zero; inspect constant inputs, symmetric logits or a stationary loss"
                    if grad_norm == 0
                    else "nonzero"
                ),
                soft_row_residual=_float((eval_q.sum(1) - 1).abs().max()),
                soft_col_residual=_float((eval_q.sum(0) - cap).abs().max()),
                split="graph",
            )
        emit(epoch, audit, det.cpu().tolist() if cfg.trace == "full" else None)
        if epoch == cfg.epochs or epoch % getattr(cfg, "checkpoint_every", 10) == 0:
            _save(
                Path(cfg.out) / "checkpoint.pt",
                {
                    "signature": signature,
                    "epoch": epoch,
                    "model": _cpu_state(model),
                    "optimizer": opt.state_dict(),
                    "best_model": state,
                    "best_violation": best_violation,
                    "best_noisy_violation": best_noisy_violation,
                    "best": best,
                    "best_epoch": best_epoch,
                    "best_owner": best_owner,
                    "best_noisy_score": best_noisy,
                    "best_noisy_owner": noisy_owner,
                },
            )
    model.load_state_dict(state)
    model.eval()
    with torch.inference_mode():
        owner = round_capacity(project(predict()[0]), cap).cpu().numpy()
    check = rank_hard(torch.as_tensor(owner))
    if best_owner is not None and not np.array_equal(owner, best_owner.numpy()):
        raise RuntimeError("checkpoint replay disagrees with selected owner vector")
    if abs(check["loss"] - best) > 1e-6:
        raise RuntimeError(
            "deterministic checkpoint audit disagrees with selected score"
        )
    np.save(
        Path(cfg.out) / "best_noisy_owners.npy", noisy_owner.numpy(), allow_pickle=False
    )
    _save(
        Path(cfg.out) / "selected.pt",
        {
            "model": state,
            "epoch": best_epoch,
            "signature": signature,
            "owners": torch.from_numpy(owner),
            "observed_constraint_violation": best_violation,
            "k": k,
            "input_dim": x.size(1),
            "hidden": cfg.hidden,
            "affinity": cfg.affinity,
            "cluster_mode": cfg.cluster_mode,
            "temperature": cfg.temperature,
            "sinkhorn_iters": cfg.sinkhorn_iters,
        },
    )
    return owner, {
        "backend": "pytorch",
        "device": str(device),
        "best_epoch": best_epoch,
        "best_hard_score": best,
        "best_constraint_violation": best_violation,
        "best_noisy_score": best_noisy,
        "teacher": teacher_info,
        "affinity": cfg.affinity,
        "checkpoint": "selected.pt",
        "resume_checkpoint": "checkpoint.pt",
        "deterministic_cuda": bool(
            device.type == "cuda" and torch.are_deterministic_algorithms_enabled()
        ),
        "owner_replay_verified": best_owner is not None,
        "best_noisy_file": "best_noisy_owners.npy",
    }


@torch.inference_mode()
def _frozen(g, ref, cap, cfg, device):
    if not getattr(cfg, "frozen_from", None):
        raise ValueError(
            "frozen_transfer requires --frozen-from FIT_DIRECTORY or a selected.pt"
        )
    path = Path(cfg.frozen_from)
    if path.is_dir():
        path = path / "selected.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["k"] != cfg.parts or saved["input_dim"] != g.x.shape[1]:
        raise ValueError("frozen checkpoint needs matching K and node feature schema")
    if saved.get("cluster_mode", "exact") != cfg.cluster_mode:
        raise ValueError("frozen checkpoint requires the same --cluster-mode")
    cfg.hidden = saved["hidden"]
    _guard(g, cfg, device)
    model = Assignment(saved["input_dim"], saved["hidden"], cfg.parts)
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    cap = torch.as_tensor(cap, device=device)
    edges = g.edges.to(device)
    obj = InducedObjective(ref, g.group.to(device), edges, cap, cfg)
    affinity = saved.get("affinity", "learned")
    rng = torch.Generator(device=device).manual_seed(cfg.seed + 631)
    perm = (
        torch.randperm(g.m, generator=rng, device=device)
        if affinity == "shuffled"
        else None
    )
    logits, _ = model(
        g.x.to(device), obj.structure, edges, cfg.chunk_size, affinity, perm
    )
    q = sinkhorn(
        logits, cap, saved.get("temperature", 1.0), saved.get("sinkhorn_iters", 15)
    )
    owner = round_capacity(q, cap)
    return owner.cpu().numpy(), {
        "backend": "frozen PyTorch inference",
        "device": str(device),
        "source": str(path),
        "source_signature": saved["signature"],
        "source_epoch": saved["epoch"],
        "fit_epochs": 0,
    }


def run(g, cfg, device, emit):
    with deterministic_partition(device, cfg.method):
        return _run(g, cfg, device, emit)


def _run(g, cfg, device, emit):
    """Fit a structural partition; train labels enter only under train_label mixing."""
    cfg = copy.copy(cfg)
    defaults = {
        "teacher_seeds": 2,
        "teacher_weight": 0.2,
        "cluster_mode": "exact",
        "triangle_limit": 2_000_000,
        "affinity": "learned",
        "coarse_nodes": 2048,
        "candidate_parts": 8,
        "refine_steps": 0,
        "ldg_passes": 1,
        "sinkhorn_iters": 15,
        "resume": None,
    }
    for key, value in defaults.items():
        if not hasattr(cfg, key):
            setattr(cfg, key, value)
    cfg.method = ALIASES.get(cfg.method, cfg.method)
    if cfg.method not in METHODS:
        raise ValueError(f"unsupported partition method {cfg.method}")
    if not (0 <= cfg.gamma <= 1) or cfg.teacher_steps < 0 or cfg.teacher_seeds < 1:
        raise ValueError("invalid gamma or teacher settings")
    if (
        cfg.cluster_mode not in ("off", "exact")
        or cfg.triangle_limit < 0
        or cfg.ldg_passes < 1
    ):
        raise ValueError("invalid partition preprocessing or LDG settings")
    if cfg.affinity not in ("learned", "shuffled", "unit", "node_only"):
        raise ValueError("invalid affinity ablation")
    if cfg.method in NEURAL | {"multilevel"} and (
        cfg.epochs < 1 or cfg.temperature <= 0 or cfg.sinkhorn_iters < 1
    ):
        raise ValueError(
            "learned partitioning requires positive epochs, temperature and Sinkhorn iterations"
        )
    if cfg.resume and cfg.method not in NEURAL | {"multilevel"}:
        raise ValueError("classical partition methods do not support model checkpoints")
    device = torch.device(device)
    cap = capacities(g.n, cfg.parts)
    estimate = _guard(g, cfg, device)
    output = Path(cfg.out)
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    ref = Reference.build(g, cfg)
    prep = perf_counter() - start
    # Account separately for the materialized triangle list on the accelerator.
    if (
        device.type == "cuda"
        and estimate
        and ref.tri is not None
        and estimate + ref.tri.nbytes > 0.75 * torch.cuda.mem_get_info(device)[0]
    ):
        raise ValueError(
            "triangle list plus estimated neural buffers exceed GPU headroom"
        )
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    backend = {"backend": "numpy/scipy", "device": "cpu"}
    start = perf_counter()
    if cfg.method == "frozen_transfer":
        owner, backend = _frozen(g, ref, cap, cfg, device)
    elif cfg.method == "multilevel":
        from .partition_multilevel import multilevel

        owner, backend = multilevel(g, ref, cap, cfg, device, emit, _train, _guard)
    elif cfg.method in NEURAL:
        owner, backend = _train(g, ref, cap, cfg, device, emit)
    elif cfg.method.startswith("metis"):
        owner, backend = metis(ref, cap, cfg)
    elif cfg.method in ("ldg", "stratified_ldg", "fennel"):
        owner = streaming(
            ref, cap, rng, cfg.method, cfg.ldg_passes if cfg.method != "fennel" else 1
        )
    elif cfg.method in ("random", "stratified"):
        owner = balanced(ref, cap, rng, cfg.method == "stratified")
    elif cfg.method == "cut":
        owner = region_grow(ref, cap, rng)
        backend["name"] = "breadth-first region growing"
    else:
        owner, info = teacher(
            ref, cap, cfg, cfg.teacher_steps, classical=cfg.method == "fair_swap"
        )
        backend.update(info)
    solve = perf_counter() - start
    start = perf_counter()
    if not np.array_equal(np.bincount(owner, minlength=cfg.parts), cap):
        raise RuntimeError("solver violated exact capacities")
    metrics = hard_audit(ref, owner, cfg.parts, cfg)
    u, v = ref.edges
    inside = owner[u] == owner[v]
    np.save(output / "owners.npy", owner, allow_pickle=False)
    np.save(
        output / "internal_edge_ids.npy", np.flatnonzero(inside), allow_pickle=False
    )
    np.save(output / "cut_edge_ids.npy", np.flatnonzero(~inside), allow_pickle=False)
    metrics.update(split="graph", size_violations=0)
    if cfg.method not in NEURAL | {"multilevel"}:
        emit(0, metrics, owner.tolist() if cfg.trace == "full" else None)
    group_count = np.bincount(ref.group[ref.group >= 0])
    return {
        "owners": (owner.tolist() if g.n <= 3000 else owner),
        "best_epoch": backend.get(
            "best_epoch", backend.get("coarse_model", {}).get("best_epoch", 0)
        ),
        "metrics": metrics,
        "status": "completed"
        if metrics.get("constraints_satisfied", True)
        else "no_feasible_candidate_found",
        "constraint_selection": (
            {
                "max_cut": getattr(cfg, "max_cut", None),
                "min_group_retention": getattr(cfg, "min_group_retention", None),
                "min_part_mixing": getattr(cfg, "min_part_mixing", None),
                "smallest_observed_violation": metrics["constraint_violation"],
                "candidate_scope": (
                    "deterministic lifted checkpoints and subsequent fine refinements"
                    if cfg.method == "multilevel"
                    else "deterministic checkpoints"
                    if cfg.method in NEURAL
                    else "initial solutions and proposed swaps"
                    if cfg.method in ("teacher", "fair_swap")
                    else "returned exact-size assignment"
                ),
                "violation_rule": "maximum shortfall or excess in raw fraction units; hard loss breaks ties",
                "diagnostic_only": not metrics["constraints_satisfied"],
            }
            if "constraint_violation" in metrics
            else None
        ),
        "backend": backend,
        "capacities": cap.tolist(),
        "internal_edge_ids_file": "internal_edge_ids.npy",
        "cut_edge_ids_file": "cut_edge_ids.npy",
        "owners_file": "owners.npy",
        "timings": {
            "preprocessing_s": prep,
            "solve_s": solve,
            "audit_export_s": perf_counter() - start,
        },
        "cluster_mode": cfg.cluster_mode,
        "triangles": None if ref.tri is None else ref.tri.shape[1],
        "fewer_edges_than_parts": g.m < cfg.parts,
        "rare_groups": ref.names[group_count < cfg.parts].tolist(),
        "estimated_neural_bytes": estimate,
    }
