"""FairSparsePart sparsification with globally coupled, exact-budget edge gates."""

import hashlib
import math
import os
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from torch import nn
from torch.nn import functional as F

from .common import EdgeScorer, propagate, retention
from .config import replay_epoch
from .predictive import SplitMetrics
from .tuned_gcn import TunedGCN, fixed_operator


def relaxed(scores, budget, temperature):
    """Soft mask with threshold chosen to make its total mass equal the budget."""
    with torch.no_grad():
        lo = scores.min() - 50 * temperature
        hi = scores.max() + 50 * temperature
        for _ in range(55 if scores.dtype == torch.float64 else 35):
            midpoint = (lo + hi) / 2
            above = (
                torch.sigmoid((scores - midpoint) / temperature).sum(
                    dtype=torch.float64
                )
                > budget
            )
            lo, hi = torch.where(above, midpoint, lo), torch.where(above, hi, midpoint)
        soft = torch.sigmoid((scores - (lo + hi) / 2) / temperature)
        a = soft * (1 - soft)
        p = a / a.sum().clamp_min(torch.finfo(a.dtype).tiny)
    # Differentiate the mass equation implicitly, including its shared threshold.
    delta = scores - scores.detach()
    return soft + (a / temperature) * (delta - (p * delta).sum())


def budget_gate(
    logits,
    budget,
    temperature,
    *,
    training,
    generator=None,
    diagnostics=None,
    noise_scale=1.0,
):
    scores = logits if logits.dtype == torch.float64 else logits.float()
    m = scores.numel()
    if (
        scores.ndim != 1
        or not (0 <= budget <= m)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("invalid budget, score dimension, or temperature")
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite edge scores")
    if budget in (0, m):
        return scores * 0 + float(budget > 0)
    if training:
        eps = torch.finfo(scores.dtype).eps
        uniforms = torch.rand(
            (2, m), generator=generator, device=scores.device, dtype=scores.dtype
        )
        gumbels = -torch.log(-torch.log(uniforms.clamp(eps, 1 - eps)))
        scores = scores + noise_scale * (gumbels[1] - gumbels[0])
    with torch.no_grad():
        boundary = torch.kthvalue(scores, m - budget + 1).values
        above, tie = scores > boundary, scores == boundary
        hard = (above | (tie & (tie.cumsum(0) <= budget - above.sum()))).to(scores)
    if not training:
        return hard
    soft = relaxed(scores, budget, temperature)
    if diagnostics is not None:
        with torch.no_grad():
            diagnostics.update(
                soft_mass_error=(soft.sum(dtype=torch.float64) - budget).abs(),
                unsaturated=((soft > 1e-6) & (soft < 1 - 1e-6)).sum(),
            )
    return hard + (soft - soft.detach())


@torch.no_grad()
def diffusion_targets(x, edges, train_nodes, train_labels, classes, chunk_size):
    """Clamped train-label diffusion and confidence for unlabeled nodes."""
    seed = F.one_hot(train_labels, classes).to(x)
    belief = x.new_zeros((len(x), classes))
    belief[train_nodes] = seed
    unit = x.new_ones(edges.shape[1])
    width = min(chunk_size, max(1, 2**20 // max(x.shape[1], classes)))
    for _ in range(3):
        belief = propagate(belief, edges, unit, width)
        belief[train_nodes] = seed
    mass = belief.sum(1, keepdim=True)
    frequency = seed.mean(0)
    belief = torch.where(mass > 0, belief / mass.clamp_min(1e-12), frequency)
    # Trust the teacher only to the extent that observed train edges are more
    # homophilic than their endpoint class frequencies would predict by chance.
    labels = train_nodes.new_full((len(x),), -1)
    labels[train_nodes] = train_labels
    u, v = edges
    known = (labels[u] >= 0) & (labels[v] >= 0)
    a, b = labels[u[known]], labels[v[known]]
    strength = 0.0
    if len(a):
        counts = a.bincount(minlength=classes) + b.bincount(minlength=classes)
        chance = (counts.to(x) / counts.sum()).square().sum()
        agreement = (a == b).to(x).mean()
        strength = float(
            ((agreement - chance) / (1 - chance).clamp_min(1e-6)).clamp(0, 1)
        )
    entropy = -(belief * belief.clamp_min(1e-12).log()).sum(1)
    confidence = (1 - entropy / math.log(classes)).clamp(0, 1)
    confidence *= (mass.squeeze(1) > 0) & (labels < 0)
    confidence *= strength / (labels < 0).sum().clamp_min(1)
    return belief, confidence, strength


@torch.no_grad()
def task_edge_prior(x, edges, train_nodes, train_labels, belief, chunk_size):
    """Give each endpoint a vote for neighbors carrying task-relevant features."""
    classes = belief.shape[1]
    width = min(chunk_size, max(1, 2**20 // max(x.shape[1], classes)))
    # Estimate which source-node features could carry a useful class message.
    # Work in node blocks, including when the labeled subset is large.
    center = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-6)
    prototypes = x.new_zeros((classes, x.shape[1]))
    for ids, labels in zip(train_nodes.split(width), train_labels.split(width)):
        prototypes.index_add_(0, labels, (x[ids] - center) / scale)
    prototypes = F.normalize(prototypes, dim=1)
    evidence = torch.empty_like(belief)
    for begin in range(0, len(x), width):
        features = (x[begin : begin + width] - center) / scale
        evidence[begin : begin + width] = (features @ prototypes.T).softmax(1)
    prior = x.new_empty(edges.shape[1])
    for begin in range(0, edges.shape[1], width):
        u, v = edges[:, begin : begin + width]
        agreement = (belief[u] * belief[v]).sum(1)
        message = (
            (belief[u] * evidence[v]).sum(1) + (belief[v] * evidence[u]).sum(1)
        ) / 2
        prior[begin : begin + width] = agreement + 2 * message
    # Each endpoint nominates neighbors. With equal affinities this reduces to
    # the inverse-degree sampling prior, retaining support near low-degree nodes.
    affinity = prior.exp()
    u, v = edges
    total = x.new_zeros(len(x)).index_add_(0, u, affinity).index_add_(0, v, affinity)
    return (affinity * (total[u].reciprocal() + total[v].reciprocal())).log()


def _components(n, edges):
    a = csr_matrix((np.ones(edges.shape[1], dtype=np.uint8), edges), shape=(n, n))
    return connected_components(a, directed=False, return_labels=False)


def fixed_mask(method, g, budget, k, seed, chunk_size):
    """Budgeted baseline on canonical edges. All feature distances are CPU chunked."""
    m, n = g.m, g.n
    edges = g.edges.numpy()
    report = {"construction_device": "cpu"}
    if method == "full":
        ids = np.arange(m)
    elif method == "random":
        ids = np.random.default_rng(seed).permutation(m)[:budget]
    elif method in ("mst", "knn"):
        if k < 0:
            raise ValueError("knn_k must be nonnegative")
        costs = np.empty(m, dtype=np.float64)
        for start in range(0, m, chunk_size):
            u, v = g.edges[:, start : start + chunk_size]
            costs[start : start + len(u)] = (g.x[u] - g.x[v]).square().sum(1).numpy()
        order = np.argsort(costs, kind="stable")
        report["distance_ties"] = int((np.diff(costs[order]) == 0).sum())
        proposal = np.zeros(m, dtype=bool)
        if method == "knn":
            # Groups are contiguous after a stable sort by node; within each
            # group the edges retain their global distance/ID order.
            ranked_ids = np.tile(order, 2)
            nodes = edges[:, order].reshape(-1)
            by_node = np.argsort(nodes, kind="stable")
            sorted_nodes = nodes[by_node]
            starts = (
                np.flatnonzero(np.r_[True, np.diff(sorted_nodes) != 0])
                if len(sorted_nodes)
                else []
            )
            rank = np.arange(2 * m) - np.repeat(
                starts, np.diff(np.r_[starts, 2 * m])
            ).astype(np.int64)
            proposal[ranked_ids[by_node[rank < k]]] = True
            report["k"] = k
        else:
            parent = np.arange(n)
            size = np.ones(n, dtype=np.int64)

            def root(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            for i in order:
                a, b = root(edges[0, i]), root(edges[1, i])
                if a != b:
                    if size[a] < size[b]:
                        a, b = b, a
                    parent[b] = a
                    size[a] += size[b]
                    proposal[i] = True
        proposed = int(proposal.sum())
        ids = np.concatenate((order[proposal[order]], order[~proposal[order]]))[:budget]
        report.update(
            proposed=proposed,
            clipped=max(proposed - budget, 0),
            filled=max(budget - proposed, 0),
        )
        if method == "mst":
            report["connectivity_feasible"] = budget >= proposed
            report["variant"] = (
                "forest_plus_fill" if budget >= proposed else "truncated_kruskal"
            )
    else:
        raise ValueError(f"unknown sparse method {method!r}")
    mask = torch.zeros(m)
    mask[torch.as_tensor(ids, dtype=torch.long)] = 1.0
    report.update(
        original_components=int(_components(n, edges)),
        output_components=int(_components(n, edges[:, ids])),
    )
    return mask, report


class Classifier(nn.Module):
    """Two-layer GCN on the selected topology, using original input features."""

    def __init__(self, features, hidden, classes, dropout):
        super().__init__()
        self.first = nn.Linear(features, hidden, bias=False)
        self.second = nn.Linear(hidden, classes, bias=False)
        self.bias = nn.Parameter(torch.zeros(classes))
        self.dropout = dropout

    def forward(self, x, edges, weight, chunk_size):
        h = F.relu(propagate(self.first(x), edges, weight, chunk_size))
        h = F.dropout(h, self.dropout, self.training)
        return propagate(self.second(h), edges, weight, chunk_size) + self.bias

    @torch.no_grad()
    def initialize_readout(self, x, edges, train, chunk):
        """Ridge fit the output layer on sparse-graph messages from training nodes."""
        weight = x.new_ones(edges.shape[1])
        h = propagate(self.first(x), edges, weight, chunk).relu()
        h = propagate(h, edges, weight, chunk)
        width = h.shape[1]
        gram = h.new_zeros((width, width), dtype=torch.float64)
        rhs = gram.new_zeros((width, self.bias.numel()))
        mean = gram.new_zeros(width)
        for ids, labels in zip(train.ids.split(chunk), train.y.split(chunk)):
            features = h[ids].double()
            gram.addmm_(features.T, features)
            rhs.index_add_(1, labels, features.T)
            mean += features.sum(0)
        count = len(train.ids)
        frequency = train.y.bincount(minlength=len(self.bias)).double() / count
        mean /= count
        gram -= count * torch.outer(mean, mean)
        rhs -= count * torch.outer(mean, frequency)
        # Scale the ridge penalty to the average hidden-feature energy.
        ridge = (0.1 * gram.diagonal().mean()).clamp_min(1e-6)
        gram.diagonal().add_(ridge)
        coef = torch.linalg.solve(gram, rhs)
        self.second.weight.copy_(coef.T)
        self.bias.copy_(frequency - mean @ coef)


def edge_budget(cfg, m):
    count = getattr(cfg, "edges", None)
    if count is None:
        frac = getattr(cfg, "budget", None)
        frac = Decimal(str(0.5 if frac is None else frac))
        if not frac.is_finite() or not 0 <= frac <= 1:
            raise ValueError("budget must be between zero and one")
        count = int(frac * m)
    if not isinstance(count, int) or not 0 <= count <= m:
        raise ValueError(f"edges must be an integer from 0 to {m}")
    return m if cfg.method == "full" else count


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def plain(values):
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().tolist()
    if isinstance(values, dict):
        return {k: plain(v) for k, v in values.items()}
    if isinstance(values, (list, tuple)):
        return [plain(v) for v in values]
    return values


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        arr = value.detach().cpu().numpy() if torch.is_tensor(value) else value
        arr = np.ascontiguousarray(arr)
        digest.update(str((arr.shape, arr.dtype)).encode())
        digest.update(memoryview(arr.reshape(-1)).cast("B"))
    return digest.hexdigest()


def input_fingerprint(g):
    ids = g.ids if hasattr(g, "ids") else np.arange(g.n)
    return fingerprint(g.x, g.edges, ids)


@torch.no_grad()
def predict_frozen(g, checkpoint, device="cpu", chunk_size=65536):
    """Classify using a saved fixed topology and its original feature rows."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = state["identity"]
    if input_fingerprint(g) != identity["inputs"]:
        raise ValueError(
            "frozen graph, node IDs or feature rows differ from the checkpoint"
        )
    ids = state["selected"]
    weights = {
        k.removeprefix("classifier."): v
        for k, v in state["model"].items()
        if k.startswith("classifier.")
    }
    tuned = identity.get("backbone", "gcn") == "tuned_gcn"
    if tuned:
        classifier = TunedGCN(
            g.x.shape[1],
            identity["gnn_hidden"],
            weights["readout.bias"].numel(),
            0.0,
            identity["gnn_layers"],
        )
    else:
        classifier = Classifier(
            g.x.shape[1], identity["hidden"], weights["bias"].numel(), 0.0
        )
    classifier.load_state_dict(weights)
    classifier.to(device).eval()
    x = g.x.to(device)
    edges = g.edges[:, ids].to(device)
    if tuned:
        return classifier.forward_fixed(x, fixed_operator(x, edges))
    return classifier(x, edges, x.new_ones(edges.shape[1]), chunk_size)


def run(g, cfg, device, emit):
    if g.y is None:
        raise ValueError("sparsification with a classifier requires labels")
    if cfg.epochs < 1 or cfg.chunk_size < 1 or cfg.hidden < 1:
        raise ValueError("epochs, hidden width and chunk size must be positive")
    if torch.any(g.train.long() + g.val.long() + g.test.long() > 1):
        raise ValueError("train/val/test splits overlap")
    budget = edge_budget(cfg, g.m)
    train_classes = torch.unique(g.y[g.train & (g.y >= 0)], sorted=True)
    if train_classes.numel() < 2 or not torch.equal(
        train_classes, torch.arange(train_classes.numel())
    ):
        raise ValueError(
            "training labels must cover contiguous classes 0..C-1 with C >= 2"
        )
    classes = train_classes.numel()
    x, edges, group, y = (a.to(device) for a in (g.x, g.edges, g.group, g.y))
    group_ids = torch.unique(group[group >= 0])
    minimum = getattr(cfg, "min_support", 1)

    def split(name):
        return SplitMetrics(
            y, group, getattr(g, name).to(device), classes, group_ids, minimum
        )

    train, val = split("train"), split("val")
    weights = {
        key: getattr(cfg, "w_" + flag, default)
        for key, flag, default in (
            ("ce", "acc", 1.0),
            ("dp", "dp", 0.25),
            ("eo", "eo", 0.25),
            ("eod", "eod", 0.0),
            ("cegap", "cegap", 0.25),
            ("retention", "retention", 0.25),
        )
    }
    if any(not math.isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("all sparse loss weights must be finite and nonnegative")
    learned = cfg.method == "learned" and 0 < budget < g.m
    if not any(w > 0 for k, w in weights.items() if k != "retention") and not (
        learned and weights["retention"]
    ):
        raise ValueError("sparse training objective has no trainable term")
    predictive_trained = any(w > 0 for k, w in weights.items() if k != "retention")
    floor = getattr(cfg, "accuracy_floor", None)
    if floor is not None and (not 0 <= floor <= 1 or not predictive_trained):
        raise ValueError(
            "accuracy_floor requires a predictive objective and a value in [0,1]"
        )
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    resumed = None
    if getattr(cfg, "resume", None):
        source = out / "sparse_last.pt" if cfg.resume is True else Path(cfg.resume)
        resumed = torch.load(source, map_location="cpu", weights_only=True)
    # Old optimizer checkpoints continue with the stochastic policy they fitted.
    policy = getattr(cfg, "sparse_policy", "task_guided")
    supervised_gate = (
        learned
        and policy == "task_guided"
        and (resumed is None or "gate_version" in resumed["identity"])
    )
    backbone = getattr(cfg, "backbone", "gcn")
    if backbone not in ("gcn", "tuned_gcn"):
        raise ValueError("backbone must be gcn or tuned_gcn")
    tuned = backbone == "tuned_gcn"
    use_teacher = (
        not tuned
        and weights["ce"] > 0
        and (resumed is None or "diffusion_teacher" in resumed["identity"])
    )
    if use_teacher or (supervised_gate and weights["ce"]):
        belief, confidence, strength = diffusion_targets(
            x, edges, train.ids, train.y, classes, cfg.chunk_size
        )
    torch.manual_seed(cfg.seed)
    noise = torch.Generator(device=device).manual_seed(cfg.seed + 101)
    dropout = getattr(cfg, "dropout", 0.3)
    if tuned:
        classifier = TunedGCN(
            x.shape[1], cfg.gnn_hidden, classes, dropout, cfg.gnn_layers
        )
    else:
        classifier = Classifier(x.shape[1], cfg.hidden, classes, dropout)
    model = nn.ModuleDict({"classifier": classifier})
    construction = {"method": cfg.method, "backbone": backbone}
    if tuned:
        construction.update(gnn_hidden=cfg.gnn_hidden, gnn_layers=cfg.gnn_layers)
    construction["readout_initialization"] = (
        "training ridge regression"
        if not tuned
        and weights["ce"]
        and (resumed is None or "selection_version" in resumed["identity"])
        else "linear initialization"
    )
    if use_teacher:
        construction["diffusion_teacher_strength"] = strength
    if learned:
        model["scorer"] = EdgeScorer(x.shape[1], cfg.hidden)
        if supervised_gate:
            model["scorer"].register_buffer("edge_utility", x.new_zeros(g.m))
        fixed = None
        prior = None
        if supervised_gate and weights["ce"]:
            prior = task_edge_prior(
                x, edges, train.ids, train.y, belief, cfg.chunk_size
            )
        construction.update(
            edge_prior="degree-normalized training label and feature affinity"
            if prior is not None
            else "none",
            sampling_noise="inverse square root epoch"
            if supervised_gate
            else "constant",
            marginal_edge_updates=supervised_gate,
        )
    elif cfg.method == "frozen":
        if not getattr(cfg, "frozen_from", None):
            raise ValueError("frozen method requires a sparse_best.pt checkpoint")
        state = torch.load(cfg.frozen_from, map_location="cpu", weights_only=True)
        if input_fingerprint(g) != state["identity"]["inputs"]:
            raise ValueError(
                "frozen graph, node IDs or feature rows differ from checkpoint"
            )
        ids = state["selected"]
        if (
            len(ids) != budget
            or ids.dtype != torch.long
            or ids.ndim != 1
            or len(torch.unique(ids)) != budget
            or (ids < 0).any()
            or (ids >= g.m).any()
        ):
            raise ValueError(
                "frozen edge IDs disagree with requested budget or input graph"
            )
        fixed = x.new_zeros(g.m)
        fixed[ids.to(device)] = 1
        construction.update(
            frozen_from=str(cfg.frozen_from), edge_id_hash=fingerprint(ids)
        )
        del state
    elif cfg.method == "learned":
        fixed = x.new_full((g.m,), float(budget > 0))
        construction["edge_learning"] = "no choices at budget endpoint"
    else:
        fixed, details = fixed_mask(
            cfg.method,
            g,
            budget,
            getattr(cfg, "knn_k", 3),
            cfg.seed + 211,
            cfg.chunk_size,
        )
        fixed = fixed.to(device)
        construction.update(details)
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=getattr(cfg, "weight_decay", 0.0005)
    )
    torch.manual_seed(
        cfg.seed + 307
    )  # dropout stream, independent of initialization and proposals
    epochs = cfg.epochs
    start = 1
    best, best_rank = None, None
    max_val_acc = 0.0
    patience = getattr(cfg, "patience", 0)
    active_edges = edges[:, fixed.bool()] if fixed is not None else None
    fixed_weights = x.new_ones(budget) if fixed is not None else None
    fixed_graph = (
        fixed_operator(x, active_edges) if tuned and active_edges is not None else None
    )
    tau_start = cfg.temperature
    tau_end = getattr(cfg, "temperature_end", None)
    tau_end = tau_start if tau_end is None else tau_end
    if not all(math.isfinite(t) and t > 0 for t in (tau_start, tau_end)):
        raise ValueError("gate temperatures must be positive and finite")
    identity = {
        "inputs": input_fingerprint(g),
        "supervision": fingerprint(
            g.group, g.train, g.val, g.test, g.y[g.train], g.y[g.val]
        ),
        "method": cfg.method,
        "budget": budget,
        "seed": cfg.seed,
        "hidden": cfg.hidden,
        "dropout": dropout,
        "lr": cfg.lr,
        "weights": weights,
        "weight_decay": getattr(cfg, "weight_decay", 0.0005),
        "min_support": minimum,
        "floor": floor,
        "knn_k": getattr(cfg, "knn_k", 3),
        "temperature": [tau_start, tau_end],
        "schedule_epochs": epochs if tau_start != tau_end else None,
        "frozen_ids": construction.get("edge_id_hash"),
    }
    stale = 0
    # Checkpoints created before the nontrivial-prediction guard retain their
    # original ranking tuple, including when training continues for more epochs.
    if resumed is None or "selection_version" in resumed["identity"]:
        identity["selection_version"] = 2
    use_ce_tiebreak = (
        identity.get("selection_version") == 2 and floor is None and weights["ce"] > 0
    )
    guard_active = use_ce_tiebreak and val.chance_balanced_acc is not None
    previous = None
    if supervised_gate:
        identity["gate_version"] = 2
    if learned and (resumed is None or "sparse_policy" in resumed["identity"]):
        identity["sparse_policy"] = policy
    if use_teacher:
        identity["diffusion_teacher"] = 1
    if tuned:
        identity.update(
            backbone=backbone, gnn_hidden=cfg.gnn_hidden, gnn_layers=cfg.gnn_layers
        )
    if resumed is not None:
        state = resumed
        if identity != state["identity"]:
            raise ValueError(
                "sparse checkpoint and graph/configuration fingerprints differ"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best, best_rank = state["best"], state["rank"]
        start, stale, max_val_acc = (
            state["epoch"] + 1,
            state["stale"],
            state["max_val_acc"],
        )
        noise.set_state(state["noise"])
        torch.set_rng_state(state["rng_cpu"])
        if x.is_cuda:
            torch.cuda.set_rng_state(state["rng_cuda"], x.device)
        if state.get("previous") is not None:
            previous = state["previous"].to(device)
    unavailable_val = set()

    def value(mask, metrics):
        metrics["retention"] = retention(mask, edges, group, g.n)["gap"]
        return metrics

    def scores():
        residual = model["scorer"](x, edges, cfg.chunk_size)
        if supervised_gate:
            residual = residual + model["scorer"].edge_utility
        return residual if prior is None else prior + residual

    def classify_fixed(active, weight):
        if tuned:
            graph = (
                fixed_graph if fixed_graph is not None else fixed_operator(x, active)
            )
            return classifier.forward_fixed(x, graph)
        return classifier(x, active, weight, cfg.chunk_size)

    def inference():
        mask = (
            fixed
            if not learned
            else budget_gate(scores(), budget, tau_start, training=False)
        )
        active = edges[:, mask.bool()] if learned else active_edges
        weights = x.new_ones(active.shape[1]) if learned else fixed_weights
        logits = classify_fixed(active, weights)
        return mask, logits

    if not tuned and resumed is None and weights["ce"]:
        with torch.no_grad():
            initial_edges = (
                edges[
                    :, budget_gate(scores(), budget, tau_start, training=False).bool()
                ]
                if learned
                else active_edges
            )
            model["classifier"].initialize_readout(
                x, initial_edges, train, cfg.chunk_size
            )

    for epoch in range(start, epochs + 1):
        model.train()
        tau = tau_start * (tau_end / tau_start) ** ((epoch - 1) / max(epochs - 1, 1))
        diagnostic = {}
        noise_scale = epoch**-0.5 if supervised_gate else 1.0
        mask = (
            budget_gate(
                scores(),
                budget,
                tau,
                training=True,
                generator=noise,
                diagnostics=diagnostic,
                noise_scale=noise_scale,
            )
            if learned
            else fixed
        )
        if learned:
            if supervised_gate:
                mask.retain_grad()
            logits = model["classifier"](x, edges, mask, cfg.chunk_size)
        else:
            logits = classify_fixed(active_edges, fixed_weights)
        soft = value(mask, train.evaluate(logits, hard=False))
        missing = [key for key, w in weights.items() if w and soft[key] is None]
        if missing:
            raise ValueError(
                f"active training losses lack group/outcome support: {', '.join(missing)}; disable their weights or supply supported groups"
            )
        loss = sum(w * soft[key] for key, w in weights.items() if w)
        if use_teacher and strength > 0:
            teacher_ce = -(
                (F.log_softmax(logits, 1) * belief).sum(1) * confidence
            ).sum()
            loss = loss + weights["ce"] * teacher_ce
            diagnostic["diffusion_teacher_ce"] = teacher_ce.detach()
        if not torch.isfinite(loss):
            raise FloatingPointError("sparse training loss is nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if supervised_gate and mask.grad is not None:
            # At fixed cardinality, the first-order cost of swapping edges i,j
            # is grad[j] - grad[i]. Keep a smoothed ranking of those marginal costs.
            with torch.no_grad():
                gain = -mask.grad
                gain = gain - gain.mean()
                gain /= gain.square().mean().sqrt().clamp_min(1e-12)
                model["scorer"].edge_utility.lerp_(gain.clamp(-4, 4), 0.25)
        if learned:
            gradients = [
                p.grad.detach().abs()
                for p in model["scorer"].parameters()
                if p.grad is not None
            ]
            diagnostic["scorer_grad_max"] = (
                torch.stack([t.max() for t in gradients]).max() if gradients else 0.0
            )
            diagnostic["scorer_grad_mean"] = (
                sum(t.sum() for t in gradients) / sum(t.numel() for t in gradients)
                if gradients
                else 0.0
            )
        if tuned:
            # The upstream Cora classifier uses Adam without gradient clipping.
            # Its gradients are still checked before any parameter update.
            nn.utils.get_total_norm(
                [p.grad for p in classifier.parameters() if p.grad is not None],
                error_if_nonfinite=True,
            )
            if learned:
                nn.utils.clip_grad_norm_(
                    model["scorer"].parameters(), 2.0, error_if_nonfinite=True
                )
        else:
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            hard, logits = inference()
            if int(hard.sum(dtype=torch.int64)) != budget:
                raise RuntimeError("global edge count mismatch")
            if learned:
                sampled = mask.detach().bool()
                deployed = hard.bool()
                diagnostic.update(
                    noise_scale=noise_scale,
                    sampled_deployed_jaccard=(sampled & deployed).sum()
                    / (sampled | deployed).sum().clamp_min(1),
                )
            metrics = value(hard, val.evaluate(logits, hard=True))
            acc = float(metrics["acc"])
            max_val_acc = max(max_val_acc, acc)
            fair = 0.0
            for k, w in weights.items():
                if not w or k == "ce":
                    continue
                if metrics[k] is None:
                    unavailable_val.add(k)
                else:
                    fair += w * float(metrics[k])
            if floor is None:
                rank = (
                    fair - weights["ce"] * acc,
                    -acc if predictive_trained else 0.0,
                )
                if guard_active:
                    above_chance = (
                        float(metrics["balanced_acc"]) > val.chance_balanced_acc
                    )
                    rank = (not above_chance, *rank)
                    diagnostic["validation_above_chance"] = above_chance
                if use_ce_tiebreak:
                    rank = (*rank, float(metrics["ce"]))
                rank = (*rank, epoch)
            elif acc >= floor:
                rank = (0, fair, -acc, epoch)
            else:
                rank = (1, -acc, fair, epoch)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best = {"model": cpu_state(model), "epoch": epoch}
                stale = 0
            else:
                stale += 1
            if previous is not None:
                union = (hard.bool() | previous).sum()
                diagnostic["jaccard"] = (
                    (hard.bool() & previous).sum() / union.clamp_min(1)
                    if budget
                    else 1.0
                )
            previous = hard.bool()
            record = {
                **plain(metrics),
                **plain(diagnostic),
                "split": "validation",
                "temperature": tau,
                "kept": budget,
                "train_loss": float(loss.detach()),
                **{
                    "train_soft_" + key: float(soft[key].detach())
                    for key, w in weights.items()
                    if w
                },
            }
            emit(
                epoch,
                record,
                hard.nonzero().flatten().tolist()
                if cfg.trace == "full" and replay_epoch(cfg, epoch)
                else None,
            )
        if (
            epoch % max(1, getattr(cfg, "checkpoint_interval", 10)) == 0
            or epoch == epochs
            or (patience and stale >= patience)
        ):
            save(
                out / "sparse_last.pt",
                {
                    "identity": identity,
                    "epoch": epoch,
                    "model": cpu_state(model),
                    "optimizer": optimizer.state_dict(),
                    "best": best,
                    "rank": best_rank,
                    "max_val_acc": max_val_acc,
                    "stale": stale,
                    "previous": previous.cpu(),
                    "noise": noise.get_state(),
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state(x.device)
                    if x.is_cuda
                    else None,
                },
            )
        if patience and stale >= patience:
            break
    if best is None:
        raise ValueError("no selected sparse checkpoint")
    model.load_state_dict(best["model"])
    model.eval()
    with torch.no_grad():
        mask, logits = inference()
        ids = mask.nonzero().flatten().cpu()
        audit = plain(retention(mask, edges, group, g.n))
        save(
            out / "sparse_best.pt",
            {"identity": identity, **best, "selected": ids, "logits": logits.cpu()},
        )
        status = (
            "infeasible" if floor is not None and max_val_acc < floor else "completed"
        )
        reports = {
            k: metrics.evaluate(logits, hard=True, detailed=True)
            for k, metrics in (("train", train), ("validation", val))
        }
        if (
            status == "completed"
            and predictive_trained
            and not getattr(cfg, "defer_test", False)
        ):
            reports["test"] = split("test").evaluate(logits, hard=True, detailed=True)
        metrics_split = (
            "test"
            if "test" in reports
            else "validation"
            if status == "completed" and predictive_trained
            else None
        )
        summary = {
            k: v
            for k, v in reports.get(metrics_split, {}).items()
            if isinstance(v, (float, int)) or v is None
        }
        summary.update(
            kept=budget,
            retention=audit["gap"],
            realized_fraction=budget / g.m if g.m else None,
        )
        if "original_components" not in construction:
            construction["original_components"] = int(_components(g.n, g.edges.numpy()))
            construction["output_components"] = int(
                _components(g.n, g.edges[:, ids].numpy())
            )
    return {
        "selected": ids.tolist(),
        "metrics": summary,
        "split_metrics": reports,
        "metrics_split": metrics_split,
        "retention_audit": audit,
        "construction": construction,
        "selection_epoch": best["epoch"],
        "selection_version": identity.get("selection_version", 1),
        "validation_guard_active": guard_active,
        "validation_above_chance": (
            reports["validation"]["balanced_acc"] > val.chance_balanced_acc
            if guard_active
            else None
        ),
        "validation_accuracy_floor": floor,
        "best_attainable_validation_accuracy": max_val_acc,
        "unavailable_validation_terms": sorted(unavailable_val),
        "predictive_objective_active": predictive_trained,
        "checkpoint": "sparse_best.pt",
        "status": status,
    }
