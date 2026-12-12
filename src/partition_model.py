"""Straight-through, exact-capacity neural partitioner."""

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .common import EdgeScorer, propagate, retention
from .partition_mixing import MixingObjective


def sinkhorn(logits, capacities, temperature, rounds):
    logp = logits.float() / temperature
    logcap = capacities.float().log()
    for _ in range(rounds):
        logp = logp - logp.logsumexp(1, keepdim=True)
        logp = logp - logp.logsumexp(0, keepdim=True) + logcap
    return (logp - logp.logsumexp(1, keepdim=True)).exp()


@torch.no_grad()
def round_capacity(q, cap):
    """Stable proposal rounds. Break score ties by vertex ID and part ID."""
    n, k = q.shape
    preferences = torch.argsort(q, dim=1, descending=True, stable=True)
    owner = torch.full((n,), -1, dtype=torch.long, device=q.device)
    free = cap.clone()
    for rank in range(k):
        active = torch.where(owner < 0)[0]
        if not active.numel():
            break
        dest = preferences[active, rank]
        by_score = torch.argsort(q[active, dest], descending=True, stable=True)
        order = by_score[torch.argsort(dest[by_score], stable=True)]
        dest = dest[order]
        counts = torch.bincount(dest, minlength=k)
        offset = counts.cumsum(0) - counts
        accepted = (torch.arange(len(dest), device=q.device) - offset[dest]) < free[
            dest
        ]
        owner[active[order[accepted]]] = dest[accepted]
        free -= counts.minimum(free)
    if (owner < 0).any() or free.any():
        raise RuntimeError("partition decoder violated capacity")
    return owner


class Assignment(nn.Module):
    def __init__(self, width, hidden, k):
        super().__init__()
        self.scorer = EdgeScorer(width, hidden)
        self.project = nn.Linear(width + 2, hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, k)
        )

    def forward(self, x, structure, edges, chunk, affinity, perm, multiplicity=None):
        node = self.project(torch.cat((x, structure), 1)).relu()
        if affinity in ("learned", "shuffled"):
            logits = self.scorer(x, edges, chunk)
            weight = logits.sigmoid()
            if affinity == "shuffled":
                weight = weight[perm]
        else:
            logits = None
            weight = x.new_ones(edges.shape[1])
        if multiplicity is not None:
            weight = weight * multiplicity
        messages = (
            node if affinity == "node_only" else propagate(node, edges, weight, chunk)
        )
        return self.head(torch.cat((node, messages), dim=1)), logits


def _prefix_tree(x):
    """Linear-work inclusive scan with fixed pairwise summation order."""
    pairs = x.numel() // 2
    if not pairs:
        return x
    before = x[: 2 * pairs : 2]
    through = _prefix_tree(before + x[1 : 2 * pairs : 2])
    even = torch.cat((before[:1], through[:-1] + before[1:]))
    out = torch.stack((even, through), dim=1).flatten()
    return torch.cat((out, through[-1:] + x[-1:])) if x.numel() % 2 else out


class _Prefix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return _prefix_tree(x)

    @staticmethod
    def backward(ctx, grad):
        return _prefix_tree(grad.flip([0])).flip([0])


def _w1(values, mass, reference):
    """Exact empirical Wasserstein-1 as the integral of an absolute CDF gap."""
    values, indices = torch.sort(torch.cat((values, reference)), stable=True)
    signed = torch.cat(
        (
            mass / mass.sum().clamp_min(1),
            torch.full_like(reference, -1 / len(reference)),
        )
    )
    ordered = signed[indices]
    cdf = (
        _Prefix.apply(ordered)
        if ordered.is_cuda and torch.are_deterministic_algorithms_enabled()
        else ordered.cumsum(0)
    )
    return (values.diff() * cdf[:-1].abs()).sum()


def _block_reduction(p, edges, pair, bins):
    u, v = edges
    internal = p[u] * p[v]
    # Last bucket is an explicitly unknown edge type, used only for edge count.
    hist = p.new_zeros(bins + 1, p.size(1)).index_add_(0, pair, internal)
    return internal.sum(1), hist


def _triangle_survival(p, tri):
    a, b, c = tri
    return (p[a] * p[b] * p[c]).sum(1)


def _maybe_checkpoint(fn, *args, enabled):
    if enabled and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


class InducedObjective:
    def __init__(self, ref, group, edges, cap, cfg):
        self.n = ref.n
        self.edges = edges
        self.raw_group = group
        self.group = torch.as_tensor(ref.group, device=edges.device)
        self.groups = len(ref.names)
        self.bins = int(ref.pair.max(initial=-1)) + 1
        self.pair = torch.as_tensor(
            np.where(ref.pair < 0, self.bins, ref.pair), device=edges.device
        )
        self.tri = (
            None if ref.tri is None else torch.as_tensor(ref.tri, device=edges.device)
        )
        self.cluster = (
            None
            if ref.cluster is None
            else torch.as_tensor(ref.cluster, dtype=torch.float, device=edges.device)
        )
        self.degree = torch.as_tensor(
            ref.degree, dtype=torch.float, device=edges.device
        )
        self.cap, self.cfg = cap, cfg
        self.structure = torch.stack(
            (
                self.degree.log1p(),
                self.cluster
                if self.cluster is not None
                else torch.zeros_like(self.degree),
            ),
            dim=1,
        )
        self.pair_pop = torch.bincount(self.pair, minlength=self.bins + 1)[: self.bins]
        self.node_pop = torch.bincount(
            self.group[self.group >= 0], minlength=self.groups
        )
        self.chunk = cfg.chunk_size
        self.mixing = (
            MixingObjective(ref.mixing, self.chunk, len(cap), edges.device)
            if ref.mixing is not None
            else None
        )

    def memberships(self, p):
        masks = []
        hist = p.new_zeros(self.bins + 1, p.size(1))
        for i in range(0, self.edges.size(1), self.chunk):
            sl = slice(i, i + self.chunk)
            mask, block_hist = _maybe_checkpoint(
                _block_reduction,
                p,
                self.edges[:, sl],
                self.pair[sl],
                self.bins,
                enabled=self.edges.size(1) > self.chunk,
            )
            masks.append(mask)
            hist = hist + block_hist
        return torch.cat(masks) if masks else p.new_empty(0), hist

    def __call__(self, p, mixing_soft=None):
        cfg = self.cfg
        mask, hist = self.memberships(p)
        kept = hist.sum(0)
        degree = (
            p.new_zeros(self.n)
            .index_add_(0, self.edges[0], mask)
            .index_add_(0, self.edges[1], mask)
        )
        terms = {"cut": 1 - mask.mean() if mask.numel() else None}
        # Edge-count TV is undefined when every edge is cut.
        terms["edge_balance"] = (
            0.5 * (kept / kept.sum().clamp_min(1) - self.cap / self.n).abs().sum()
            if kept.detach().sum()
            else None
        )

        def tv(table, pop):
            if not pop.numel():
                return None
            den = table.sum(0)
            local = 0.5 * (
                table / den.clamp_min(1) - (pop / pop.sum())[:, None]
            ).abs().sum(0)
            return self.aggregate(torch.where(den > 0, local, 1.0))

        valid = self.group >= 0
        nodes = p.new_zeros(self.groups, p.size(1)).index_add_(
            0, self.group[valid], p[valid]
        )
        terms["node"] = tv(nodes, self.node_pop)
        terms["edge"] = tv(hist[: self.bins], self.pair_pop)
        terms["retention"] = retention(mask, self.edges, self.raw_group, self.n)["gap"]
        cc = None
        if self.tri is not None:
            sums = p.new_zeros(self.n)
            for tri in self.tri.split(self.chunk, dim=1):
                alive = _maybe_checkpoint(
                    _triangle_survival, p, tri, enabled=self.tri.size(1) > self.chunk
                )
                for ids in tri:
                    sums.index_add_(0, ids, alive)
            cc = torch.where(
                degree >= 2, 2 * sums / (degree * (degree - 1)).clamp_min(1), 0.0
            )
        ds, cs = [], []
        norm = self.degree / max(self.n - 1, 1)
        for j in range(p.size(1)):
            # Recompute sorted CDF intermediates during backward; hold O(n), not O(nK), per sort.
            d = _maybe_checkpoint(
                _w1,
                degree / (self.cap[j] - 1).clamp_min(1),
                p[:, j],
                norm,
                enabled=self.n > 4096,
            )
            ds.append(d)
            if cc is not None:
                cs.append(
                    _maybe_checkpoint(
                        _w1, cc, p[:, j], self.cluster, enabled=self.n > 4096
                    )
                )
        terms["degree"] = self.aggregate(torch.stack(ds))
        terms["cluster"] = self.aggregate(torch.stack(cs)) if cs else None
        if self.mixing is not None:
            terms["mixing"] = self.aggregate(self.mixing(p, mixing_soft))
        loss = p.sum() * 0
        for key, value in terms.items():
            w = getattr(cfg, "w_" + key, 1.0 if key == "mixing" else 0.0)
            if w and value is None:
                raise ValueError(f"positive w_{key} has no eligible support")
            if w:
                loss = loss + w * value
        return loss, terms

    def aggregate(self, terms):
        return (1 - self.cfg.gamma) * terms.mean() + self.cfg.gamma * terms.max()


def gap_loss(logits, obj):
    """Matched architecture using a normalized-cut and pre-projection size loss."""
    q = logits.softmax(1)

    def block(q, edges):
        u, v = edges
        return (q[u] * (1 - q[v]) + q[v] * (1 - q[u])).sum(0)

    cuts = q.new_zeros(q.size(1))
    for edges in obj.edges.split(obj.chunk, dim=1):
        cuts = cuts + _maybe_checkpoint(
            block, q, edges, enabled=obj.edges.size(1) > obj.chunk
        )
    vol = (q * obj.degree[:, None]).sum(0)
    return (cuts / vol.clamp_min(1e-8)).sum() + (q.sum(0) - obj.cap).square().sum()
