"""Mixing of a specified attribute along original edges inside each part."""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


@dataclass
class MixingReference:
    n: int
    edges: np.ndarray
    equal: np.ndarray
    target: str
    metric: str
    attribute: str
    mapping: np.ndarray | None = None

    @classmethod
    def build(cls, g, cfg):
        target = getattr(cfg, "mixing_target", "off")
        if target == "off":
            return None
        supplied = getattr(g, "mixing_reference", None)
        if supplied is not None:
            return supplied
        metric = getattr(cfg, "mixing_metric", "edge")
        attribute = getattr(cfg, "mixing_attribute", "group")
        if attribute == "group":
            values = g.group.detach().cpu().numpy()
        elif attribute == "train_label":
            if getattr(g, "y", None) is None:
                raise ValueError("train_label mixing requires observed training labels")
            train = g.train.detach().cpu().numpy()
            values = np.full(g.n, -1, dtype=np.int64)
            values[train] = g.y[g.train].detach().cpu().numpy()
        else:
            raise ValueError("mixing_attribute must be group or train_label")
        if target not in ("homophily", "heterophily") or metric not in ("edge", "node"):
            raise ValueError("invalid partition mixing target or metric")
        edges = g.edges.detach().cpu().numpy()
        u, v = edges
        known = (values[u] >= 0) & (values[v] >= 0)
        if not known.any():
            raise ValueError(
                f"{attribute} mixing requires at least one edge with two known endpoints"
            )
        eligible = edges if known.all() else edges[:, known]
        u, v = eligible
        return cls(g.n, eligible, values[u] == values[v], target, metric, attribute)

    def contracted(self, mapping):
        return replace(self, mapping=mapping)

    def hard(self, owners, k, gamma):
        if self.mapping is not None:
            owners = owners[self.mapping]
        u, v = self.edges
        inside = owners[u] == owners[v]
        good = inside & self.equal
        counts = np.bincount(owners[u[inside]], minlength=k)
        equal = np.bincount(owners[u[good]], minlength=k)
        degree = np.bincount(u[inside], minlength=self.n) + np.bincount(
            v[inside], minlength=self.n
        )
        equal_degree = np.bincount(u[good], minlength=self.n) + np.bincount(
            v[good], minlength=self.n
        )
        supported = degree > 0
        nodes = np.bincount(owners[supported], minlength=k)
        node_sum = np.bincount(
            owners[supported],
            weights=equal_degree[supported] / degree[supported],
            minlength=k,
        )
        edge_rate = equal / np.maximum(counts, 1)
        node_rate = node_sum / np.maximum(nodes, 1)
        rate = edge_rate if self.metric == "edge" else node_rate
        target = np.where(
            counts > 0, rate if self.target == "homophily" else 1 - rate, 0.0
        )
        shortfall = 1 - target
        per_part = [
            {
                "part": j,
                "eligible_edges": int(counts[j]),
                "equal_edges": int(equal[j]),
                "supported_nodes": int(nodes[j]),
                "edge_homophily": float(edge_rate[j]) if counts[j] else None,
                "node_homophily": float(node_rate[j]) if nodes[j] else None,
                "target_rate": float(target[j]) if counts[j] else None,
                "shortfall": float(shortfall[j]),
            }
            for j in range(k)
        ]
        return {
            "mixing": float((1 - gamma) * shortfall.mean() + gamma * shortfall.max()),
            "mixing_rate": float(target.mean()),
            "mixing_worst_rate": float(target.min()),
            "mixing_audit": {
                "target": self.target,
                "metric": self.metric,
                "attribute": self.attribute,
                "per_part": per_part,
                "unsupported_parts": np.flatnonzero(counts == 0).tolist(),
            },
        }

    @cached_property
    def directed(self):
        # CSR row ordering keeps every neighbor of a vertex in its local aggregation.
        u, v = self.edges
        rows = np.r_[u, v]
        order = np.argsort(rows, kind="stable")
        indptr = np.r_[0, np.bincount(rows, minlength=self.n).cumsum()]
        cols = np.r_[v, u][order]
        favorable = self.equal if self.target == "homophily" else ~self.equal
        return indptr, cols, np.tile(favorable, 2)[order]


def _edge_mass(p, source, destination, favorable, multiplicity):
    left, right = p[source], p[destination]
    mass = left * right
    if multiplicity is not None:
        # A within-supernode edge follows its single owner, even in the relaxation.
        mass = torch.where((source == destination)[:, None], left, mass)
    total = (
        mass.sum(0) if multiplicity is None else (mass * multiplicity[:, None]).sum(0)
    )
    return total, (mass * favorable[:, None]).sum(0)


def _node_mass(p, owners, rows, neighbors, favorable, chunk, contracted):
    # Conditional on vertex i belonging to part j, each eligible neighbor contributes
    # its membership in j. Hard one-hot memberships recover the local integer degree.
    degree = p.new_zeros(len(owners), p.shape[1])
    good = torch.zeros_like(degree)
    for start in range(0, len(rows), chunk):
        sl = slice(start, start + chunk)
        row, neighbor = rows[sl], neighbors[sl]
        mass = p[neighbor]
        if contracted:
            mass = torch.where((owners[row] == neighbor)[:, None], 1.0, mass)
        degree.index_add_(0, row, mass)
        good.index_add_(0, row, mass * favorable[sl, None])
    membership = p[owners]
    support = degree.clamp(max=1)
    return (membership * support).sum(0), (
        membership * (good / degree.clamp_min(1))
    ).sum(0)


class MixingObjective:
    """Blockwise surrogate; no fine-node-by-part or full edge-by-part tensor."""

    def __init__(self, ref, chunk_size, k, device):
        self.ref = ref
        self.chunk = min(chunk_size, max(1, 2**20 // k))
        # Full solvers can keep index vectors on their GPU. Multilevel keeps fine
        # data on the CPU and transfers only the current block for recomputation.
        self.index_device = device if ref.mapping is None else torch.device("cpu")
        mapping = ref.mapping
        if ref.metric == "edge":
            favorable = ref.equal if ref.target == "homophily" else ~ref.equal
            self.multiplicity = None
            ends = ref.edges
            if mapping is not None:
                # Coalesce original edges once, retaining both known-edge and
                # favorable-edge multiplicity for each unordered supernode pair.
                count = int(mapping.max()) + 1
                a, b = mapping[ends]
                pair = np.minimum(a, b) * count + np.maximum(a, b)
                keys, inv, multiplicity = np.unique(
                    pair, return_inverse=True, return_counts=True
                )
                ends = np.stack((keys // count, keys % count))
                favorable = np.bincount(inv[favorable], minlength=len(keys))
                self.multiplicity = torch.as_tensor(
                    multiplicity, device=self.index_device
                )
            self.ends = torch.as_tensor(ends, device=self.index_device)
            self.good = torch.as_tensor(favorable, device=self.index_device)
        else:
            ptr, cols, favorable = ref.directed
            self.ptr = ptr
            self.rows = torch.as_tensor(
                np.repeat(np.arange(ref.n), np.diff(ptr)), device=self.index_device
            )
            self.neighbors = torch.as_tensor(
                cols if mapping is None else mapping[cols], device=self.index_device
            )
            self.owners = torch.as_tensor(
                np.arange(ref.n) if mapping is None else mapping,
                device=self.index_device,
            )
            self.good = torch.as_tensor(favorable, device=self.index_device)

    def __call__(self, p, soft=None):
        if soft is None:
            return self.shortfall(p)
        # Membership products at an unsupported one-hot part can have zero
        # derivative. Use the actual relaxed assignments for the backward pass,
        # preserving the exact rounded shortfall (and its worst part) in forward.
        with torch.no_grad():
            hard = self.shortfall(p)
        relaxed = self.shortfall(soft)
        return hard + (relaxed - relaxed.detach())

    def shortfall(self, p):
        total = p.new_zeros(p.shape[1])
        favorable = torch.zeros_like(total)
        contracted = self.ref.mapping is not None

        def reduce(fn, *args):
            # In a contracted run the autograd tape retains CPU views only.
            def block(p, *inputs):
                return fn(
                    p,
                    *(
                        item.to(p.device) if torch.is_tensor(item) else item
                        for item in inputs
                    ),
                )

            if torch.is_grad_enabled() and len(self.good) > self.chunk:
                return checkpoint(block, p, *args, use_reentrant=False)
            return block(p, *args)

        if self.ref.metric == "edge":
            for start in range(0, len(self.good), self.chunk):
                sl = slice(start, start + self.chunk)
                den, num = reduce(
                    _edge_mass,
                    self.ends[0, sl],
                    self.ends[1, sl],
                    self.good[sl],
                    self.multiplicity[sl] if self.multiplicity is not None else None,
                )
                total, favorable = total + den, favorable + num
        else:
            a, ptr = 0, self.ptr
            while a < self.ref.n:
                # Partition CSR rows by directed edge budget; an oversized hub
                # occupies one row and its edge reductions are themselves blocked.
                b = int(np.searchsorted(ptr, ptr[a] + self.chunk, side="right") - 1)
                b = min(self.ref.n, a + self.chunk, max(a + 1, b))
                sl = slice(ptr[a], ptr[b])
                den, num = reduce(
                    _node_mass,
                    self.owners[a:b],
                    self.rows[sl] - a,
                    self.neighbors[sl],
                    self.good[sl],
                    self.chunk,
                    contracted,
                )
                total, favorable = total + den, favorable + num
                a = b
        # Unsupported parts receive maximal loss. A zero numerator remains on the
        # computation graph so moving an eligible favorable edge can improve it.
        return 1 - favorable / total.clamp_min(1)
