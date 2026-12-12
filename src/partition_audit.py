"""Independent CPU audit of induced partitions and cached graph statistics."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .partition_mixing import MixingReference


def capacities(n, k):
    if not 2 <= k <= n:
        raise ValueError("parts must be between two and the vertex count")
    return n // k + (np.arange(k) < n % k).astype(np.int64)


def triangles(csr, limit):
    """Orient by (degree, ID). Intersect sorted forward lists in C via NumPy."""
    n = csr.shape[0]
    degree = np.diff(csr.indptr)
    order = np.lexsort((np.arange(n), degree))
    rank = np.empty_like(order)
    rank[order] = np.arange(n)
    forward = []
    for i in range(n):
        row = csr.indices[csr.indptr[i] : csr.indptr[i + 1]]
        forward.append(row[rank[row] > rank[i]])
    blocks = []
    count = 0
    for u, nbr in enumerate(forward):
        for v in nbr:
            if not len(forward[v]):
                continue
            common = np.intersect1d(nbr, forward[v], assume_unique=True)
            if not len(common):
                continue
            count += len(common)
            if count > limit:
                raise ValueError(
                    "exact triangle cap exceeded; choose --cluster-mode off --w-cluster 0 or raise --triangle-limit"
                )
            blocks.append(
                np.stack((np.full_like(common, u), np.full_like(common, v), common))
            )
    return (
        np.concatenate(blocks, axis=1).astype(np.int64)
        if blocks
        else np.empty((3, 0), dtype=np.int64)
    )


def clustering(degree, tri):
    counts = np.bincount(tri.ravel(), minlength=len(degree))
    return 2.0 * counts / np.maximum(degree.astype(float) * (degree - 1), 1.0)


class EmpiricalReference:
    """Integrate the fixed reference quantile once; each local audit sorts only its part."""

    def __init__(self, data):
        self.values = np.sort(data)
        self.prefix = np.r_[0.0, self.values.cumsum(dtype=float)] / len(data)

    def integral(self, p):
        scaled = p * len(self.values)
        i = np.minimum(scaled.astype(np.int64), len(self.values) - 1)
        return self.prefix[i] + (scaled - i) * self.values[i] / len(self.values)

    def distance(self, data):
        x = np.sort(data)
        boundaries = np.arange(len(x) + 1, dtype=float) / len(x)
        lower, upper = boundaries[:-1], boundaries[1:]
        pivot = np.clip(
            np.searchsorted(self.values, x, side="right") / len(self.values),
            lower,
            upper,
        )
        areas = self.integral(boundaries)
        return max(
            0.0,
            float(
                (
                    x * (2 * pivot - lower - upper)
                    + areas[1:]
                    + areas[:-1]
                    - 2 * self.integral(pivot)
                ).sum()
            ),
        )


@dataclass
class Reference:
    n: int
    edges: np.ndarray
    group: np.ndarray
    names: np.ndarray
    pair: np.ndarray
    csr: csr_matrix
    degree: np.ndarray
    tri: np.ndarray | None
    cluster: np.ndarray | None
    mixing: MixingReference | None = None

    @cached_property
    def degree_reference(self):
        return EmpiricalReference(self.degree / max(self.n - 1, 1))

    @cached_property
    def cluster_reference(self):
        return EmpiricalReference(self.cluster)

    @classmethod
    def build(cls, g, cfg):
        n = g.n
        mixing = MixingReference.build(g, cfg)
        edges = g.edges.detach().cpu().numpy()
        u, v = edges
        csr = csr_matrix(
            (np.ones(2 * len(u), dtype=np.int8), (np.r_[u, v], np.r_[v, u])),
            shape=(n, n),
        )
        csr.sort_indices()
        degree = np.diff(csr.indptr).astype(np.int64)
        # Compress only observed pair types. A missing endpoint excludes that edge.
        group = g.group.detach().cpu().numpy().copy()
        known = group >= 0
        names, group[known] = np.unique(group[known], return_inverse=True)
        pair = np.full(len(u), -1, dtype=np.int64)
        ok = known[u] & known[v]
        a, b = group[u[ok]], group[v[ok]]
        pair[ok] = np.unique(
            np.minimum(a, b) * len(names) + np.maximum(a, b), return_inverse=True
        )[1]
        mode = getattr(cfg, "cluster_mode", "exact")
        if mode not in ("exact", "off") or (mode == "off" and cfg.w_cluster):
            raise ValueError("--cluster-mode off requires --w-cluster 0")
        tri = None
        if mode == "exact":
            parallel = None
            if len(u) >= 25000:
                try:
                    from .partition_triangles import enumerate_parallel as parallel
                except ImportError:
                    pass
            tri = (
                parallel(
                    edges, degree, cfg.triangle_limit, getattr(cfg, "threads", None)
                )
                if parallel
                else triangles(csr, cfg.triangle_limit)
            )
        return cls(
            n,
            edges,
            group,
            names,
            pair,
            csr,
            degree,
            tri,
            clustering(degree, tri) if tri is not None else None,
            mixing,
        )


def _aggregate(values, gamma):
    return float((1 - gamma) * np.mean(values) + gamma * np.max(values))


def score(terms, cfg):
    result = 0.0
    for key in (
        "node",
        "edge",
        "degree",
        "cluster",
        "cut",
        "retention",
        "edge_balance",
    ):
        w = getattr(cfg, "w_" + key, 0.0)
        if w and terms[key] is None:
            raise ValueError(f"positive w_{key} has no eligible support")
        if w:
            result += w * terms[key]
    if getattr(cfg, "mixing_target", "off") != "off":
        result += getattr(cfg, "w_mixing", 1.0) * terms["mixing"]
    return float(result)


def constraint_rank(audit):
    """Prefer feasibility, then smallest maximum fraction violation, then hard loss."""
    return audit.get("constraint_violation", 0.0), audit["loss"]


def constraint_report(cut, rates, cfg, mixing=None):
    bounds = {}
    max_cut = getattr(cfg, "max_cut", None)
    if max_cut is not None:
        if cut is None:
            raise ValueError("--max-cut requires a graph with at least one edge")
        bounds["max_cut"] = max(0.0, cut - max_cut)
    floor = getattr(cfg, "min_group_retention", None)
    if floor is not None:
        if not rates or any(value is None for value in rates.values()):
            raise ValueError(
                "--min-group-retention needs original nonisolated vertices in each observed group"
            )
        bounds["min_group_retention"] = max(0.0, floor - min(rates.values()))
    mixing_floor = getattr(cfg, "min_part_mixing", None)
    if mixing_floor is not None:
        if mixing is None:
            raise ValueError("--min-part-mixing requires an active mixing target")
        bounds["min_part_mixing"] = max(0.0, mixing_floor - mixing["mixing_worst_rate"])
    if not bounds:
        return {}
    violation = max(bounds.values())
    return {
        "constraint_violations": bounds,
        "constraint_violation": violation,
        "constraints_satisfied": violation == 0.0,
    }


def hard_audit(ref, owners, k, cfg, *, details=True):
    """Audit induced edges and optional mixing of the explicitly selected attribute."""
    owners = np.asarray(owners, dtype=np.int64)
    if owners.shape != (ref.n,) or np.any(owners < 0) or np.any(owners >= k):
        raise ValueError("invalid owner vector")
    sizes = np.bincount(owners, minlength=k)
    if np.any(sizes == 0):
        raise ValueError("hard audit requires nonempty parts")
    u, v = ref.edges
    kept = owners[u] == owners[v]
    ku, kv = u[kept], v[kept]
    deg = np.bincount(ku, minlength=ref.n) + np.bincount(kv, minlength=ref.n)
    known = ref.group >= 0
    n_groups = len(ref.names)
    n_pairs = int(ref.pair.max(initial=-1)) + 1
    edge_counts = np.bincount(owners[ku], minlength=k)
    node_hist = np.bincount(
        owners[known] * n_groups + ref.group[known], minlength=k * n_groups
    ).reshape(k, n_groups)
    ok = kept & (ref.pair >= 0)
    edge_hist = np.bincount(
        owners[u[ok]] * n_pairs + ref.pair[ok], minlength=k * n_pairs
    ).reshape(k, n_pairs)

    def discrepancies(hist, population):
        if not population.size:
            return None
        count = hist.sum(1)
        tv = 0.5 * np.abs(
            hist / np.maximum(count[:, None], 1) - population / population.sum()
        ).sum(1)
        return np.where(count > 0, tv, 1.0)  # missing denominator: penalty + flag

    node = discrepancies(node_hist, np.bincount(ref.group[known]))
    edge = discrepancies(edge_hist, np.bincount(ref.pair[ref.pair >= 0]))
    order = np.argsort(owners, kind="stable")
    parts = np.split(order, np.cumsum(sizes)[:-1])
    degree = [
        ref.degree_reference.distance(deg[ids] / max(len(ids) - 1, 1)) for ids in parts
    ]
    cluster = None
    if ref.tri is not None:
        a, b, c = ref.tri
        alive = (owners[a] == owners[b]) & (owners[a] == owners[c])
        coef = clustering(deg, ref.tri[:, alive])
        cluster = [ref.cluster_reference.distance(coef[ids]) for ids in parts]
    eligible = known & (ref.degree > 0)
    rates, losses, support = {}, {}, {}
    for i, name in enumerate(ref.names):
        ix = eligible & (ref.group == i)
        key = str(name)
        support[key] = int(ix.sum())
        rates[key] = float(np.mean(deg[ix] / ref.degree[ix])) if ix.any() else None
        losses[key] = float(np.mean(deg[ix] == 0)) if ix.any() else None
    available = [x for x in rates.values() if x is not None]
    retention = (
        max(available) - min(available)
        if len(available) >= 2 and len(available) == len(rates)
        else None
    )
    local = {"node": node, "edge": edge, "degree": degree, "cluster": cluster}
    terms = {
        key: _aggregate(val, cfg.gamma) if val is not None else None
        for key, val in local.items()
    }
    terms.update(
        cut=float((~kept).mean()) if len(kept) else None,
        retention=retention,
        edge_balance=float(
            0.5 * np.abs(edge_counts / max(1, kept.sum()) - sizes / ref.n).sum()
        )
        if kept.any()
        else None,
    )
    mixing = ref.mixing.hard(owners, k, cfg.gamma) if ref.mixing is not None else None
    if mixing is not None:
        terms.update(mixing)
    terms.update(constraint_report(terms["cut"], rates, cfg, mixing))
    terms["loss"] = score(terms, cfg)
    terms["kept"] = int(kept.sum())
    if details:
        internal = csr_matrix(
            (np.ones(2 * len(ku), dtype=np.int8), (np.r_[ku, kv], np.r_[kv, ku])),
            shape=(ref.n, ref.n),
        )
        _, comp = connected_components(internal, directed=False)
        components = np.bincount(
            owners[np.unique(comp, return_index=True)[1]], minlength=k
        )
        terms.update(
            sizes=sizes.tolist(),
            edge_counts=edge_counts.tolist(),
            cut_count=int((~kept).sum()),
            components=components.tolist(),
            original_isolates=int((ref.degree == 0).sum()),
            new_isolates=int(((deg == 0) & (ref.degree > 0)).sum()),
            retention_by_group=rates,
            retention_support=support,
            lost_all_by_group=losses,
            edgeless_parts=(edge_counts == 0).tolist(),
            degree_below_two=[float((deg[ix] < 2).mean()) for ix in parts],
            mean_internal_degree=[float(deg[ix].mean()) for ix in parts],
            node_support=node_hist.sum(1).tolist(),
            edge_pair_support=edge_hist.sum(1).tolist(),
            per_part={
                key: np.asarray(val).tolist() if val is not None else None
                for key, val in local.items()
            },
            unavailable={
                key: (
                    "clustering disabled"
                    if key == "cluster"
                    else "insufficient group or edge support"
                )
                for key, val in terms.items()
                if val is None
            },
        )
        if mixing is not None:
            terms["per_part"]["mixing"] = [
                row["shortfall"] for row in mixing["mixing_audit"]["per_part"]
            ]
    return terms
