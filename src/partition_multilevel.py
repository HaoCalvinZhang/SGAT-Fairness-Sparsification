"""Experimental learned quotient partition followed by a capacity- and quota-aware lift.

Contraction and lifting run on host CSR. Only the bounded quotient enters the K-way
neural model. Every fine-graph metric is recomputed from original induced edges.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .partition_audit import capacities, constraint_rank, hard_audit


def _match(edges, weight, mass, groups, cap, target, rng):
    """Greedy heavy-edge matching within groups, then pair unmatched group members."""
    n = len(mass)
    mate = np.full(n, -1, dtype=np.int64)
    # Stable random tie-breaking is independent of model initialization.
    tie = rng.permutation(len(weight))
    order = tie[np.argsort(-weight[tie], kind="stable")]
    needed = n - target
    joined = 0
    for i in order:
        u, v = edges[:, i]
        if (
            mate[u] < 0
            and mate[v] < 0
            and groups[u] == groups[v]
            and mass[u] + mass[v] <= cap
        ):
            mate[u], mate[v] = v, u
            joined += 1
            if joined == needed:
                break
    structural = joined
    if joined < needed:
        leftover = np.flatnonzero(mate < 0)
        order = leftover[np.lexsort((leftover, mass[leftover], groups[leftover]))]
        i = 0
        while i + 1 < len(order) and joined < needed:
            a, b = order[i : i + 2]
            if groups[a] == groups[b] and mass[a] + mass[b] <= cap:
                mate[a], mate[b] = b, a
                joined += 1
                i += 2
            else:
                i += 1
    index = np.arange(n)
    representatives = np.minimum(index, np.where(mate >= 0, mate, index))
    _, mapping = np.unique(representatives, return_inverse=True)
    return mapping, structural, joined - structural


def quotient(g, ref, cfg):
    limit = cfg.coarse_nodes
    if limit < cfg.parts:
        raise ValueError("--coarse-nodes must be at least --parts")
    target = min(g.n, limit)
    # A coarse vertex should fit in a fine part, while permitting partial matching
    # and small strata that cannot be paired evenly.
    bound = min(
        int(min(capacities(g.n, cfg.parts))), max(2, 4 * int(np.ceil(g.n / target)))
    )
    mapping = np.arange(g.n)
    mass = np.ones(g.n, dtype=np.int64)
    groups = g.group.numpy()
    edges = ref.edges
    weight = np.ones(g.m, dtype=np.int64)
    levels = []
    rng = np.random.default_rng(int(cfg.seed) + 731)
    while len(mass) > limit:
        step, matched, fallback = _match(
            edges, weight, mass, groups, bound, target, rng
        )
        count = int(step.max()) + 1
        if count == len(mass):
            raise ValueError(
                "coarse target conflicts with group-preserving contraction or capacity cap; raise --coarse-nodes"
            )
        representative = np.unique(step, return_index=True)[1]
        mass = np.bincount(step, weights=mass, minlength=count).astype(np.int64)
        groups = groups[representative]
        mapping = step[mapping]
        a, b = step[edges]
        cross = a != b
        key = np.minimum(a[cross], b[cross]) * count + np.maximum(a[cross], b[cross])
        pairs, inv = np.unique(key, return_inverse=True)
        weight = np.bincount(inv, weights=weight[cross]).astype(np.int64)
        edges = np.stack((pairs // count, pairs % count))
        levels.append(
            {
                "nodes": count,
                "edges": len(pairs),
                "adjacent_pairs": matched,
                "nonadjacent_pairs": fallback,
            }
        )
    n = len(mass)
    # Weighted feature centroids plus the sizes and internal/crossing edge counts
    # communicate contraction statistics to the coarse scorer.
    features = np.zeros((n, g.x.shape[1]), dtype=np.float32)
    np.add.at(features, mapping, g.x.numpy())
    features /= mass[:, None]
    u, v = ref.edges
    cu, cv = mapping[u], mapping[v]
    internal = np.bincount(cu[cu == cv], minlength=n)
    outer_degree = np.bincount(edges.ravel(), weights=np.tile(weight, 2), minlength=n)
    features = np.column_stack(
        (features, np.log1p(mass), np.log1p(internal), np.log1p(outer_degree))
    ).astype(np.float32)
    coarse = SimpleNamespace(
        n=n,
        m=edges.shape[1],
        edges=torch.from_numpy(edges.copy()),
        group=torch.from_numpy(groups.copy()),
        x=torch.from_numpy(features),
        multiplicity=torch.from_numpy(weight.astype(np.float32)),
    )
    info = {
        "levels": levels,
        "coarse_nodes": n,
        "coarse_edges": coarse.m,
        "coarse_mass_cap": bound,
        "max_mass": int(mass.max()),
        "internal_edges_before_fit": int(internal.sum()),
        "coarse_cross_edge_mass": int(weight.sum()),
    }
    return coarse, mapping, mass, internal, info


def lift(ref, mapping, coarse_owner, k, candidate_parts):
    """Keep as many coarse labels as quotas allow; place overflow by neighbor votes."""
    if candidate_parts < 1:
        raise ValueError("--candidate-parts must be positive")
    group_names, group = np.unique(ref.group, return_inverse=True)
    quota = np.zeros((len(group_names), k), dtype=np.int64)
    # Equivalent to assigning consecutive part IDs across sorted groups.
    np.add.at(quota, (np.sort(group), np.arange(ref.n) % k), 1)
    remaining = quota.copy()
    home = coarse_owner[mapping]
    u, v = ref.edges
    internal = home[u] == home[v]
    same_degree = np.bincount(u[internal], minlength=ref.n) + np.bincount(
        v[internal], minlength=ref.n
    )
    order = np.lexsort((np.arange(ref.n), -same_degree))
    owners = np.full(ref.n, -1, dtype=np.int64)
    for i in order:
        g, p = group[i], home[i]
        if remaining[g, p]:
            owners[i] = p
            remaining[g, p] -= 1
    overflow = np.flatnonzero(owners < 0)
    order = overflow[np.argsort(-ref.degree[overflow], kind="stable")]
    # Each stratum visits at most K exhausted fallback destinations over the run.
    fallback = np.zeros(len(group_names), dtype=np.int64)
    fallback_placements = 0
    for i in order:
        g = group[i]
        row = ref.csr.indices[ref.csr.indptr[i] : ref.csr.indptr[i + 1]]
        votes = owners[row]
        labels, counts = np.unique(votes[votes >= 0], return_counts=True)
        # Only score bounded neighbor candidates. Always include an underfilled part.
        ranking = np.lexsort((labels, -counts))[:candidate_parts]
        choices = labels[ranking]
        feasible = choices[remaining[g, choices] > 0]
        if feasible.size:
            dest = feasible[0]
        else:
            while remaining[g, fallback[g]] == 0:
                fallback[g] += 1
            dest = fallback[g]
            fallback_placements += 1
        owners[i] = dest
        remaining[g, dest] -= 1
    if remaining.any() or (owners < 0).any():
        raise RuntimeError("quota-lift failed to assign every vertex")
    return owners, {
        "overflow": len(overflow),
        "fallback_placements": fallback_placements,
        "candidate_parts": candidate_parts,
        "hard_quotas": "cyclic within fixed original groups, including unknown",
    }


def multilevel(g, ref, cap, cfg, device, emit, train, guard):
    import copy

    from .partition_audit import Reference

    coarse, mapping, mass, internal, info = quotient(g, ref, cfg)
    out = Path(cfg.out)
    cc = copy.copy(cfg)
    cc.method = "learned"
    cc.out = out / "coarse"
    cc.out.mkdir(exist_ok=True)
    if ref.mixing is not None:
        # Evaluate original eligible edge and node contributions through quotient
        # memberships, including edges contracted inside a supernode.
        coarse.mixing_reference = ref.mixing.contracted(mapping)
    cr = Reference.build(coarse, cc)
    estimated = guard(coarse, cc, device)

    constrained = ref.mixing is not None or any(
        getattr(cfg, key, None) is not None
        for key in ("max_cut", "min_group_retention")
    )

    def fine_audit(owner):
        fine, _ = lift(ref, mapping, owner, cfg.parts, cfg.candidate_parts)
        return hard_audit(ref, fine, cfg.parts, cfg, details=False)

    if constrained:
        # Bounds apply on the original graph. The quotient teacher still optimizes
        # quotient structure; the epoch ranking lifts and audits every candidate.
        import hashlib

        sig = hashlib.sha256()
        for a in (mapping, ref.edges, ref.group):
            sig.update(memoryview(np.ascontiguousarray(a).reshape(-1)).cast("B"))
        sig.update(
            repr(
                (
                    getattr(cfg, "max_cut", None),
                    getattr(cfg, "min_group_retention", None),
                    cfg.candidate_parts,
                )
            ).encode()
        )
        cc.selection_graph_hash = sig.hexdigest()
        cc.max_cut = cc.min_group_retention = None
        cc.min_part_mixing = None
        if ref.mixing is not None:
            sig.update(repr(getattr(cfg, "min_part_mixing", None)).encode())
            cc.selection_graph_hash = sig.hexdigest()

    def coarse_frame(epoch, metrics, decision):
        # A coarse assignment has a different vertex universe. Report stage explicitly;
        # the final fine replay uses only original vertex IDs.
        if constrained:
            emit(epoch, dict(stage="fine_lift", **metrics), None)
        else:
            emit(
                epoch,
                dict(
                    stage="quotient", **{"coarse_" + k: v for k, v in metrics.items()}
                ),
                None,
            )

    owner, training = train(
        coarse,
        cr,
        capacities(coarse.n, cfg.parts),
        cc,
        device,
        coarse_frame,
        fine_audit if constrained else None,
    )
    fine, lift_info = lift(ref, mapping, owner, cfg.parts, cfg.candidate_parts)
    rng = np.random.default_rng(cfg.seed + 8741)
    accepted = 0
    if cfg.refine_steps:
        value = constraint_rank(hard_audit(ref, fine, cfg.parts, cfg, details=False))
        order = np.argsort(ref.group, kind="stable")
        group = ref.group[order]
        _, starts, sizes = np.unique(group, return_index=True, return_counts=True)
        eligible = np.flatnonzero(sizes >= 2)
        for _ in range(cfg.refine_steps):
            if not eligible.size:
                break
            j = rng.choice(eligible)
            a, b = order[starts[j] + rng.choice(sizes[j], 2, replace=False)]
            if fine[a] == fine[b]:
                continue
            fine[a], fine[b] = fine[b], fine[a]
            score = constraint_rank(
                hard_audit(ref, fine, cfg.parts, cfg, details=False)
            )
            if score < value:
                value = score
                accepted += 1
            else:
                fine[a], fine[b] = fine[b], fine[a]
    np.savez(
        out / "quotient.npz",
        fine_to_coarse=mapping,
        coarse_mass=mass,
        internal_edges=internal,
        coarse_edges=coarse.edges.numpy(),
        coarse_edge_multiplicity=coarse.multiplicity.numpy(),
        coarse_owners=owner,
    )
    return fine, dict(
        backend="learned group-preserving quotient with quota lift",
        coarse_model=training,
        selection_graph="lifted original graph" if constrained else "quotient",
        coarse_directory="coarse",
        estimated_coarse_neural_bytes=estimated,
        coarse_objective=(
            "simple quotient induced discrepancies; attribute mixing uses original eligible edges "
            "and vertices under quotient memberships; crossing multiplicities weight decoder messages"
            if ref.mixing is not None
            else "simple quotient induced discrepancies; crossing multiplicities weight decoder messages"
        ),
        refinement_attempts=cfg.refine_steps,
        refinement_accepted=accepted,
        **info,
        **lift_info,
    )
