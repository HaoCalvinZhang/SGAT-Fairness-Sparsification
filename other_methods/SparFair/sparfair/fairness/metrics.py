"""Hard (non-differentiable) fairness and utility metrics.

Everything here operates on the evaluation split only, and every routine drops
``y < 0`` (unlabeled) and ``S < 0`` (unknown group).  On FB100 roughly a fifth of
Penn94 has no gender recorded, so forgetting either mask silently produces
meaningless numbers -- that is the single most common mistake with this dataset.

Multiclass DP/EO are reduced two ways and both are reported: ``max`` over classes
is the headline (worst-case group gap) and ``mean`` is the secondary column.  For
binary problems the two reductions coincide with the textbook definitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

NOT_APPLICABLE = float("nan")


@dataclass
class GroupFairnessResult:
    """DP / EO / EOdds for one sensitive attribute."""

    kind: str
    name: str
    num_groups: int
    dp_max: float = NOT_APPLICABLE
    dp_mean: float = NOT_APPLICABLE
    eo_max: float = NOT_APPLICABLE
    eo_mean: float = NOT_APPLICABLE
    eodds_max: float = NOT_APPLICABLE
    eodds_mean: float = NOT_APPLICABLE
    acc_gap: float = NOT_APPLICABLE
    per_group_acc: list[float] = field(default_factory=list)
    per_group_f1: list[float] = field(default_factory=list)
    per_group_n: list[int] = field(default_factory=list)
    applicable: bool = False

    def to_dict(self, prefix: str) -> dict:
        payload = {
            f"{prefix}_kind": self.kind,
            f"{prefix}_name": self.name,
            f"{prefix}_num_groups": self.num_groups,
            f"{prefix}_applicable": self.applicable,
            f"dp_max_{prefix}": self.dp_max,
            f"dp_mean_{prefix}": self.dp_mean,
            f"eo_max_{prefix}": self.eo_max,
            f"eo_mean_{prefix}": self.eo_mean,
            f"eodds_max_{prefix}": self.eodds_max,
            f"eodds_mean_{prefix}": self.eodds_mean,
            f"acc_gap_{prefix}": self.acc_gap,
        }
        for index, value in enumerate(self.per_group_acc):
            payload[f"acc_{prefix}_g{index}"] = value
        for index, value in enumerate(self.per_group_f1):
            payload[f"f1_{prefix}_g{index}"] = value
        for index, value in enumerate(self.per_group_n):
            payload[f"n_{prefix}_g{index}"] = value
        return payload


@dataclass
class EvaluationResult:
    """Utility + fairness for one evaluation pass."""

    accuracy: float
    macro_f1: float
    auc_roc: float
    num_evaluated: int
    demographic: GroupFairnessResult | None = None
    structural: GroupFairnessResult | None = None
    if_consistency: float = NOT_APPLICABLE

    def to_dict(self) -> dict:
        payload = {
            "acc": self.accuracy,
            "macro_f1": self.macro_f1,
            "auc_roc": self.auc_roc,
            "num_evaluated": self.num_evaluated,
            "if_consistency": self.if_consistency,
        }
        if self.demographic is not None:
            payload.update(self.demographic.to_dict("dem"))
        if self.structural is not None:
            payload.update(self.structural.to_dict("str"))
        return payload


def _as_numpy(tensor: torch.Tensor) -> np.ndarray:
    return torch.as_tensor(tensor).detach().cpu().numpy()


def _reduce(values: list[float]) -> tuple[float, float]:
    """Return ``(max, mean)`` over per-class gaps, or NaN if none were usable."""

    finite = [value for value in values if np.isfinite(value)]
    if not finite:
        return NOT_APPLICABLE, NOT_APPLICABLE
    return float(np.max(finite)), float(np.mean(finite))


def _group_gap(rates: list[float]) -> float:
    """Max-minus-min across groups; NaN if fewer than two groups had support."""

    finite = [rate for rate in rates if np.isfinite(rate)]
    if len(finite) < 2:
        return NOT_APPLICABLE
    return float(np.max(finite) - np.min(finite))


def group_fairness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    num_classes: int,
    *,
    kind: str,
    name: str,
) -> GroupFairnessResult:
    """DP, EO, EOdds and per-group utility for one protected attribute."""

    known = groups >= 0
    y_true, y_pred, groups = y_true[known], y_pred[known], groups[known]
    present = np.unique(groups)
    result = GroupFairnessResult(
        kind=kind, name=name, num_groups=int(present.size)
    )
    if present.size < 2 or y_true.size == 0:
        return result

    dp_gaps: list[float] = []
    eo_gaps: list[float] = []
    eodds_gaps: list[float] = []

    for label in range(num_classes):
        # Demographic parity: P(Yhat = c | S = a).
        selection = [
            float((y_pred[groups == group] == label).mean())
            if int((groups == group).sum())
            else NOT_APPLICABLE
            for group in present
        ]
        dp_gaps.append(_group_gap(selection))

        # Equal opportunity: TPR for class c.
        tpr = []
        fpr = []
        for group in present:
            in_group = groups == group
            positives = in_group & (y_true == label)
            negatives = in_group & (y_true != label)
            tpr.append(
                float((y_pred[positives] == label).mean())
                if int(positives.sum())
                else NOT_APPLICABLE
            )
            fpr.append(
                float((y_pred[negatives] == label).mean())
                if int(negatives.sum())
                else NOT_APPLICABLE
            )
        tpr_gap = _group_gap(tpr)
        fpr_gap = _group_gap(fpr)
        eo_gaps.append(tpr_gap)
        if np.isfinite(tpr_gap) and np.isfinite(fpr_gap):
            eodds_gaps.append(tpr_gap + fpr_gap)
        else:
            eodds_gaps.append(NOT_APPLICABLE)

    result.dp_max, result.dp_mean = _reduce(dp_gaps)
    result.eo_max, result.eo_mean = _reduce(eo_gaps)
    result.eodds_max, result.eodds_mean = _reduce(eodds_gaps)

    accuracies: list[float] = []
    for group in present:
        in_group = groups == group
        count = int(in_group.sum())
        result.per_group_n.append(count)
        if count == 0:
            result.per_group_acc.append(NOT_APPLICABLE)
            result.per_group_f1.append(NOT_APPLICABLE)
            continue
        accuracy = float((y_true[in_group] == y_pred[in_group]).mean())
        result.per_group_acc.append(accuracy)
        accuracies.append(accuracy)
        result.per_group_f1.append(
            float(
                f1_score(
                    y_true[in_group], y_pred[in_group],
                    average="macro", zero_division=0,
                )
            )
        )
    result.acc_gap = _group_gap(accuracies)
    result.applicable = True
    return result


def _auc_roc(y_true: np.ndarray, scores: np.ndarray, num_classes: int) -> float:
    """Binary positive-class AUC, or macro one-vs-rest for multiclass."""

    observed = np.unique(y_true)
    if observed.size < 2:
        return NOT_APPLICABLE
    try:
        if num_classes == 2:
            return float(roc_auc_score(y_true, scores[:, 1]))
        # ``labels=`` keeps the column order aligned when a class is absent from
        # this split, which happens on small FB100 schools.
        return float(
            roc_auc_score(
                y_true, scores, multi_class="ovr", average="macro",
                labels=np.arange(num_classes),
            )
        )
    except ValueError:
        return NOT_APPLICABLE


def individual_fairness(
    probabilities: torch.Tensor,
    pairs: torch.Tensor,
) -> float:
    """Mean total-variation distance between similar nodes' predictions.

    ``pairs`` is ``[2, P]`` of (node, similar-neighbor) index pairs built from the
    original graph structure by :func:`similar_node_pairs`.  Lower is fairer.
    """

    if pairs.numel() == 0:
        return NOT_APPLICABLE
    left = probabilities[pairs[0]]
    right = probabilities[pairs[1]]
    return float(0.5 * (left - right).abs().sum(dim=1).mean())


def _exclusive_cumsum(values: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(values)
    out[1:] = torch.cumsum(values, dim=0)[:-1]
    return out


def _expand_neighbors(
    csr, nodes: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized segment gather: ``(node_repeated, neighbor)`` for every node."""

    degrees = csr.rowptr[nodes + 1] - csr.rowptr[nodes]
    total = int(degrees.sum())
    if total == 0:
        empty = torch.zeros(0, dtype=torch.long, device=nodes.device)
        return empty, empty
    repeated = torch.repeat_interleave(nodes, degrees)
    starts = torch.repeat_interleave(csr.rowptr[nodes], degrees)
    within = torch.arange(total, device=nodes.device) - torch.repeat_interleave(
        _exclusive_cumsum(degrees), degrees
    )
    return repeated, csr.edge_index[0][starts + within]


def similar_node_pairs(
    edge_index: torch.Tensor,
    num_nodes: int,
    *,
    topk: int = 10,
    candidate_fanout: int = 16,
    max_anchors: int | None = 50_000,
    seed: int = 0,
) -> torch.Tensor:
    """Top-k structurally similar local neighbors for every node.

    Implements the individual-fairness definition from the project brief: for
    each node find its top-k structurally similar *local* neighbors, then (in
    :func:`individual_fairness`) measure prediction disagreement over those pairs.

    Candidates come from a fanout-capped 2-hop expansion, and similarity is the
    cosine between adjacency rows, ``|N(v) cap N(w)| / sqrt(d_v d_w)``.  The
    common-neighbor count is read off the multiplicity of 2-paths ``v -> u -> w``
    in the expansion, which makes the whole routine vectorized -- the cost is
    bounded by ``anchors * fanout^2`` rather than by the hub degrees.

    Computed on the **original** graph and cached by the caller, so the pair set
    is identical across sparsity ratios and the metric stays comparable.
    """

    from ..graph import build_csr, csr_fanout_mask

    edge_index = torch.as_tensor(edge_index, dtype=torch.long)
    num_nodes = int(num_nodes)
    empty = torch.zeros((2, 0), dtype=torch.long)
    if edge_index.numel() == 0:
        return empty

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    true_degrees = torch.bincount(edge_index[1], minlength=num_nodes).clamp(min=1).float()

    full_csr = build_csr(edge_index, num_nodes)
    mask = csr_fanout_mask(full_csr, candidate_fanout, generator=generator)
    csr = build_csr(full_csr.edge_index[:, mask], num_nodes)

    anchors = torch.arange(num_nodes)
    anchors = anchors[(csr.rowptr[1:] - csr.rowptr[:-1]) > 0]
    if max_anchors is not None and anchors.numel() > int(max_anchors):
        chosen = torch.randperm(anchors.numel(), generator=generator)[: int(max_anchors)]
        anchors = anchors[chosen].sort().values
    if anchors.numel() == 0:
        return empty

    # Two-hop expansion: v -> u -> w.
    anchor_rep, hop1 = _expand_neighbors(csr, anchors)
    if hop1.numel() == 0:
        return empty
    hop1_rep, hop2 = _expand_neighbors(csr, hop1)
    if hop2.numel() == 0:
        return empty
    # ``_expand_neighbors`` repeats its input in order, so mapping each level-2
    # entry back to its anchor is the same repeat applied to ``anchor_rep``.
    degrees_hop1 = csr.rowptr[hop1 + 1] - csr.rowptr[hop1]
    source = torch.repeat_interleave(anchor_rep, degrees_hop1)

    keep = source != hop2
    source, target = source[keep], hop2[keep]
    if source.numel() == 0:
        return empty

    # Multiplicity of (v, w) over 2-paths == number of shared neighbours found.
    keys = source * num_nodes + target
    unique_keys, counts = torch.unique(keys, return_counts=True)
    pair_source = unique_keys // num_nodes
    pair_target = unique_keys % num_nodes
    similarity = counts.float() / torch.sqrt(
        true_degrees[pair_source] * true_degrees[pair_target]
    )

    # Top-k per source: order by (source asc, similarity desc) and rank within
    # each source segment.
    by_similarity = torch.argsort(similarity, descending=True, stable=True)
    grouped = by_similarity[torch.argsort(pair_source[by_similarity], stable=True)]
    group_counts = torch.bincount(pair_source, minlength=num_nodes)
    starts = _exclusive_cumsum(group_counts)
    positions = torch.arange(grouped.numel())
    ranks = torch.empty_like(positions)
    ranks[grouped] = positions - starts[pair_source[grouped]]

    selected = ranks < int(topk)
    return torch.stack((pair_source[selected], pair_target[selected]), dim=0)


def multilabel_group_fairness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    *,
    kind: str,
    name: str,
) -> GroupFairnessResult:
    """DP / EO / EOdds for multi-label targets, averaged over tasks.

    Each task is an independent binary problem, so the per-class machinery is
    reused per task and the gaps are then reduced across tasks.  ``NaN`` entries
    in ``y_true`` mark unobserved (task, node) pairs and are dropped per task.
    """

    known = groups >= 0
    y_true, y_pred, groups = y_true[known], y_pred[known], groups[known]
    present = np.unique(groups)
    result = GroupFairnessResult(kind=kind, name=name, num_groups=int(present.size))
    if present.size < 2 or y_true.size == 0:
        return result

    dp_gaps, eo_gaps, eodds_gaps = [], [], []
    for task in range(y_true.shape[1]):
        observed = np.isfinite(y_true[:, task]) & (y_true[:, task] >= 0)
        if observed.sum() == 0:
            continue
        task_truth = y_true[observed, task].astype(np.int64)
        task_pred = y_pred[observed, task].astype(np.int64)
        task_groups = groups[observed]
        if np.unique(task_groups).size < 2:
            continue
        per_task = group_fairness(
            task_truth, task_pred, task_groups, 2, kind=kind, name=name
        )
        dp_gaps.append(per_task.dp_max)
        eo_gaps.append(per_task.eo_max)
        eodds_gaps.append(per_task.eodds_max)

    result.dp_max, result.dp_mean = _reduce(dp_gaps)
    result.eo_max, result.eo_mean = _reduce(eo_gaps)
    result.eodds_max, result.eodds_mean = _reduce(eodds_gaps)

    accuracies = []
    for group in present:
        in_group = groups == group
        result.per_group_n.append(int(in_group.sum()))
        observed = np.isfinite(y_true[in_group]) & (y_true[in_group] >= 0)
        if observed.sum() == 0:
            result.per_group_acc.append(NOT_APPLICABLE)
            result.per_group_f1.append(NOT_APPLICABLE)
            continue
        truth = y_true[in_group][observed].astype(np.int64)
        prediction = y_pred[in_group][observed].astype(np.int64)
        accuracy = float((truth == prediction).mean())
        result.per_group_acc.append(accuracy)
        accuracies.append(accuracy)
        result.per_group_f1.append(
            float(f1_score(truth, prediction, average="macro", zero_division=0))
        )
    result.acc_gap = _group_gap(accuracies)
    result.applicable = True
    return result


def _evaluate_multilabel(
    *,
    logits: torch.Tensor,
    y: torch.Tensor,
    index: torch.Tensor,
    demographic,
    structural,
    if_pairs: torch.Tensor | None,
) -> EvaluationResult:
    """Metric suite for multi-label targets (ogbn-proteins).

    Each column is an independent binary task: the headline number is the
    per-task macro ROC-AUC that OGB's leaderboard uses, and ``acc`` is the
    element-wise accuracy at a 0.5 threshold.
    """

    index = torch.as_tensor(index, dtype=torch.long)
    truth = _as_numpy(torch.as_tensor(y)[index]).astype(float)
    scores = _as_numpy(torch.sigmoid(logits[index].detach().float()))
    prediction = (scores >= 0.5).astype(np.int64)

    observed = np.isfinite(truth) & (truth >= 0)
    accuracy = (
        float((truth[observed] == prediction[observed]).mean())
        if observed.any()
        else NOT_APPLICABLE
    )

    aucs, f1_truth, f1_pred = [], [], []
    for task in range(truth.shape[1]):
        mask = observed[:, task]
        task_truth = truth[mask, task]
        if task_truth.size == 0 or np.unique(task_truth).size < 2:
            continue
        aucs.append(float(roc_auc_score(task_truth, scores[mask, task])))
        f1_truth.append(task_truth.astype(np.int64))
        f1_pred.append(prediction[mask, task])

    result = EvaluationResult(
        accuracy=accuracy,
        macro_f1=(
            float(
                f1_score(
                    np.concatenate(f1_truth), np.concatenate(f1_pred),
                    average="macro", zero_division=0,
                )
            )
            if f1_truth
            else NOT_APPLICABLE
        ),
        auc_roc=float(np.mean(aucs)) if aucs else NOT_APPLICABLE,
        num_evaluated=int(index.numel()),
    )

    for attribute, slot in ((demographic, "demographic"), (structural, "structural")):
        if attribute is None:
            continue
        setattr(
            result,
            slot,
            multilabel_group_fairness(
                truth, prediction, _as_numpy(attribute.values[index]),
                kind=attribute.kind, name=attribute.name,
            ),
        )

    if if_pairs is not None:
        # Sigmoid outputs are per-task Bernoulli parameters, so compare them
        # directly rather than treating the row as one distribution.
        probabilities = torch.sigmoid(logits.detach().float())
        result.if_consistency = (
            float(
                (probabilities[if_pairs[0]] - probabilities[if_pairs[1]])
                .abs()
                .mean()
            )
            if if_pairs.numel()
            else NOT_APPLICABLE
        )
    return result


def evaluate(
    *,
    logits: torch.Tensor,
    y: torch.Tensor,
    index: torch.Tensor,
    num_classes: int,
    demographic=None,
    structural=None,
    if_pairs: torch.Tensor | None = None,
    multilabel: bool = False,
) -> EvaluationResult:
    """Full metric suite on one split.

    ``logits`` and ``y`` are full-graph tensors; ``index`` selects the split.
    ``if_consistency`` is measured over all nodes, not only the split, because
    individual fairness is a property of the whole prediction field.
    """

    if multilabel:
        return _evaluate_multilabel(
            logits=logits, y=y, index=index, demographic=demographic,
            structural=structural, if_pairs=if_pairs,
        )

    index = torch.as_tensor(index, dtype=torch.long)
    y_all = torch.as_tensor(y).reshape(-1)
    probabilities = torch.softmax(logits.detach().float(), dim=-1)

    labeled = index[y_all[index] >= 0]
    y_true = _as_numpy(y_all[labeled])
    y_pred = _as_numpy(logits[labeled].argmax(dim=-1))
    scores = _as_numpy(probabilities[labeled])

    accuracy = float((y_true == y_pred).mean()) if y_true.size else NOT_APPLICABLE
    macro_f1 = (
        float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        if y_true.size
        else NOT_APPLICABLE
    )

    result = EvaluationResult(
        accuracy=accuracy,
        macro_f1=macro_f1,
        auc_roc=_auc_roc(y_true, scores, num_classes) if y_true.size else NOT_APPLICABLE,
        num_evaluated=int(labeled.numel()),
    )

    for attribute, slot in ((demographic, "demographic"), (structural, "structural")):
        if attribute is None:
            continue
        groups = _as_numpy(attribute.values[labeled])
        setattr(
            result,
            slot,
            group_fairness(
                y_true, y_pred, groups, num_classes,
                kind=attribute.kind, name=attribute.name,
            ),
        )

    if if_pairs is not None:
        result.if_consistency = individual_fairness(probabilities, if_pairs)
    return result
