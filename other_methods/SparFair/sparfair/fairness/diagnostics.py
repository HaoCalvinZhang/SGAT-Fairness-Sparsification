"""Instruments against the two ways a fairness result can be misleading.

**R1 -- fairness from degradation.** FS-GNN observed that fairness gaps shrink at
high sparsity partly because the predictions themselves degrade: a model that
predicts more uniformly mechanically has smaller group gaps.  Reporting accuracy
beside fairness is necessary but not sufficient, so every run also scores two
*trivial* predictors on the same split.  Their fairness is the floor any
degenerate model drifts toward, which turns "is this gap real?" into a check
rather than an argument.

**R5 -- structural leakage.** Removing the protected column from ``x`` does not
stop the graph from encoding it, and that is exactly the channel sparsification
acts on.  The leakage probe measures how well S can be recovered from
``(x, edge_index)``, on the original graph and on each sparsified one.  A falling
probe AUC under sparsification is direct mechanistic evidence, not a correlation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import GCNConv

from .metrics import GroupFairnessResult, group_fairness


@dataclass
class FairnessFloor:
    """Fairness of the trivial predictors on this split."""

    majority_dp_max: float
    majority_eo_max: float
    majority_accuracy: float
    prior_dp_max: float
    prior_eo_max: float
    prior_accuracy: float

    def to_dict(self, prefix: str = "floor") -> dict:
        return {
            f"{prefix}_majority_dp_max": self.majority_dp_max,
            f"{prefix}_majority_eo_max": self.majority_eo_max,
            f"{prefix}_majority_acc": self.majority_accuracy,
            f"{prefix}_prior_dp_max": self.prior_dp_max,
            f"{prefix}_prior_eo_max": self.prior_eo_max,
            f"{prefix}_prior_acc": self.prior_accuracy,
        }


def _trivial_result(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    num_classes: int,
) -> GroupFairnessResult:
    return group_fairness(
        y_true, y_pred, groups, num_classes, kind="trivial", name="trivial"
    )


def fairness_floor(
    *,
    y: torch.Tensor,
    index: torch.Tensor,
    groups: torch.Tensor,
    num_classes: int,
    seed: int = 0,
) -> FairnessFloor:
    """Score the constant-majority and label-prior-random predictors.

    A run whose measured fairness sits at this floor while its accuracy sits
    below the baseline has not become fairer; it has stopped predicting.
    """

    index = torch.as_tensor(index, dtype=torch.long)
    y_all = torch.as_tensor(y).reshape(-1)
    labeled = index[y_all[index] >= 0]
    y_true = y_all[labeled].cpu().numpy()
    group_values = groups[labeled].cpu().numpy()

    if y_true.size == 0:
        nan = float("nan")
        return FairnessFloor(nan, nan, nan, nan, nan, nan)

    counts = np.bincount(y_true, minlength=num_classes)
    majority = int(counts.argmax())
    majority_prediction = np.full_like(y_true, majority)
    majority_result = _trivial_result(
        y_true, majority_prediction, group_values, num_classes
    )

    rng = np.random.default_rng(int(seed))
    prior = counts / counts.sum()
    prior_prediction = rng.choice(num_classes, size=y_true.size, p=prior)
    prior_result = _trivial_result(y_true, prior_prediction, group_values, num_classes)

    return FairnessFloor(
        majority_dp_max=majority_result.dp_max,
        majority_eo_max=majority_result.eo_max,
        majority_accuracy=float((y_true == majority_prediction).mean()),
        prior_dp_max=prior_result.dp_max,
        prior_eo_max=prior_result.eo_max,
        prior_accuracy=float((y_true == prior_prediction).mean()),
    )


def is_degenerate(
    *,
    accuracy: float,
    dp_max: float,
    floor: FairnessFloor,
    baseline_accuracy: float | None,
    fairness_tolerance: float = 0.01,
    accuracy_tolerance: float = 0.01,
) -> bool:
    """True when a fairness gain is plausibly an artifact of worse predictions.

    The two conditions must hold together: the measured gap has collapsed to the
    trivial-predictor floor *and* accuracy fell meaningfully below the baseline.
    Either one alone is unremarkable -- a genuinely fair, accurate model also has
    a small gap.
    """

    if baseline_accuracy is None or not np.isfinite(dp_max):
        return False
    floor_value = min(
        value
        for value in (floor.majority_dp_max, floor.prior_dp_max)
        if np.isfinite(value)
    ) if np.isfinite(floor.majority_dp_max) or np.isfinite(floor.prior_dp_max) else None
    if floor_value is None:
        return False
    near_floor = dp_max <= floor_value + fairness_tolerance
    lost_accuracy = accuracy < baseline_accuracy - accuracy_tolerance
    return bool(near_floor and lost_accuracy)


class SensitiveProbe(torch.nn.Module):
    """Small two-layer GCN used only to measure how recoverable S is."""

    def __init__(self, in_channels: int, hidden_channels: int, num_groups: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, num_groups)

    def forward(self, x, edge_index, edge_weight=None):
        hidden = F.relu(self.conv1(x, edge_index, edge_weight))
        hidden = F.dropout(hidden, p=0.5, training=self.training)
        return self.conv2(hidden, edge_index, edge_weight)


def sensitive_leakage(
    *,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor | None,
    groups: torch.Tensor,
    num_groups: int,
    train_index: torch.Tensor,
    test_index: torch.Tensor,
    epochs: int = 100,
    hidden_channels: int = 32,
    seed: int = 0,
    device: torch.device | None = None,
) -> float:
    """AUC of a probe recovering S from the graph. Higher means more leakage.

    Run on the original graph and on each sparsified graph; the difference is how
    much structural information about the protected attribute the sparsifier
    removed.
    """

    if num_groups < 2:
        return float("nan")
    device = device or x.device
    torch.manual_seed(int(seed))

    train_index = train_index[groups[train_index] >= 0]
    test_index = test_index[groups[test_index] >= 0]
    if train_index.numel() == 0 or test_index.numel() == 0:
        return float("nan")

    probe = SensitiveProbe(int(x.size(1)), hidden_channels, num_groups).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=0.01, weight_decay=5e-4)

    x = x.to(device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device) if edge_weight is not None else None
    targets = groups.to(device)

    probe.train()
    for _ in range(int(epochs)):
        optimizer.zero_grad()
        logits = probe(x, edge_index, edge_weight)
        loss = F.cross_entropy(logits[train_index], targets[train_index])
        loss.backward()
        optimizer.step()

    probe.eval()
    with torch.no_grad():
        logits = probe(x, edge_index, edge_weight)
    scores = torch.softmax(logits[test_index], dim=-1).cpu().numpy()
    truth = targets[test_index].cpu().numpy()
    if np.unique(truth).size < 2:
        return float("nan")
    try:
        if num_groups == 2:
            return float(roc_auc_score(truth, scores[:, 1]))
        return float(
            roc_auc_score(
                truth, scores, multi_class="ovr", average="macro",
                labels=np.arange(num_groups),
            )
        )
    except ValueError:
        return float("nan")
