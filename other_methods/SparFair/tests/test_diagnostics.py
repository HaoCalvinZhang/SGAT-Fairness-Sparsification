"""R1 (degradation) and R5 (structural leakage) instruments."""

import numpy as np
import pytest
import torch

from sparfair.fairness.diagnostics import (
    FairnessFloor,
    fairness_floor,
    is_degenerate,
    sensitive_leakage,
)


def test_fairness_floor_scores_the_trivial_predictors():
    y = torch.tensor([0, 0, 0, 1, 1, 1, 0, 1])
    groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

    floor = fairness_floor(
        y=y, index=torch.arange(8), groups=groups, num_classes=2, seed=0
    )

    # A constant predictor has identical selection rates in every group, so its
    # demographic-parity gap is exactly zero.
    assert floor.majority_dp_max == pytest.approx(0.0)
    assert 0.0 <= floor.majority_accuracy <= 1.0
    assert np.isfinite(floor.prior_accuracy)


def test_fairness_floor_ignores_unlabeled_nodes():
    y = torch.tensor([0, 1, -1, -1])
    groups = torch.tensor([0, 1, 0, 1])

    floor = fairness_floor(
        y=y, index=torch.arange(4), groups=groups, num_classes=2, seed=0
    )
    # Only two labeled nodes; majority accuracy is 0.5, not 0.25.
    assert floor.majority_accuracy == pytest.approx(0.5)


def _floor(dp: float) -> FairnessFloor:
    return FairnessFloor(
        majority_dp_max=dp, majority_eo_max=dp, majority_accuracy=0.4,
        prior_dp_max=dp, prior_eo_max=dp, prior_accuracy=0.35,
    )


def test_degenerate_when_gap_hits_the_floor_and_accuracy_collapses():
    assert is_degenerate(
        accuracy=0.60, dp_max=0.001, floor=_floor(0.0), baseline_accuracy=0.85
    )


def test_not_degenerate_when_accuracy_is_preserved():
    """A fair *and* accurate model must never be flagged."""

    assert not is_degenerate(
        accuracy=0.85, dp_max=0.001, floor=_floor(0.0), baseline_accuracy=0.85
    )


def test_not_degenerate_when_the_gap_is_still_large():
    assert not is_degenerate(
        accuracy=0.60, dp_max=0.20, floor=_floor(0.0), baseline_accuracy=0.85
    )


def test_not_degenerate_without_a_baseline():
    assert not is_degenerate(
        accuracy=0.60, dp_max=0.001, floor=_floor(0.0), baseline_accuracy=None
    )


def test_leakage_probe_recovers_a_structurally_encoded_attribute():
    """Two disconnected cliques, one per group.

    Each node's own feature is pure noise, so no per-node classifier could
    recover S -- but aggregating over a clique concentrates on that clique's
    centroid, which does separate the groups.  That gap is exactly the
    structural leakage this probe is meant to measure.
    """

    torch.manual_seed(0)
    edges = []
    for block in (range(10), range(10, 20)):
        block = list(block)
        for i in block:
            for j in block:
                if i != j:
                    edges.append((i, j))
    edge_index = torch.tensor(edges, dtype=torch.long).t()
    # Per-node features are noise around a per-clique centroid.
    centroids = torch.stack([torch.tensor([2.0, 0.0]), torch.tensor([0.0, 2.0])])
    x = torch.cat(
        [
            centroids[0].repeat(10, 1) + 0.9 * torch.randn(10, 2),
            centroids[1].repeat(10, 1) + 0.9 * torch.randn(10, 2),
        ]
    )
    groups = torch.tensor([0] * 10 + [1] * 10)

    auc = sensitive_leakage(
        x=x, edge_index=edge_index, edge_weight=None, groups=groups,
        num_groups=2, train_index=torch.tensor([0, 1, 2, 10, 11, 12]),
        test_index=torch.tensor([5, 6, 7, 15, 16, 17]),
        epochs=100, seed=0,
    )
    assert auc > 0.9


def test_leakage_probe_reports_chance_when_structure_hides_the_attribute():
    """Symmetric cliques with constant features carry no recoverable signal.

    The probe must report ~chance here rather than manufacturing leakage; this
    is the negative control for the test above.
    """

    edges = []
    for block in (range(10), range(10, 20)):
        block = list(block)
        for i in block:
            for j in block:
                if i != j:
                    edges.append((i, j))
    edge_index = torch.tensor(edges, dtype=torch.long).t()
    x = torch.ones(20, 4)
    groups = torch.tensor([0] * 10 + [1] * 10)

    auc = sensitive_leakage(
        x=x, edge_index=edge_index, edge_weight=None, groups=groups,
        num_groups=2, train_index=torch.tensor([0, 1, 2, 10, 11, 12]),
        test_index=torch.tensor([5, 6, 7, 15, 16, 17]),
        epochs=60, seed=0,
    )
    assert auc == pytest.approx(0.5, abs=0.05)


def test_leakage_probe_returns_nan_for_a_single_group():
    auc = sensitive_leakage(
        x=torch.randn(8, 3),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        edge_weight=None,
        groups=torch.zeros(8, dtype=torch.long),
        num_groups=1,
        train_index=torch.arange(4),
        test_index=torch.arange(4, 8),
        epochs=5,
    )
    assert np.isnan(auc)


def test_leakage_probe_skips_unknown_group_members():
    """All-unknown groups leave nothing to train or score on."""

    auc = sensitive_leakage(
        x=torch.randn(8, 3),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        edge_weight=None,
        groups=torch.full((8,), -1, dtype=torch.long),
        num_groups=2,
        train_index=torch.arange(4),
        test_index=torch.arange(4, 8),
        epochs=5,
    )
    assert np.isnan(auc)
