"""Hard fairness metrics against values computed by hand."""

import numpy as np
import pytest
import torch

from sparfair.fairness.metrics import evaluate, group_fairness, individual_fairness
from sparfair.data.sensitive import demographic_attribute, structural_attribute


def test_demographic_parity_matches_hand_computation():
    # Group 0: 4 nodes, 3 predicted class 1 -> P(Yhat=1|S=0) = 0.75
    # Group 1: 4 nodes, 1 predicted class 1 -> P(Yhat=1|S=1) = 0.25
    # DP gap for class 1 = 0.50; for class 0 it is symmetric, also 0.50.
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    result = group_fairness(y_true, y_pred, groups, 2, kind="demographic", name="g")

    assert result.applicable
    assert result.dp_max == pytest.approx(0.5)
    assert result.dp_mean == pytest.approx(0.5)


def test_equal_opportunity_is_the_tpr_gap():
    # Class 1 positives: group 0 has 2, both predicted 1 -> TPR = 1.0
    #                    group 1 has 2, one predicted 1  -> TPR = 0.5
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    result = group_fairness(y_true, y_pred, groups, 2, kind="demographic", name="g")

    # Class 1: TPR gap = |1.0 - 0.5| = 0.5.  Class 0: group 0 TPR = 0.5
    # (one of two negatives predicted 0), group 1 TPR = 1.0 -> gap 0.5.
    assert result.eo_max == pytest.approx(0.5)


def test_equalized_odds_adds_the_fpr_gap():
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    result = group_fairness(y_true, y_pred, groups, 2, kind="demographic", name="g")

    # For class 1: TPR gap 0.5, FPR gap = |0.5 - 0.0| = 0.5 -> EOdds 1.0.
    assert result.eodds_max == pytest.approx(1.0)


def test_unknown_group_members_are_excluded():
    """``S == -1`` must not become a third group."""

    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 1, 0, 0, 0, 1])
    with_unknown = np.array([0, 0, 1, 1, -1, -1])
    without = np.array([0, 0, 1, 1])

    full = group_fairness(y_true, y_pred, with_unknown, 2, kind="d", name="g")
    trimmed = group_fairness(
        y_true[:4], y_pred[:4], without, 2, kind="d", name="g"
    )

    assert full.num_groups == 2
    assert full.dp_max == pytest.approx(trimmed.dp_max)


def test_single_group_reports_not_applicable():
    result = group_fairness(
        np.array([0, 1, 0]), np.array([0, 1, 1]), np.array([0, 0, 0]),
        2, kind="d", name="g",
    )
    assert not result.applicable
    assert np.isnan(result.dp_max)


def test_evaluate_drops_unlabeled_nodes():
    """``y == -1`` must be excluded from accuracy, not scored as a wrong class."""

    logits = torch.tensor(
        [[3.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.0, 3.0]], dtype=torch.float
    )
    y = torch.tensor([0, 0, 1, -1])
    index = torch.arange(4)

    result = evaluate(logits=logits, y=y, index=index, num_classes=2)

    assert result.num_evaluated == 3
    assert result.accuracy == pytest.approx(1.0)


def test_individual_fairness_is_zero_for_identical_predictions():
    probabilities = torch.full((5, 3), 1.0 / 3.0)
    pairs = torch.tensor([[0, 1, 2], [1, 2, 3]])
    assert individual_fairness(probabilities, pairs) == pytest.approx(0.0)


def test_individual_fairness_is_one_for_opposite_predictions():
    probabilities = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    pairs = torch.tensor([[0], [1]])
    # Total variation distance between disjoint one-hot distributions is 1.
    assert individual_fairness(probabilities, pairs) == pytest.approx(1.0)


def test_structural_attribute_is_frozen_on_the_original_graph():
    # Star graph: node 0 is a hub, nodes 1..4 are leaves.
    edge_index = torch.tensor(
        [[0, 0, 0, 0, 1, 2, 3, 4], [1, 2, 3, 4, 0, 0, 0, 0]]
    )
    attribute = structural_attribute(edge_index, 5, quantile=0.2)

    assert attribute.kind == "structural"
    assert attribute.num_groups == 2
    # The hub must land in the high-degree group, the leaves in the low one.
    assert int(attribute.values[0]) == 1
    assert set(attribute.values[1:].tolist()) == {0}


def test_demographic_attribute_reports_missing_membership():
    attribute = demographic_attribute(torch.tensor([0, 1, -1, 1]), name="gender")
    assert attribute.num_groups == 2
    assert attribute.num_known == 3
