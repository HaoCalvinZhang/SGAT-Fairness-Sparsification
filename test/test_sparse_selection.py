"""Sparse checkpoint selection, including the old unguarded checkpoint format."""

import numpy as np
import pytest
import torch
from torch import nn

from src import sparse
from src.config import resolve
from src.data import bundle
from src.predictive import SplitMetrics


def test_balanced_accuracy_uses_represented_classes_and_missing_group_labels():
    y = torch.tensor([0, 0, 0, 3, 3, 1])
    groups = torch.tensor([-1, -1, 1, 1, 0, 0])
    pred = torch.tensor([0, 0, 1, 3, 1, 1])
    logits = torch.nn.functional.one_hot(pred, 4).float()
    split = torch.ones(len(y), dtype=torch.bool)

    def report(mask, z):
        metric = SplitMetrics(y, groups, mask, 4, torch.tensor([0, 1]))
        return metric.evaluate(z, hard=True, detailed=True)

    metrics = report(split, logits)
    assert metrics["represented_classes"] == 3
    assert metrics["balanced_acc"] == pytest.approx((2 / 3 + 1 / 2 + 1) / 3)
    assert metrics["chance_balanced_acc"] == pytest.approx(1 / 3)
    for c in range(4):
        constant = torch.zeros_like(logits)
        constant[:, c] = 1
        m = report(split, constant)
        assert m["balanced_acc"] <= m["chance_balanced_acc"]
    one = report(y == 0, logits)
    assert one["chance_balanced_acc"] is None and one["balanced_acc"] is None
    assert "represented classes" in one["undefined"]["balanced_acc"]


class ScheduledClassifier(nn.Module):
    """Three controlled decision/confidence patterns, restorable in state_dict."""

    def initialize_readout(self, x, edges, train, chunk):
        """The scheduled logits in this test already define the readout."""

    def __init__(self, *args):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.register_buffer("epoch", torch.zeros((), dtype=torch.long))

    def forward(self, x, edges, weights, chunk_size):
        if self.training:
            self.epoch.add_(1)
        # Validation labels at rows 8:16 are [0,0,0,0,0,0,1,1].
        # Epoch 1 predicts class 0 on all rows. Epoch 2 gets three 0s and
        # both 1s correct. Epoch 3 has identical decisions with lower CE.
        margin = x.new_full((len(x),), -0.1)
        if self.epoch >= 2:
            margin[11:16] = 0.1
        if self.epoch >= 3:
            margin[8:11] = -2
            margin[14:16] = 2
        return torch.stack((margin * 0, margin), dim=1) + 0 * self.anchor


def graph(one_class_val=False):
    n = 20
    labels = np.arange(n) % 2
    labels[8:16] = [0] * 8 if one_class_val else [0] * 6 + [1] * 2
    return bundle(
        np.arange(n * 3).reshape(n, 3) / 10,
        np.arange(n),
        (np.arange(n) + 1) % n,
        group=np.arange(n) % 2,
        y=labels,
        splits=(np.arange(8), np.arange(8, 16), np.arange(16, n)),
    )


def fit(g, path, **settings):
    cfg = resolve(
        dict(
            task="sparse",
            out=str(path),
            method="random",
            budget=0.5,
            epochs=3,
            hidden=4,
            dropout=0.0,
            w_acc=1.0,
            w_retention=0.0,
            w_dp=0.0,
            w_eo=0.0,
            w_cegap=0.0,
            defer_test=True,
        )
        | settings
    )
    return sparse.run(g, cfg, "cpu", lambda *args: None)


@pytest.mark.parametrize("method", ["learned", "random", "knn", "mst", "full"])
def test_prefers_above_chance_then_validation_ce_for_learned_and_fixed(
    monkeypatch, tmp_path, method
):
    monkeypatch.setattr(sparse, "Classifier", ScheduledClassifier)
    result = fit(graph(), tmp_path / method, method=method)
    assert (
        result["selection_epoch"] == 3
    )  # chooses .625 accuracy over constant .75, then lower CE
    assert result["selection_version"] == 2 and result["validation_guard_active"]
    assert result["validation_above_chance"]
    assert result["split_metrics"]["validation"]["balanced_acc"] == 0.75


@pytest.mark.parametrize(
    ("settings", "one_class"),
    [
        ({"accuracy_floor": 0.7}, False),
        ({"w_acc": 0.0, "w_dp": 1.0}, False),
        ({}, True),
    ],
)
def test_explicit_floor_fairness_only_and_one_class_keep_old_order(
    monkeypatch, tmp_path, settings, one_class
):
    monkeypatch.setattr(sparse, "Classifier", ScheduledClassifier)
    result = fit(graph(one_class), tmp_path / "exempt", **settings)
    assert result["selection_epoch"] == 1
    assert not result["validation_guard_active"]


def test_old_sparse_checkpoint_resumes_with_original_ranking(monkeypatch, tmp_path):
    monkeypatch.setattr(sparse, "Classifier", ScheduledClassifier)
    g = graph()
    folder = tmp_path / "original"
    fit(g, folder, epochs=1)
    state = torch.load(folder / "sparse_last.pt", weights_only=True)
    del state["identity"]["selection_version"]
    state["rank"] = (-0.75, -0.75, 1)
    legacy = tmp_path / "legacy.pt"
    torch.save(state, legacy)
    result = fit(g, tmp_path / "resume", resume=str(legacy))
    assert result["selection_version"] == 1 and not result["validation_guard_active"]
    assert result["selection_epoch"] == 1


def test_frozen_topology_refit_uses_same_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(sparse, "Classifier", ScheduledClassifier)
    g = graph()
    fit(g, tmp_path / "source", method="random", epochs=1)
    result = fit(
        g,
        tmp_path / "refit",
        method="frozen",
        frozen_from=str(tmp_path / "source" / "sparse_best.pt"),
    )
    assert result["selection_epoch"] == 3 and result["validation_above_chance"]
