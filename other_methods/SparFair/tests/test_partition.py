"""Minibatch (random node partition) training, per tunedGNN's large-graph protocol."""

import pytest
import torch
from torch_geometric.data import Data

from sparfair.config.configs import (
    DatasetConfig,
    FairnessConfig,
    RunConfig,
    SensitiveConfig,
    SparsifierConfig,
    TrainingConfig,
)
from sparfair.core.training import Trainer, build_partition_units, partition_size
from sparfair.data.datasets import DatasetBundle
from sparfair.data.sensitive import demographic_attribute


def _graph(num_nodes=80, seed=0):
    generator = torch.Generator().manual_seed(seed)
    source = torch.randint(0, num_nodes, (400,), generator=generator)
    target = torch.randint(0, num_nodes, (400,), generator=generator)
    keep = source != target
    return torch.stack(
        (torch.cat([source[keep], target[keep]]),
         torch.cat([target[keep], source[keep]])), dim=0
    ), generator


def test_partition_size_from_parts():
    config = TrainingConfig(partition_parts=4, batch_size=1000)
    assert partition_size(100, config) == 25


def test_partition_size_falls_back_to_batch_size():
    config = TrainingConfig(partition_parts=None, batch_size=30)
    assert partition_size(100, config) == 30


def test_partitions_cover_the_training_nodes_exactly_once():
    edge_index, generator = _graph()
    train_index = torch.arange(0, 80, 2)

    units = build_partition_units(
        edge_index, 80, train_index, 20, generator=generator
    )

    covered = torch.cat([unit.nodes[unit.train_index] for unit in units])
    assert sorted(covered.tolist()) == sorted(train_index.tolist())


def test_partition_edges_are_induced_and_relabelled():
    edge_index, generator = _graph()
    units = build_partition_units(
        edge_index, 80, torch.arange(80), 20, generator=generator
    )

    original = {(int(a), int(b)) for a, b in edge_index.t().tolist()}
    for unit in units:
        assert unit.edge_index.numel() == 0 or int(unit.edge_index.max()) < unit.num_nodes
        # Every relabelled edge must exist between the same global endpoints.
        for a, b in unit.edge_index.t().tolist():
            assert (int(unit.nodes[a]), int(unit.nodes[b])) in original


def test_partitions_without_training_nodes_are_dropped():
    edge_index, generator = _graph()
    # Only the first two nodes are training nodes, so most parts are useless.
    units = build_partition_units(
        edge_index, 80, torch.tensor([0, 1]), 10, generator=generator
    )
    assert all(unit.train_index.numel() > 0 for unit in units)
    assert len(units) <= 2


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    from sparfair.core import training as training_module

    monkeypatch.setattr(training_module, "ARTIFACTS_ROOT", tmp_path)
    edge_index, generator = _graph()
    data = Data(
        x=torch.randn(80, 6, generator=generator),
        y=torch.randint(0, 3, (80,), generator=generator),
        edge_index=edge_index,
        num_nodes=80,
    )
    nodes = torch.randperm(80, generator=generator)
    return DatasetBundle(
        name="synthetic-partition",
        data=data,
        splits=[{"train": nodes[:40], "valid": nodes[40:60], "test": nodes[60:]}],
        num_classes=3,
        is_multilabel=False,
        split_protocol="random",
        sensitive=demographic_attribute(
            torch.randint(0, 2, (80,), generator=generator), name="synthetic"
        ),
    )


def _config(method, **training_overrides):
    sparse = method in {"sparse", "sparse-fair"}
    return RunConfig(
        method=method,
        dataset=DatasetConfig(dataset="synthetic-partition"),
        sensitive=SensitiveConfig(),
        fairness=FairnessConfig(terms=("dp",) if method in {"fair", "sparse-fair"} else ()),
        sparsifier=SparsifierConfig(enabled=sparse, target_ratio=0.5, hidden_channels=8),
        training=TrainingConfig(
            **{
                "epochs": 3, "runs": 1, "device": "cpu", "model": "gcn",
                "hidden_channels": 8, "num_layers": 2, "log_every": 0,
                **training_overrides,
            }
        ),
    )


def test_partition_mode_trains_the_baseline(bundle):
    summary = Trainer(
        bundle, _config("full", train_mode="partition", partition_parts=4)
    ).run()
    assert summary.runs[0].test_metrics["acc"] >= 0.0


def test_partition_mode_trains_the_sparsifier(bundle):
    """The sparsifier must score each partition's own edges, not the full graph."""

    summary = Trainer(
        bundle, _config("sparse", train_mode="partition", partition_parts=4)
    ).run()
    assert summary.runs[0].test_metrics["e_usage_pct"] == pytest.approx(50.0, abs=5.0)


def test_partition_mode_supports_fairness_terms(bundle):
    summary = Trainer(
        bundle, _config("sparse-fair", train_mode="partition", partition_parts=4)
    ).run()
    assert set(summary.runs[0].epochs[0]["fairness_terms"]) == {"dp"}


def test_partition_and_full_reach_comparable_accuracy(bundle):
    """Partitioning is a minibatching scheme, not a different objective."""

    full = Trainer(bundle, _config("full", epochs=30)).run()
    parts = Trainer(
        bundle, _config("full", epochs=30, train_mode="partition", partition_parts=2)
    ).run()

    assert parts.runs[0].test_metrics["acc"] == pytest.approx(
        full.runs[0].test_metrics["acc"], abs=0.35
    )


def test_conditional_update_still_trains(bundle):
    config = RunConfig(
        method="sparse",
        dataset=DatasetConfig(dataset="synthetic-partition"),
        sparsifier=SparsifierConfig(
            enabled=True, target_ratio=0.5, hidden_channels=8,
            conditional_update=True,
        ),
        training=TrainingConfig(
            epochs=3, runs=1, device="cpu", model="gcn",
            hidden_channels=8, num_layers=2, log_every=0,
        ),
    )
    summary = Trainer(bundle, config).run()
    assert len(summary.runs[0].epochs) == 3


def test_multilabel_flag_switches_the_task_loss(bundle):
    """Multi-label targets must route to per-task BCE, not cross-entropy.

    Covered end to end in ``test_multilabel_and_neighbor.py``; this asserts the
    dispatch itself so a regression shows up here rather than as a silently
    wrong number.
    """

    single = Trainer(bundle, _config("full"))
    assert single.multilabel is False

    bundle.is_multilabel = True
    bundle.data.y = (torch.rand(80, 3) > 0.5).float()
    multi = Trainer(bundle, _config("full"))
    assert multi.multilabel is True

    logits = torch.zeros(4, 3)
    y = torch.ones(4, 3)
    index = torch.arange(4)
    # BCE at logit 0 against all-ones targets is log(2); cross-entropy would not be.
    assert float(multi._task_loss(logits, y, index)) == pytest.approx(
        float(torch.log(torch.tensor(2.0))), abs=1e-5
    )


def test_rocauc_selects_on_auc_not_accuracy(bundle):
    from sparfair.fairness.metrics import EvaluationResult

    trainer = Trainer(bundle, _config("full", metric="rocauc"))
    result = EvaluationResult(
        accuracy=0.1, macro_f1=0.1, auc_roc=0.9, num_evaluated=10
    )
    assert trainer._selection_score(result) == pytest.approx(0.9)


def test_accuracy_metric_selects_on_accuracy(bundle):
    from sparfair.fairness.metrics import EvaluationResult

    trainer = Trainer(bundle, _config("full", metric="acc"))
    result = EvaluationResult(
        accuracy=0.1, macro_f1=0.1, auc_roc=0.9, num_evaluated=10
    )
    assert trainer._selection_score(result) == pytest.approx(0.1)
