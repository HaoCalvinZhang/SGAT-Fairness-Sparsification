"""Multi-label targets (ogbn-proteins shape) and neighbor-sampled minibatches."""

import numpy as np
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
from sparfair.core.training import Trainer, build_neighbor_units, _masked_bce
from sparfair.data.datasets import DatasetBundle
from sparfair.data.sensitive import demographic_attribute
from sparfair.fairness.losses import (
    FairnessObjective,
    multilabel_opportunity_loss,
    multilabel_parity_loss,
)
from sparfair.fairness.metrics import evaluate, multilabel_group_fairness


def _graph(num_nodes=60, seed=0):
    generator = torch.Generator().manual_seed(seed)
    source = torch.randint(0, num_nodes, (300,), generator=generator)
    target = torch.randint(0, num_nodes, (300,), generator=generator)
    keep = source != target
    edge_index = torch.stack(
        (torch.cat([source[keep], target[keep]]),
         torch.cat([target[keep], source[keep]])), dim=0
    )
    return edge_index, generator


# --- multi-label loss -------------------------------------------------------


def test_masked_bce_ignores_unobserved_entries():
    logits = torch.zeros(4, 3)
    y = torch.tensor(
        [[1.0, 0.0, float("nan")],
         [0.0, 1.0, 1.0],
         [float("nan")] * 3,
         [1.0, 1.0, 0.0]]
    )
    loss = _masked_bce(logits, y, torch.arange(4))
    # At logit 0 every observed element contributes log(2).
    assert float(loss) == pytest.approx(float(np.log(2)), abs=1e-5)


def test_masked_bce_is_differentiable():
    logits = torch.randn(6, 4, requires_grad=True)
    y = (torch.rand(6, 4) > 0.5).float()
    _masked_bce(logits, y, torch.arange(6)).backward()
    assert float(logits.grad.abs().sum()) > 0.0


def test_all_unobserved_yields_zero_loss_not_nan():
    logits = torch.randn(3, 2, requires_grad=True)
    y = torch.full((3, 2), float("nan"))
    loss = _masked_bce(logits, y, torch.arange(3))
    assert float(loss) == pytest.approx(0.0)
    assert torch.isfinite(loss)


# --- multi-label metrics ----------------------------------------------------


def test_multilabel_evaluate_reports_per_task_auc():
    # Two tasks, both perfectly predicted -> AUC 1.0, accuracy 1.0.
    logits = torch.tensor([[5.0, -5.0], [-5.0, 5.0], [5.0, -5.0], [-5.0, 5.0]])
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])

    result = evaluate(
        logits=logits, y=y, index=torch.arange(4), num_classes=2, multilabel=True
    )

    assert result.accuracy == pytest.approx(1.0)
    assert result.auc_roc == pytest.approx(1.0)


def test_multilabel_evaluate_thresholds_at_half():
    logits = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    y = torch.tensor([[0.0, 1.0], [1.0, 0.0]])  # fully wrong

    result = evaluate(
        logits=logits, y=y, index=torch.arange(2), num_classes=2, multilabel=True
    )
    assert result.accuracy == pytest.approx(0.0)


def test_multilabel_group_fairness_detects_a_gap():
    # Task 0: group 0 always predicted 1, group 1 always predicted 0.
    y_true = np.array([[1.0], [1.0], [1.0], [1.0]])
    y_pred = np.array([[1], [1], [0], [0]])
    groups = np.array([0, 0, 1, 1])

    result = multilabel_group_fairness(
        y_true, y_pred, groups, kind="demographic", name="g"
    )
    assert result.applicable
    assert result.dp_max == pytest.approx(1.0)


def test_multilabel_group_fairness_excludes_unknown_groups():
    y_true = np.array([[1.0], [0.0], [1.0]])
    y_pred = np.array([[1], [0], [0]])
    groups = np.array([0, 1, -1])

    result = multilabel_group_fairness(
        y_true, y_pred, groups, kind="demographic", name="g"
    )
    assert sum(result.per_group_n) == 2


# --- multi-label differentiable terms ---------------------------------------


def test_multilabel_parity_is_zero_at_equal_rates():
    probabilities = torch.tensor([[0.7, 0.2], [0.7, 0.2], [0.7, 0.2], [0.7, 0.2]])
    groups = torch.tensor([0, 0, 1, 1])
    assert float(multilabel_parity_loss(probabilities, groups, 2)) == pytest.approx(0.0)


def test_multilabel_parity_grows_with_the_gap():
    groups = torch.tensor([0, 0, 1, 1])
    small = torch.tensor([[0.6, 0.5], [0.6, 0.5], [0.5, 0.5], [0.5, 0.5]])
    large = torch.tensor([[0.9, 0.9], [0.9, 0.9], [0.1, 0.1], [0.1, 0.1]])
    assert float(multilabel_parity_loss(small, groups, 2)) < float(
        multilabel_parity_loss(large, groups, 2)
    )


def test_multilabel_opportunity_conditions_on_observed_positives():
    probabilities = torch.tensor([[0.9], [0.1], [0.9], [0.1]])
    y = torch.tensor([[1.0], [1.0], [float("nan")], [float("nan")]])
    groups = torch.tensor([0, 1, 0, 1])
    # Only the first two rows are observed positives; their gap is 0.8.
    assert float(
        multilabel_opportunity_loss(probabilities, y, groups, 2)
    ) == pytest.approx(0.8**2, abs=1e-5)


def test_multilabel_objective_runs_every_term():
    config = FairnessConfig(terms=("dp", "eo", "eodds", "if", "degree"))
    objective = FairnessObjective(config, num_classes=4, multilabel=True)
    logits = torch.randn(20, 4, requires_grad=True)
    y = (torch.rand(20, 4) > 0.5).float()

    values = objective.term_values(
        logits=logits, y=y, index=torch.arange(20),
        groups=torch.randint(0, 2, (20,)), num_groups=2,
        structural_groups=torch.randint(0, 2, (20,)), num_structural_groups=2,
        if_pairs=torch.tensor([[0, 1], [2, 3]]),
    )

    assert set(values.values) == {"dp", "eo", "eodds", "if", "degree"}
    total = objective.combine(values)
    assert torch.isfinite(total)
    total.backward()
    assert torch.isfinite(logits.grad).all()


# --- neighbor-sampled minibatches -------------------------------------------


def test_neighbor_units_put_seeds_first():
    """``train_index`` must address the seed nodes, as NeighborLoader does."""

    edge_index, generator = _graph()
    seeds = torch.arange(0, 20)
    units = build_neighbor_units(
        edge_index, 60, seeds, (5,), 8, generator=generator
    )

    for unit in units:
        assert torch.equal(
            unit.train_index, torch.arange(unit.train_index.numel())
        )
        # Those local positions must map back to genuine seed nodes.
        assert torch.isin(unit.nodes[unit.train_index], seeds).all()


def test_neighbor_units_cover_every_seed_once():
    edge_index, generator = _graph()
    seeds = torch.arange(0, 20)
    units = build_neighbor_units(
        edge_index, 60, seeds, (5,), 7, generator=generator
    )

    covered = torch.cat([unit.nodes[unit.train_index] for unit in units])
    assert sorted(covered.tolist()) == sorted(seeds.tolist())


def test_neighbor_units_include_sampled_neighbors():
    edge_index, generator = _graph()
    units = build_neighbor_units(
        edge_index, 60, torch.arange(0, 10), (5,), 10, generator=generator
    )
    # A one-hop expansion of 10 seeds should pull in more than the seeds alone.
    assert units[0].num_nodes > 10


def test_neighbor_unit_edges_are_relabelled_within_range():
    edge_index, generator = _graph()
    units = build_neighbor_units(
        edge_index, 60, torch.arange(0, 20), (5, 5), 8, generator=generator
    )
    for unit in units:
        if unit.edge_index.numel():
            assert int(unit.edge_index.max()) < unit.num_nodes


# --- end to end -------------------------------------------------------------


@pytest.fixture
def multilabel_bundle(tmp_path, monkeypatch):
    from sparfair.core import training as training_module

    monkeypatch.setattr(training_module, "ARTIFACTS_ROOT", tmp_path)
    edge_index, generator = _graph()
    data = Data(
        x=torch.randn(60, 6, generator=generator),
        y=(torch.rand(60, 3, generator=generator) > 0.5).float(),
        edge_index=edge_index,
        num_nodes=60,
    )
    nodes = torch.randperm(60, generator=generator)
    return DatasetBundle(
        name="synthetic-multilabel",
        data=data,
        splits=[{"train": nodes[:30], "valid": nodes[30:45], "test": nodes[45:]}],
        num_classes=3,
        is_multilabel=True,
        split_protocol="random",
        sensitive=demographic_attribute(
            torch.randint(0, 2, (60,), generator=generator), name="synthetic"
        ),
    )


def _config(method, **training_overrides):
    sparse = method in {"sparse", "sparse-fair"}
    return RunConfig(
        method=method,
        dataset=DatasetConfig(dataset="synthetic"),
        sensitive=SensitiveConfig(),
        fairness=FairnessConfig(
            terms=("dp", "eo") if method in {"fair", "sparse-fair"} else ()
        ),
        sparsifier=SparsifierConfig(enabled=sparse, target_ratio=0.5, hidden_channels=8),
        training=TrainingConfig(
            **{
                "epochs": 3, "runs": 1, "device": "cpu", "model": "gcn",
                "hidden_channels": 8, "num_layers": 2, "log_every": 0,
                "metric": "rocauc",
                **training_overrides,
            }
        ),
    )


def test_multilabel_baseline_trains(multilabel_bundle):
    summary = Trainer(multilabel_bundle, _config("full")).run()
    metrics = summary.runs[0].test_metrics
    assert np.isfinite(metrics["auc_roc"])
    assert np.isfinite(metrics["acc"])


def test_multilabel_with_fairness_terms(multilabel_bundle):
    summary = Trainer(multilabel_bundle, _config("fair")).run()
    assert set(summary.runs[0].epochs[0]["fairness_terms"]) == {"dp", "eo"}


def test_multilabel_with_the_sparsifier(multilabel_bundle):
    summary = Trainer(multilabel_bundle, _config("sparse-fair")).run()
    assert summary.runs[0].test_metrics["e_usage_pct"] == pytest.approx(50.0, abs=5.0)


def test_neighbor_mode_trains_end_to_end(multilabel_bundle):
    summary = Trainer(
        multilabel_bundle,
        _config("full", train_mode="neighbor", neighbor_fanouts=(5, 5), batch_size=10),
    ).run()
    assert len(summary.runs[0].epochs) == 3


def test_neighbor_mode_works_with_the_sparsifier(multilabel_bundle):
    summary = Trainer(
        multilabel_bundle,
        _config(
            "sparse-fair", train_mode="neighbor",
            neighbor_fanouts=(5,), batch_size=15,
        ),
    ).run()
    assert summary.runs[0].test_metrics["e_usage_pct"] > 0.0
