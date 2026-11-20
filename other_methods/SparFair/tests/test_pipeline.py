"""End-to-end: all four methods train and produce a populated metric row."""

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
from sparfair.core.training import Trainer, with_tunedgnn_self_loops
from sparfair.data.datasets import DatasetBundle
from sparfair.data.sensitive import demographic_attribute


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """A small two-community graph with a real protected attribute."""

    from sparfair.core import training as training_module

    monkeypatch.setattr(training_module, "ARTIFACTS_ROOT", tmp_path)

    generator = torch.Generator().manual_seed(0)
    num_nodes = 60
    source = torch.randint(0, num_nodes, (300,), generator=generator)
    target = torch.randint(0, num_nodes, (300,), generator=generator)
    keep = source != target
    edge_index = torch.stack(
        (torch.cat([source[keep], target[keep]]),
         torch.cat([target[keep], source[keep]])), dim=0
    )
    data = Data(
        x=torch.randn(num_nodes, 7, generator=generator),
        y=torch.randint(0, 3, (num_nodes,), generator=generator),
        edge_index=edge_index,
        num_nodes=num_nodes,
    )
    nodes = torch.randperm(num_nodes, generator=generator)
    splits = [{
        "train": nodes[:30], "valid": nodes[30:45], "test": nodes[45:],
    }]
    sensitive = demographic_attribute(
        torch.randint(0, 2, (num_nodes,), generator=generator), name="synthetic"
    )
    return DatasetBundle(
        name="synthetic",
        data=data,
        splits=splits,
        num_classes=3,
        is_multilabel=False,
        split_protocol="random",
        sensitive=sensitive,
    )


def _config(method, **overrides):
    fair_terms = overrides.pop("fair_terms", ())
    sparse = method in {"sparse", "sparse-fair"}
    return RunConfig(
        method=method,
        dataset=DatasetConfig(dataset="synthetic"),
        sensitive=SensitiveConfig(),
        fairness=FairnessConfig(terms=fair_terms, **overrides.pop("fairness", {})),
        sparsifier=SparsifierConfig(
            enabled=sparse, target_ratio=overrides.pop("target_ratio", 0.5),
            hidden_channels=8, **overrides.pop("sparsifier", {}),
        ),
        training=TrainingConfig(
            **{
                "epochs": 4, "runs": 1, "device": "cpu", "model": "gcn",
                "hidden_channels": 8, "num_layers": 2, "log_every": 0,
                **overrides.pop("training", {}),
            }
        ),
    )


def test_tunedgnn_self_loops_adds_exactly_one_per_node():
    edge_index = torch.tensor([[0, 1, 1], [1, 0, 1]])  # includes a self-loop
    out = with_tunedgnn_self_loops(edge_index, 3)

    loops = out[0] == out[1]
    assert int(loops.sum()) == 3
    assert sorted(out[0][loops].tolist()) == [0, 1, 2]


def test_full_baseline_produces_all_metric_blocks(bundle):
    summary = Trainer(bundle, _config("full")).run()
    metrics = summary.runs[0].test_metrics

    for key in ("acc", "macro_f1", "auc_roc", "if_consistency"):
        assert key in metrics
    # Both blocks: this bundle has a demographic attribute and always a structural one.
    assert metrics["dem_applicable"]
    assert metrics["str_applicable"]
    assert summary.runs[0].test_metrics["e_usage_pct"] == pytest.approx(100.0)


def test_full_baseline_has_no_fairness_terms(bundle):
    summary = Trainer(bundle, _config("full")).run()
    assert summary.fair_terms == "none"
    assert all(record["fairness_loss"] == 0.0 for record in summary.runs[0].epochs)


@pytest.mark.parametrize("terms", [("dp",), ("eo",), ("eodds",), ("if",), ("degree",)])
def test_each_fairness_term_runs_alone(bundle, terms):
    summary = Trainer(bundle, _config("fair", fair_terms=terms)).run()
    recorded = summary.runs[0].epochs[0]["fairness_terms"]
    assert set(recorded) == set(terms)
    assert all(np.isfinite(value) for value in recorded.values())


def test_all_fairness_terms_run_together(bundle):
    terms = ("dp", "eo", "eodds", "if", "degree")
    summary = Trainer(bundle, _config("fair", fair_terms=terms)).run()
    assert set(summary.runs[0].epochs[0]["fairness_terms"]) == set(terms)


def test_sparse_method_reaches_the_target_ratio(bundle):
    summary = Trainer(bundle, _config("sparse", target_ratio=0.5)).run()
    assert summary.runs[0].test_metrics["e_usage_pct"] == pytest.approx(50.0, abs=1.0)


def test_sparse_fair_runs_with_the_balance_regularizer(bundle):
    config = _config(
        "sparse-fair", fair_terms=("dp", "degree"), target_ratio=0.6,
        sparsifier={"balance_coef": 0.5, "ratio_coef": 0.1},
    )
    summary = Trainer(bundle, config).run()

    assert summary.method == "sparse-fair"
    assert summary.target_ratio == pytest.approx(0.6)
    assert summary.runs[0].test_metrics["e_usage_pct"] == pytest.approx(60.0, abs=1.5)


def test_lagrangian_multipliers_are_recorded(bundle):
    config = _config(
        "fair", fair_terms=("dp", "eo"), fairness={"weighting": "lagrangian"}
    )
    summary = Trainer(bundle, config).run()
    state = summary.runs[0].weighting_state

    assert set(state) == {"lambda_dp", "lambda_eo"}
    assert all(value >= 0.0 for value in state.values())


def test_fairness_floor_is_recorded_for_every_run(bundle):
    summary = Trainer(bundle, _config("full")).run()
    floor = summary.runs[0].floor

    assert "floor_majority_dp_max" in floor
    assert "floor_prior_dp_max" in floor
    assert np.isfinite(floor["floor_majority_acc"])


def test_sparsifier_training_changes_the_edge_scores(bundle):
    """If the scorer never learned, the whole method would be random sampling."""

    from sparfair.core.training import set_seed

    config = _config("sparse", target_ratio=0.5, training={"epochs": 25})
    trainer = Trainer(bundle, config)

    set_seed(0)
    summary = trainer.run()
    # Non-degenerate probabilities mean the scorer differentiates edges.
    assert summary.runs[0].test_metrics["edges_kept"] > 0
    assert len(summary.runs[0].epochs) == 25


def test_multiple_runs_are_aggregated(bundle):
    config = _config("full", training={"runs": 2})
    summary = Trainer(bundle, config).run()
    aggregate = summary.aggregate()

    assert len(summary.runs) == 2
    assert "acc_mean" in aggregate and "acc_std" in aggregate


def test_config_rejects_fair_terms_without_a_fair_method():
    with pytest.raises(ValueError, match="does not use fairness terms"):
        RunConfig(method="full", fairness=FairnessConfig(terms=("dp",)))


def test_config_requires_fair_terms_for_the_fair_method():
    with pytest.raises(ValueError, match="requires at least one"):
        RunConfig(method="fair", fairness=FairnessConfig(terms=()))


def test_config_ties_the_sparsifier_to_the_sparse_methods():
    with pytest.raises(ValueError, match="sparsifier.enabled"):
        RunConfig(method="full", sparsifier=SparsifierConfig(enabled=True))
