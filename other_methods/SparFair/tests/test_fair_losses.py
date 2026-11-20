"""Differentiable fairness surrogates: gradients flow and they track the metrics."""

import pytest
import torch

from sparfair.config.configs import FairnessConfig
from sparfair.fairness.losses import (
    FairnessObjective,
    demographic_parity_loss,
    equal_opportunity_loss,
    equalized_odds_loss,
    individual_fairness_loss,
)
from sparfair.fairness.metrics import group_fairness


def _sharpen(logits: torch.Tensor, scale: float) -> torch.Tensor:
    return logits * scale


@pytest.mark.parametrize(
    "loss_fn",
    [
        lambda p, y, s: demographic_parity_loss(p, s, 2),
        lambda p, y, s: equal_opportunity_loss(p, y, s, 2, 2),
        lambda p, y, s: equalized_odds_loss(p, y, s, 2, 2),
    ],
)
def test_group_surrogates_are_differentiable(loss_fn):
    logits = torch.randn(40, 2, requires_grad=True)
    y = torch.randint(0, 2, (40,))
    s = torch.randint(0, 2, (40,))

    loss = loss_fn(torch.softmax(logits, dim=-1), y, s)
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().sum()) > 0.0


def test_dp_surrogate_is_zero_at_exact_parity():
    """Identical per-group predicted rates must give exactly zero penalty."""

    probabilities = torch.tensor(
        [[0.7, 0.3], [0.3, 0.7], [0.7, 0.3], [0.3, 0.7]]
    )
    groups = torch.tensor([0, 0, 1, 1])
    assert float(demographic_parity_loss(probabilities, groups, 2)) == pytest.approx(0.0)


def test_dp_surrogate_grows_with_the_gap():
    groups = torch.tensor([0, 0, 1, 1])
    small = torch.tensor([[0.6, 0.4], [0.6, 0.4], [0.5, 0.5], [0.5, 0.5]])
    large = torch.tensor([[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]])

    assert float(demographic_parity_loss(small, groups, 2)) < float(
        demographic_parity_loss(large, groups, 2)
    )


def test_dp_surrogate_converges_to_the_hard_metric():
    """As predictions sharpen toward one-hot, the surrogate must approach the
    squared hard DP gap -- otherwise it optimizes something other than what we
    report."""

    torch.manual_seed(0)
    base = torch.randn(200, 2)
    y = torch.randint(0, 2, (200,))
    groups = torch.randint(0, 2, (200,))

    sharp = torch.softmax(_sharpen(base, 50.0), dim=-1)
    surrogate = float(demographic_parity_loss(sharp, groups, 2))

    predictions = sharp.argmax(dim=-1).numpy()
    hard = group_fairness(
        y.numpy(), predictions, groups.numpy(), 2, kind="d", name="g"
    )
    # Two classes, one unordered pair, mean over classes: both class columns give
    # the same gap, so the surrogate equals gap^2.
    assert surrogate == pytest.approx(hard.dp_max**2, abs=1e-3)


def test_eo_surrogate_converges_to_the_hard_metric():
    torch.manual_seed(1)
    base = torch.randn(300, 2)
    y = torch.randint(0, 2, (300,))
    groups = torch.randint(0, 2, (300,))

    sharp = torch.softmax(_sharpen(base, 50.0), dim=-1)
    surrogate = float(equal_opportunity_loss(sharp, y, groups, 2, 2))

    hard = group_fairness(
        y.numpy(), sharp.argmax(dim=-1).numpy(), groups.numpy(), 2,
        kind="d", name="g",
    )
    # Mean over the two per-class TPR gaps, each squared.
    assert surrogate == pytest.approx(hard.eo_mean**2, abs=5e-3)


def test_groups_absent_from_the_batch_do_not_fake_a_gap():
    """A group with no members must be dropped, not treated as rate zero."""

    probabilities = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    groups = torch.tensor([0, 0])
    # num_groups=3 but only group 0 is present -> fewer than two supported groups.
    assert float(demographic_parity_loss(probabilities, groups, 3)) == pytest.approx(0.0)


def test_individual_fairness_loss_is_zero_for_identical_predictions():
    probabilities = torch.full((6, 3), 1.0 / 3.0)
    pairs = torch.tensor([[0, 1, 2], [3, 4, 5]])
    assert float(individual_fairness_loss(probabilities, pairs)) == pytest.approx(0.0)


def test_individual_fairness_loss_is_differentiable():
    logits = torch.randn(10, 3, requires_grad=True)
    pairs = torch.tensor([[0, 1, 2], [3, 4, 5]])
    individual_fairness_loss(torch.softmax(logits, dim=-1), pairs).backward()
    assert float(logits.grad.abs().sum()) > 0.0


def test_no_terms_means_no_penalty():
    """``--fair-terms none`` must be numerically identical to the baseline."""

    objective = FairnessObjective(FairnessConfig(terms=()), num_classes=2)
    assert not objective.enabled

    values = objective.term_values(
        logits=torch.randn(5, 2),
        y=torch.randint(0, 2, (5,)),
        index=torch.arange(5),
        groups=torch.randint(0, 2, (5,)),
        num_groups=2,
    )
    assert values.values == {}
    assert float(objective.combine(values)) == 0.0


def test_lagrangian_multiplier_rises_on_violation_and_falls_when_satisfied():
    config = FairnessConfig(
        terms=("dp",), weighting="lagrangian",
        constraint_targets=(0.01,), constraint_lr=1.0,
    )
    objective = FairnessObjective(config, num_classes=2)
    start = float(objective.multipliers[0])

    from sparfair.fairness.losses import FairnessTermValues

    violated = FairnessTermValues(values={"dp": torch.tensor(0.5)})
    objective.update_multipliers(violated)
    raised = float(objective.multipliers[0])
    assert raised > start

    satisfied = FairnessTermValues(values={"dp": torch.tensor(0.0)})
    objective.update_multipliers(satisfied)
    assert float(objective.multipliers[0]) < raised


def test_lagrangian_multipliers_stay_non_negative():
    config = FairnessConfig(
        terms=("dp",), weighting="lagrangian",
        constraint_targets=(1.0,), constraint_lr=10.0,
    )
    objective = FairnessObjective(config, num_classes=2)
    from sparfair.fairness.losses import FairnessTermValues

    for _ in range(10):
        objective.update_multipliers(
            FairnessTermValues(values={"dp": torch.tensor(0.0)})
        )
    assert float(objective.multipliers[0]) >= 0.0


def test_uncertainty_weighting_exposes_learnable_parameters():
    config = FairnessConfig(terms=("dp", "eo"), weighting="uncertainty")
    objective = FairnessObjective(config, num_classes=2)
    assert objective.log_sigma is not None
    assert objective.log_sigma.numel() == 2
    assert objective.log_sigma.requires_grad


def test_all_terms_run_together_and_stay_finite():
    config = FairnessConfig(terms=("dp", "eo", "eodds", "if", "degree"))
    objective = FairnessObjective(config, num_classes=3)
    logits = torch.randn(30, 3, requires_grad=True)

    values = objective.term_values(
        logits=logits,
        y=torch.randint(0, 3, (30,)),
        index=torch.arange(30),
        groups=torch.randint(0, 2, (30,)),
        num_groups=2,
        structural_groups=torch.randint(0, 2, (30,)),
        num_structural_groups=2,
        if_pairs=torch.tensor([[0, 1, 2], [3, 4, 5]]),
    )

    assert set(values.values) == {"dp", "eo", "eodds", "if", "degree"}
    total = objective.combine(values)
    assert torch.isfinite(total)
    total.backward()
    assert torch.isfinite(logits.grad).all()
