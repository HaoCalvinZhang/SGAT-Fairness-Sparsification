"""Differentiable surrogates for the fairness metrics (Context.md section 5).

Each term takes ``logits``, ``y``, ``S`` and an index set, works on
``p = softmax(logits)`` instead of a hard ``argmax``, and reduces via scatter-based
group means so the cost is ``O(N)`` and minibatching needs no special handling.

The surrogates are squared gaps rather than absolute ones: they share the same
zero set as the hard metrics but have a continuous gradient at the optimum, which
matters because the whole point is to sit *at* parity rather than oscillate
around it.  ``tests/test_fair_losses.py`` asserts each surrogate tracks its hard
metric as predictions sharpen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.utils import scatter

from ..config.configs import FairnessConfig

EPSILON = 1e-12


def _group_means(
    values: Tensor,
    groups: Tensor,
    num_groups: int,
) -> tuple[Tensor, Tensor]:
    """Per-group mean of ``values`` plus each group's population count."""

    counts = scatter(
        torch.ones_like(values[:, :1]), groups, dim=0, dim_size=num_groups, reduce="sum"
    )
    totals = scatter(values, groups, dim=0, dim_size=num_groups, reduce="sum")
    return totals / counts.clamp(min=EPSILON), counts.reshape(-1)


def _pairwise_gap(
    means: Tensor,
    counts: Tensor,
    *,
    reduction: str,
    beta: float,
) -> Tensor:
    """Reduce a ``[num_groups, num_classes]`` rate table to one scalar penalty.

    Groups with no support in this batch are dropped rather than contributing a
    spurious zero rate.
    """

    supported = counts > 0
    if int(supported.sum()) < 2:
        return means.sum() * 0.0
    means = means[supported]

    # Squared gap for every ordered pair of groups, per class.
    differences = means.unsqueeze(0) - means.unsqueeze(1)  # [G, G, C]
    squared = differences.pow(2)
    num_groups = means.size(0)
    pair_mask = torch.triu(
        torch.ones(num_groups, num_groups, device=means.device, dtype=torch.bool),
        diagonal=1,
    )
    per_class = squared[pair_mask].sum(dim=0)  # [C]

    if reduction == "softmax":
        # Smooth max over classes: log-sum-exp with temperature beta.
        return torch.logsumexp(per_class * beta, dim=0) / beta
    return per_class.mean()


def demographic_parity_loss(
    probabilities: Tensor,
    groups: Tensor,
    num_groups: int,
    *,
    reduction: str = "mean",
    beta: float = 10.0,
) -> Tensor:
    """Soft DP: gap between per-group mean predicted class probabilities."""

    means, counts = _group_means(probabilities, groups, num_groups)
    return _pairwise_gap(means, counts, reduction=reduction, beta=beta)


def equal_opportunity_loss(
    probabilities: Tensor,
    y: Tensor,
    groups: Tensor,
    num_groups: int,
    num_classes: int,
    *,
    reduction: str = "mean",
    beta: float = 10.0,
    negatives: bool = False,
) -> Tensor:
    """Soft EO: per-class TPR gap (or FPR gap when ``negatives`` is set).

    Restricting to ``y == c`` per class means each class contributes its own
    conditional rate table; the terms are averaged so classes with few positives
    do not dominate.
    """

    penalties: list[Tensor] = []
    for label in range(num_classes):
        selector = (y != label) if negatives else (y == label)
        if not bool(selector.any()):
            continue
        column = probabilities[selector][:, label : label + 1]
        means, counts = _group_means(column, groups[selector], num_groups)
        penalties.append(_pairwise_gap(means, counts, reduction="mean", beta=beta))
    if not penalties:
        return probabilities.sum() * 0.0
    stacked = torch.stack(penalties)
    if reduction == "softmax":
        return torch.logsumexp(stacked * beta, dim=0) / beta
    return stacked.mean()


def equalized_odds_loss(
    probabilities: Tensor,
    y: Tensor,
    groups: Tensor,
    num_groups: int,
    num_classes: int,
    *,
    reduction: str = "mean",
    beta: float = 10.0,
) -> Tensor:
    """Soft equalized odds: the TPR gap plus the FPR gap."""

    tpr = equal_opportunity_loss(
        probabilities, y, groups, num_groups, num_classes,
        reduction=reduction, beta=beta, negatives=False,
    )
    fpr = equal_opportunity_loss(
        probabilities, y, groups, num_groups, num_classes,
        reduction=reduction, beta=beta, negatives=True,
    )
    return tpr + fpr


def individual_fairness_loss(
    probabilities: Tensor,
    pairs: Tensor,
    *,
    max_pairs: int | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Soft local consistency: squared prediction distance over similar pairs.

    Sub-sampling the pair list per step keeps the cost independent of graph size
    while remaining an unbiased estimate of the full mean.
    """

    if pairs.numel() == 0:
        return probabilities.sum() * 0.0
    if max_pairs is not None and pairs.size(1) > int(max_pairs):
        chosen = torch.randint(
            0, pairs.size(1), (int(max_pairs),),
            device=pairs.device, generator=generator,
        )
        pairs = pairs[:, chosen]
    left = probabilities[pairs[0]]
    right = probabilities[pairs[1]]
    return (left - right).pow(2).sum(dim=1).mean()


def degree_fairness_loss(
    probabilities: Tensor,
    logits: Tensor,
    y: Tensor,
    groups: Tensor,
    num_groups: int,
    num_classes: int,
    *,
    reduction: str = "mean",
    beta: float = 10.0,
) -> Tensor:
    """Structural fairness: DP + EO on degree groups, plus a loss-balance term.

    The loss-balance term ``|CE_low - CE_high|`` is what actually targets the
    accuracy gap: parity of *predicted rates* alone does not stop the model from
    simply being worse on the graph-poor tail.
    """

    parity = demographic_parity_loss(
        probabilities, groups, num_groups, reduction=reduction, beta=beta
    )
    opportunity = equal_opportunity_loss(
        probabilities, y, groups, num_groups, num_classes,
        reduction=reduction, beta=beta,
    )

    per_node = F.cross_entropy(logits, y.clamp(min=0), reduction="none")
    means, counts = _group_means(per_node.reshape(-1, 1), groups, num_groups)
    supported = counts > 0
    balance = (
        (means[supported].max() - means[supported].min()).abs()
        if int(supported.sum()) >= 2
        else per_node.sum() * 0.0
    )
    return parity + opportunity + balance


def multilabel_parity_loss(
    probabilities: Tensor,
    groups: Tensor,
    num_groups: int,
    *,
    reduction: str = "mean",
    beta: float = 10.0,
) -> Tensor:
    """Soft DP for multi-label targets: per-task positive-rate gap.

    ``probabilities`` here are per-task sigmoids, not a simplex, so each column
    is its own binary rate and the gaps are averaged across tasks.
    """

    means, counts = _group_means(probabilities, groups, num_groups)
    return _pairwise_gap(means, counts, reduction=reduction, beta=beta)


def multilabel_opportunity_loss(
    probabilities: Tensor,
    y: Tensor,
    groups: Tensor,
    num_groups: int,
    *,
    reduction: str = "mean",
    beta: float = 10.0,
    negatives: bool = False,
) -> Tensor:
    """Soft EO / FPR-gap for multi-label targets, conditioned per task."""

    penalties: list[Tensor] = []
    for task in range(probabilities.size(1)):
        observed = torch.isfinite(y[:, task]) & (y[:, task] >= 0)
        target = (y[:, task] < 0.5) if negatives else (y[:, task] >= 0.5)
        selector = observed & target
        if not bool(selector.any()):
            continue
        column = probabilities[selector][:, task : task + 1]
        means, counts = _group_means(column, groups[selector], num_groups)
        penalties.append(_pairwise_gap(means, counts, reduction="mean", beta=beta))
    if not penalties:
        return probabilities.sum() * 0.0
    stacked = torch.stack(penalties)
    if reduction == "softmax":
        return torch.logsumexp(stacked * beta, dim=0) / beta
    return stacked.mean()


def multilabel_degree_loss(
    probabilities: Tensor,
    logits: Tensor,
    y: Tensor,
    groups: Tensor,
    num_groups: int,
    *,
    reduction: str = "mean",
    beta: float = 10.0,
) -> Tensor:
    """Structural fairness for multi-label targets, incl. the loss-balance term."""

    parity = multilabel_parity_loss(
        probabilities, groups, num_groups, reduction=reduction, beta=beta
    )
    opportunity = multilabel_opportunity_loss(
        probabilities, y, groups, num_groups, reduction=reduction, beta=beta
    )
    observed = torch.isfinite(y) & (y >= 0)
    per_element = F.binary_cross_entropy_with_logits(
        logits, torch.nan_to_num(y, nan=0.0).clamp(min=0.0).float(), reduction="none"
    )
    per_node = (per_element * observed.float()).sum(dim=1) / observed.float().sum(
        dim=1
    ).clamp(min=1.0)
    means, counts = _group_means(per_node.reshape(-1, 1), groups, num_groups)
    supported = counts > 0
    balance = (
        (means[supported].max() - means[supported].min()).abs()
        if int(supported.sum()) >= 2
        else per_node.sum() * 0.0
    )
    return parity + opportunity + balance


@dataclass
class FairnessTermValues:
    """Raw (unweighted) value of each enabled term, for logging and constraints."""

    values: dict[str, Tensor] = field(default_factory=dict)

    def detached(self) -> dict[str, float]:
        return {name: float(value.detach()) for name, value in self.values.items()}


class FairnessObjective(torch.nn.Module):
    """Composes the enabled fairness terms into one scalar penalty.

    Three weighting schemes (Context.md R2):

    ``fixed``        user-specified lambda per term.
    ``uncertainty``  Kendall et al. homoscedastic weighting with a learnable
                     ``log sigma`` per term -- no sweep required.
    ``lagrangian``   treats each term as a constraint ``L_i <= eps_i`` with a
                     multiplier raised by projected gradient ascent.  This is the
                     recommended setting for the all-terms run because it states
                     the actual goal (maximize accuracy subject to holding
                     fairness) rather than guessing a trade-off scalar.
    """

    def __init__(
        self, config: FairnessConfig, num_classes: int, multilabel: bool = False
    ):
        super().__init__()
        self.config = config
        self.num_classes = int(num_classes)
        self.multilabel = bool(multilabel)
        self.terms = tuple(config.terms)
        if config.weighting == "uncertainty" and self.terms:
            self.log_sigma = torch.nn.Parameter(torch.zeros(len(self.terms)))
        else:
            self.log_sigma = None
        if config.weighting == "lagrangian" and self.terms:
            self.register_buffer(
                "multipliers", torch.ones(len(self.terms), dtype=torch.float)
            )
        else:
            self.multipliers = None
        self._ema_state: dict[str, Tensor] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.terms)

    def term_values(
        self,
        *,
        logits: Tensor,
        y: Tensor,
        index: Tensor,
        groups: Tensor,
        num_groups: int,
        structural_groups: Tensor | None = None,
        num_structural_groups: int = 0,
        if_pairs: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> FairnessTermValues:
        """Evaluate every enabled term on the given index set."""

        result = FairnessTermValues()
        if not self.terms:
            return result

        if self.multilabel:
            return self._multilabel_term_values(
                logits=logits, y=y, index=index, groups=groups,
                num_groups=num_groups, structural_groups=structural_groups,
                num_structural_groups=num_structural_groups,
                if_pairs=if_pairs, generator=generator,
            )

        config = self.config
        # Group terms need both a label and a known group.
        selected = index[(y[index] >= 0) & (groups[index] >= 0)]
        subset_logits = logits[selected]
        subset_probabilities = torch.softmax(subset_logits, dim=-1)
        subset_y = y[selected]
        subset_groups = groups[selected]

        for term in self.terms:
            if term == "dp":
                value = demographic_parity_loss(
                    subset_probabilities, subset_groups, num_groups,
                    reduction=config.reduction, beta=config.reduction_beta,
                )
            elif term == "eo":
                value = equal_opportunity_loss(
                    subset_probabilities, subset_y, subset_groups, num_groups,
                    self.num_classes, reduction=config.reduction,
                    beta=config.reduction_beta,
                )
            elif term == "eodds":
                value = equalized_odds_loss(
                    subset_probabilities, subset_y, subset_groups, num_groups,
                    self.num_classes, reduction=config.reduction,
                    beta=config.reduction_beta,
                )
            elif term == "if":
                # Individual fairness is a property of the whole prediction
                # field, so it uses every node rather than the split.
                value = individual_fairness_loss(
                    torch.softmax(logits, dim=-1),
                    if_pairs if if_pairs is not None
                    else torch.zeros((2, 0), dtype=torch.long, device=logits.device),
                    max_pairs=config.if_pairs_per_step,
                    generator=generator,
                )
            elif term == "degree":
                if structural_groups is None or num_structural_groups < 2:
                    value = logits.sum() * 0.0
                else:
                    degree_index = index[
                        (y[index] >= 0) & (structural_groups[index] >= 0)
                    ]
                    value = degree_fairness_loss(
                        torch.softmax(logits[degree_index], dim=-1),
                        logits[degree_index],
                        y[degree_index],
                        structural_groups[degree_index],
                        num_structural_groups,
                        self.num_classes,
                        reduction=config.reduction,
                        beta=config.reduction_beta,
                    )
            else:  # pragma: no cover - guarded by FairnessConfig validation
                raise AssertionError(term)

            if config.ema > 0.0:
                value = self._apply_ema(term, value)
            result.values[term] = value
        return result

    def _multilabel_term_values(
        self,
        *,
        logits: Tensor,
        y: Tensor,
        index: Tensor,
        groups: Tensor,
        num_groups: int,
        structural_groups: Tensor | None,
        num_structural_groups: int,
        if_pairs: Tensor | None,
        generator: torch.Generator | None,
    ) -> FairnessTermValues:
        """Same five terms, routed through the per-task binary formulations."""

        config = self.config
        result = FairnessTermValues()
        selected = index[groups[index] >= 0]
        subset_logits = logits[selected]
        subset_probabilities = torch.sigmoid(subset_logits)
        subset_y = y[selected]
        subset_groups = groups[selected]

        for term in self.terms:
            if term == "dp":
                value = multilabel_parity_loss(
                    subset_probabilities, subset_groups, num_groups,
                    reduction=config.reduction, beta=config.reduction_beta,
                )
            elif term == "eo":
                value = multilabel_opportunity_loss(
                    subset_probabilities, subset_y, subset_groups, num_groups,
                    reduction=config.reduction, beta=config.reduction_beta,
                )
            elif term == "eodds":
                value = multilabel_opportunity_loss(
                    subset_probabilities, subset_y, subset_groups, num_groups,
                    reduction=config.reduction, beta=config.reduction_beta,
                ) + multilabel_opportunity_loss(
                    subset_probabilities, subset_y, subset_groups, num_groups,
                    reduction=config.reduction, beta=config.reduction_beta,
                    negatives=True,
                )
            elif term == "if":
                value = individual_fairness_loss(
                    torch.sigmoid(logits),
                    if_pairs if if_pairs is not None
                    else torch.zeros((2, 0), dtype=torch.long, device=logits.device),
                    max_pairs=config.if_pairs_per_step,
                    generator=generator,
                )
            elif term == "degree":
                if structural_groups is None or num_structural_groups < 2:
                    value = logits.sum() * 0.0
                else:
                    degree_index = index[structural_groups[index] >= 0]
                    value = multilabel_degree_loss(
                        torch.sigmoid(logits[degree_index]),
                        logits[degree_index],
                        y[degree_index],
                        structural_groups[degree_index],
                        num_structural_groups,
                        reduction=config.reduction,
                        beta=config.reduction_beta,
                    )
            else:  # pragma: no cover - guarded by FairnessConfig validation
                raise AssertionError(term)

            if config.ema > 0.0:
                value = self._apply_ema(term, value)
            result.values[term] = value
        return result

    def _apply_ema(self, term: str, value: Tensor) -> Tensor:
        """Blend in the running estimate so small batches do not thrash.

        The stored state is detached, so gradients flow only through the current
        batch's contribution.
        """

        decay = float(self.config.ema)
        previous = self._ema_state.get(term)
        if previous is None:
            self._ema_state[term] = value.detach()
            return value
        blended = decay * previous + (1.0 - decay) * value
        self._ema_state[term] = blended.detach()
        return blended

    def combine(self, term_values: FairnessTermValues) -> Tensor:
        """Weighted sum of the enabled terms."""

        if not term_values.values:
            return torch.zeros(())
        total = None
        for position, term in enumerate(self.terms):
            value = term_values.values[term]
            if self.config.weighting == "uncertainty":
                precision = torch.exp(-self.log_sigma[position])
                contribution = 0.5 * precision * value + 0.5 * self.log_sigma[position]
            elif self.config.weighting == "lagrangian":
                contribution = self.multipliers[position].detach() * value
            else:
                contribution = self.config.weight_for(term) * value
            total = contribution if total is None else total + contribution
        return total

    @torch.no_grad()
    def update_multipliers(self, term_values: FairnessTermValues) -> None:
        """Projected gradient ascent on the Lagrangian multipliers.

        Called once per optimizer step, *after* the model update: raising the
        multiplier for a violated constraint and lowering it for a satisfied one
        is exactly dual ascent on ``max_lambda min_theta CE + sum lambda(L - eps)``.
        """

        if self.config.weighting != "lagrangian" or self.multipliers is None:
            return
        for position, term in enumerate(self.terms):
            value = term_values.values.get(term)
            if value is None:
                continue
            violation = float(value.detach()) - self.config.target_for(term)
            updated = self.multipliers[position] + self.config.constraint_lr * violation
            self.multipliers[position] = updated.clamp(min=0.0, max=1e4)

    def multiplier_state(self) -> dict[str, float]:
        if self.config.weighting == "lagrangian" and self.multipliers is not None:
            return {
                f"lambda_{term}": float(self.multipliers[position])
                for position, term in enumerate(self.terms)
            }
        if self.config.weighting == "uncertainty" and self.log_sigma is not None:
            return {
                f"sigma_{term}": float(torch.exp(self.log_sigma[position]))
                for position, term in enumerate(self.terms)
            }
        return {term: self.config.weight_for(term) for term in self.terms}
