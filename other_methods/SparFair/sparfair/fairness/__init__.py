"""Fairness metrics, differentiable surrogates, and degradation diagnostics."""

from .diagnostics import (
    FairnessFloor,
    SensitiveProbe,
    fairness_floor,
    is_degenerate,
    sensitive_leakage,
)
from .losses import (
    FairnessObjective,
    FairnessTermValues,
    degree_fairness_loss,
    demographic_parity_loss,
    equal_opportunity_loss,
    equalized_odds_loss,
    individual_fairness_loss,
)
from .metrics import (
    EvaluationResult,
    GroupFairnessResult,
    evaluate,
    group_fairness,
    individual_fairness,
    similar_node_pairs,
)

__all__ = [
    "EvaluationResult",
    "FairnessFloor",
    "FairnessObjective",
    "FairnessTermValues",
    "GroupFairnessResult",
    "SensitiveProbe",
    "degree_fairness_loss",
    "demographic_parity_loss",
    "equal_opportunity_loss",
    "equalized_odds_loss",
    "evaluate",
    "fairness_floor",
    "group_fairness",
    "individual_fairness",
    "individual_fairness_loss",
    "is_degenerate",
    "sensitive_leakage",
    "similar_node_pairs",
]
