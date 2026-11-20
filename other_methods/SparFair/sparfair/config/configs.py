"""Typed configuration objects for a SparFair run."""

from __future__ import annotations

from dataclasses import dataclass, field

METHODS = ("full", "fair", "sparse", "sparse-fair")
FAIR_TERMS = ("dp", "eo", "eodds", "if", "degree")
FAIR_WEIGHTINGS = ("fixed", "uncertainty", "lagrangian")
FAIR_REDUCTIONS = ("mean", "softmax")
SAMPLERS = ("gumbel-topk", "multinomial-st")
NEIGHBOR_BACKENDS = ("native", "pyg")
SENSITIVE_KINDS = ("auto", "demographic", "degree", "none")
FB100_TASKS = ("fair-year", "fair-status", "linkx")
TRAIN_MODES = ("auto", "full", "neighbor", "partition")


@dataclass(frozen=True)
class DatasetConfig:
    dataset: str = "cora"
    data_root: str | None = None
    seed: int = 42
    train_ratio: float = 0.5
    valid_ratio: float = 0.25
    split_protocol: str = "tunedgnn"
    fb100_task: str = "fair-year"
    fb100_year_bins: int = 4

    def __post_init__(self) -> None:
        if self.fb100_task not in FB100_TASKS:
            raise ValueError(f"fb100_task must be one of: {', '.join(FB100_TASKS)}")
        if self.fb100_year_bins < 2:
            raise ValueError("fb100_year_bins must be at least 2")


@dataclass(frozen=True)
class SensitiveConfig:
    """How the protected attribute S is resolved.

    ``auto`` uses the dataset's demographic attribute when one exists and falls
    back to degree groups otherwise.  The structural attribute is *always*
    computed as well, so the structural fairness block is populated for every
    dataset (see Context.md section 4).
    """

    kind: str = "auto"
    degree_quantile: float = 0.2
    feature_column: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in SENSITIVE_KINDS:
            raise ValueError(f"sensitive kind must be one of: {', '.join(SENSITIVE_KINDS)}")
        if not 0.0 < self.degree_quantile < 1.0:
            raise ValueError("degree_quantile must be in (0, 1)")


@dataclass(frozen=True)
class FairnessConfig:
    """Differentiable fairness objective (Context.md section 5)."""

    terms: tuple[str, ...] = ()
    weights: tuple[float, ...] = ()
    weighting: str = "fixed"
    reduction: str = "mean"
    reduction_beta: float = 10.0
    ema: float = 0.0
    # Individual-fairness pair graph.
    if_topk: int = 10
    if_candidate_fanout: int = 16
    if_pairs_per_step: int = 20000
    # Lagrangian constraint targets, one per enabled term (broadcast if scalar).
    constraint_targets: tuple[float, ...] = (0.01,)
    constraint_lr: float = 0.05
    # Which sensitive attribute the group terms use.
    apply_to: str = "auto"  # auto -> demographic when present, else structural

    def __post_init__(self) -> None:
        for term in self.terms:
            if term not in FAIR_TERMS:
                raise ValueError(
                    f"unknown fairness term '{term}'. Available: {', '.join(FAIR_TERMS)}"
                )
        if len(set(self.terms)) != len(self.terms):
            raise ValueError("fairness terms must be unique")
        if self.weights and len(self.weights) != len(self.terms):
            raise ValueError("fair_weights must have one entry per fairness term")
        if self.weighting not in FAIR_WEIGHTINGS:
            raise ValueError(f"weighting must be one of: {', '.join(FAIR_WEIGHTINGS)}")
        if self.reduction not in FAIR_REDUCTIONS:
            raise ValueError(f"reduction must be one of: {', '.join(FAIR_REDUCTIONS)}")
        if not 0.0 <= self.ema < 1.0:
            raise ValueError("ema must be in [0, 1)")
        if self.if_topk < 1:
            raise ValueError("if_topk must be positive")

    @property
    def enabled(self) -> bool:
        return bool(self.terms)

    def weight_for(self, term: str) -> float:
        if not self.weights:
            return 1.0
        return float(self.weights[self.terms.index(term)])

    def target_for(self, term: str) -> float:
        if len(self.constraint_targets) == 1:
            return float(self.constraint_targets[0])
        return float(self.constraint_targets[self.terms.index(term)])


@dataclass(frozen=True)
class SparsifierConfig:
    """Supervised sparsifier (Context.md section 5)."""

    enabled: bool = False
    target_ratio: float = 0.5
    hidden_channels: int = 64
    encoder_layers: int = 1
    encoder_fanouts: tuple[int, ...] = (10,)
    dropout: float = 0.2
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    sampler: str = "gumbel-topk"
    neighbor_backend: str = "native"
    temperature_init: float = 0.7
    temperature_min: float = 0.5
    degree_prior_coef: float = 0.0
    use_sensitive_feature: bool = True
    conditional_update: bool = False
    # Regularizer coefficients.
    ratio_coef: float = 0.0
    homophily_coef: float = 0.0
    consistency_coef: float = 0.0
    balance_coef: float = 0.0
    balance_target: str = "prior"  # "prior" or "half"

    def __post_init__(self) -> None:
        if not 0.0 < self.target_ratio <= 1.0:
            raise ValueError("target_ratio must be in (0, 1]")
        if self.sampler not in SAMPLERS:
            raise ValueError(f"sampler must be one of: {', '.join(SAMPLERS)}")
        if self.neighbor_backend not in NEIGHBOR_BACKENDS:
            raise ValueError(
                f"neighbor_backend must be one of: {', '.join(NEIGHBOR_BACKENDS)}"
            )
        if len(self.encoder_fanouts) != self.encoder_layers:
            raise ValueError("encoder_fanouts must have one entry per encoder layer")
        if self.balance_target not in {"prior", "half"}:
            raise ValueError("balance_target must be 'prior' or 'half'")
        if not 0.0 <= self.degree_prior_coef <= 1.0:
            raise ValueError("degree_prior_coef must be in [0, 1]")


@dataclass(frozen=True)
class TrainingConfig:
    """Downstream GNN training. Field names mirror EDSparse's TrainingConfig."""

    epochs: int = 500
    runs: int = 1
    seed: int = 42
    device: str = "auto"
    model: str = "gcn"
    model_profile: str = "auto"
    hidden_channels: int = 256
    num_layers: int = 3
    heads: int = 1
    dropout: float = 0.5
    input_dropout: float = 0.0
    pre_layer_norm: bool = False
    pre_linear: bool = False
    residual_connections: bool = False
    layer_norm: bool = False
    batch_norm: bool = False
    jumping_knowledge: bool = False
    learning_rate: float = 1e-3
    weight_decay: float = 5e-4
    optimizer: str = "adam"
    lr_scheduler: str = "none"
    lr_scheduler_factor: float = 0.75
    lr_scheduler_patience: int = 50
    metric: str = "acc"
    train_mode: str = "full"
    partition_parts: int | None = None
    batch_size: int = 1024
    eval_batch_size: int = 4096
    neighbor_fanouts: tuple[int, ...] = (15, 10)
    eval_neighbor_fanouts: tuple[int, ...] | None = None
    loader_workers: int = 0
    eval_every: int = 1
    eval_start_epoch: int = 1
    log_every: int = 10
    checkpoint_dir: str | None = None

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.runs < 1:
            raise ValueError("epochs and runs must be positive")
        if self.train_mode not in {"full", "neighbor", "partition"}:
            raise ValueError("train_mode must be 'full', 'neighbor', or 'partition'")
        if self.metric not in {"acc", "rocauc"}:
            raise ValueError("metric must be 'acc' or 'rocauc'")
        if self.optimizer not in {"adam", "adamw"}:
            raise ValueError("optimizer must be 'adam' or 'adamw'")
        if self.lr_scheduler not in {"none", "plateau"}:
            raise ValueError("lr_scheduler must be 'none' or 'plateau'")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least one")


@dataclass(frozen=True)
class RunConfig:
    """Everything one ``sparfair run`` invocation needs."""

    method: str = "full"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    sensitive: SensitiveConfig = field(default_factory=SensitiveConfig)
    fairness: FairnessConfig = field(default_factory=FairnessConfig)
    sparsifier: SparsifierConfig = field(default_factory=SparsifierConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output_dir: str | None = None
    tag: str = ""
    leakage_diagnostic: bool = False

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of: {', '.join(METHODS)}")
        wants_fair = self.method in {"fair", "sparse-fair"}
        if wants_fair and not self.fairness.enabled:
            raise ValueError(
                f"method '{self.method}' requires at least one --fair-terms entry"
            )
        if not wants_fair and self.fairness.enabled:
            raise ValueError(
                f"method '{self.method}' does not use fairness terms; "
                "use --method fair or --method sparse-fair"
            )
        wants_sparse = self.method in {"sparse", "sparse-fair"}
        if wants_sparse != self.sparsifier.enabled:
            raise ValueError(
                "sparsifier.enabled must be True exactly for the sparse methods"
            )
