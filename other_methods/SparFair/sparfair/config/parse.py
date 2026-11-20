"""Command-line parsing: argparse surface -> the dataclasses in configs.py."""

from __future__ import annotations

import argparse

from .configs import (
    FAIR_REDUCTIONS,
    FAIR_TERMS,
    FAIR_WEIGHTINGS,
    METHODS,
    NEIGHBOR_BACKENDS,
    SAMPLERS,
    SENSITIVE_KINDS,
    DatasetConfig,
    FairnessConfig,
    RunConfig,
    SensitiveConfig,
    SparsifierConfig,
    TrainingConfig,
)
from .configs import FB100_TASKS, TRAIN_MODES
from .presets import get_preset


def _float_list(value: str) -> tuple[float, ...]:
    return tuple(float(part) for part in str(value).split(",") if part.strip())


def _int_list(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in str(value).split(",") if part.strip())


def _fair_terms(value: str) -> tuple[str, ...]:
    raw = str(value).strip().lower()
    if raw in {"", "none"}:
        return ()
    if raw == "all":
        return tuple(FAIR_TERMS)
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sparfair",
        description="Fairness-aware supervised graph sparsification for GNNs",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="train and evaluate one configuration")
    _add_run_args(run)

    info = subparsers.add_parser("info", help="print dataset and sensitive-attribute summary")
    info.add_argument("--dataset", required=True)
    info.add_argument("--data-root", default=None)
    info.add_argument("--fb100-task", default="fair-year", choices=FB100_TASKS)
    info.add_argument("--fb100-year-bins", type=int, default=4)
    info.add_argument("--split-protocol", default="tunedgnn")
    info.add_argument("--seed", type=int, default=42)
    info.add_argument("--degree-quantile", type=float, default=0.2)

    subparsers.add_parser("datasets", help="list every dataset name SparFair accepts")

    return parser


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("experiment")
    group.add_argument("--method", default="full", choices=METHODS)
    group.add_argument("--dataset", default="cora")
    group.add_argument("--model", default="gcn", choices=("gcn", "sage", "gat"))
    group.add_argument("--tag", default="", help="free-form label recorded in the summary")
    group.add_argument("--output-dir", default=None)
    group.add_argument(
        "--preset-profile",
        default="original",
        choices=("original", "paper"),
        help="which tunedGNN preset table to draw defaults from",
    )
    group.add_argument(
        "--no-preset",
        action="store_true",
        help="ignore the tunedGNN preset and use explicit flags/defaults only",
    )

    data = parser.add_argument_group("data")
    data.add_argument("--data-root", default=None)
    data.add_argument("--split-protocol", default="tunedgnn",
                      choices=("tunedgnn", "native", "random"))
    data.add_argument("--train-ratio", type=float, default=0.5)
    data.add_argument("--valid-ratio", type=float, default=0.25)
    data.add_argument("--fb100-task", default="fair-year", choices=FB100_TASKS)
    data.add_argument("--fb100-year-bins", type=int, default=4)

    sens = parser.add_argument_group("sensitive attribute")
    sens.add_argument("--sensitive", default="auto", choices=SENSITIVE_KINDS,
                      help="which S the group-fairness terms optimize")
    sens.add_argument("--degree-quantile", type=float, default=0.2,
                      help="low-degree group cutoff for the structural attribute")
    sens.add_argument("--sensitive-feature", type=int, default=None,
                      help="binarize this feature column at the median and use it as S")

    train = parser.add_argument_group("training (None -> tunedGNN preset)")
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--runs", type=int, default=None)
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--device", default="auto")
    train.add_argument("--cpu", action="store_true")
    train.add_argument("--hidden-channels", type=int, default=None)
    train.add_argument("--num-layers", type=int, default=None)
    train.add_argument("--heads", type=int, default=None)
    train.add_argument("--dropout", type=float, default=None)
    train.add_argument("--input-dropout", type=float, default=None)
    train.add_argument("--learning-rate", type=float, default=None)
    train.add_argument("--weight-decay", type=float, default=None)
    train.add_argument("--optimizer", default=None, choices=(None, "adam", "adamw"))
    train.add_argument("--metric", default=None, choices=(None, "acc", "rocauc"))
    train.add_argument("--train-mode", default="auto", choices=TRAIN_MODES)
    train.add_argument("--partition-parts", type=int, default=None)
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--eval-batch-size", type=int, default=None)
    train.add_argument("--neighbor-fanouts", type=_int_list, default=None)
    train.add_argument("--pre-linear", action="store_true", default=None)
    train.add_argument("--residual", dest="residual_connections",
                       action="store_true", default=None)
    train.add_argument("--layer-norm", action="store_true", default=None)
    train.add_argument("--batch-norm", action="store_true", default=None)
    train.add_argument("--jumping-knowledge", action="store_true", default=None)
    train.add_argument("--eval-every", type=int, default=1)
    train.add_argument("--eval-start-epoch", type=int, default=1)
    train.add_argument("--log-every", type=int, default=10)
    train.add_argument("--checkpoint-dir", default=None)

    fair = parser.add_argument_group("fairness objective")
    fair.add_argument("--fair-terms", type=_fair_terms, default=(),
                      help=f"none | all | comma-separated subset of {','.join(FAIR_TERMS)}")
    fair.add_argument("--fair-weights", type=_float_list, default=(),
                      help="one weight per --fair-terms entry (default 1.0 each)")
    fair.add_argument("--fair-weighting", default="fixed", choices=FAIR_WEIGHTINGS)
    fair.add_argument("--fair-reduction", default="mean", choices=FAIR_REDUCTIONS)
    fair.add_argument("--fair-reduction-beta", type=float, default=10.0)
    fair.add_argument("--fair-ema", type=float, default=0.0)
    fair.add_argument("--fair-apply-to", default="auto",
                      choices=("auto", "demographic", "structural"))
    fair.add_argument("--constraint-targets", type=_float_list, default=(0.01,),
                      help="lagrangian epsilon per term (scalar broadcasts)")
    fair.add_argument("--constraint-lr", type=float, default=0.05)
    fair.add_argument("--if-topk", type=int, default=10)
    fair.add_argument("--if-candidate-fanout", type=int, default=16)
    fair.add_argument("--if-pairs-per-step", type=int, default=20000)

    sp = parser.add_argument_group("supervised sparsifier")
    sp.add_argument("--target-ratio", type=float, default=0.5)
    sp.add_argument("--sparsifier-hidden", type=int, default=64)
    sp.add_argument("--encoder-layers", type=int, default=1)
    sp.add_argument("--encoder-fanouts", type=_int_list, default=(10,))
    sp.add_argument("--sparsifier-dropout", type=float, default=0.2)
    sp.add_argument("--sparsifier-lr", type=float, default=1e-3)
    sp.add_argument("--sparsifier-weight-decay", type=float, default=0.0)
    sp.add_argument("--sampler", default="gumbel-topk", choices=SAMPLERS)
    sp.add_argument("--neighbor-backend", default="native", choices=NEIGHBOR_BACKENDS)
    sp.add_argument("--temperature-init", type=float, default=0.7)
    sp.add_argument("--temperature-min", type=float, default=0.5)
    sp.add_argument("--degree-prior-coef", type=float, default=0.0)
    sp.add_argument("--no-sensitive-feature", dest="use_sensitive_feature",
                    action="store_false", default=True,
                    help="drop the 1[S_u == S_v] input to the edge scorer")
    sp.add_argument("--conditional-update", action="store_true")
    sp.add_argument("--ratio-coef", type=float, default=0.0)
    sp.add_argument("--homophily-coef", type=float, default=0.0)
    sp.add_argument("--consistency-coef", type=float, default=0.0)
    sp.add_argument("--balance-coef", type=float, default=0.0,
                    help="weight of the group-balanced neighborhood regularizer")
    sp.add_argument("--balance-target", default="prior", choices=("prior", "half"))

    diag = parser.add_argument_group("diagnostics")
    diag.add_argument("--leakage-diagnostic", action="store_true",
                      help="train a probe GNN to predict S and report its AUC (R5)")


def build_run_config(args: argparse.Namespace) -> RunConfig:
    """Resolve argparse output into a validated :class:`RunConfig`."""

    preset = None if args.no_preset else get_preset(args.dataset, args.model,
                                                    args.preset_profile)

    def resolved(name: str, fallback):
        value = getattr(args, name, None)
        if value is not None:
            return value
        if preset is not None:
            preset_value = getattr(preset, name, None)
            if preset_value is not None:
                return preset_value
        return fallback

    seed = resolved("seed", 42)
    train_mode = args.train_mode
    if train_mode == "auto":
        train_mode = str(getattr(preset, "train_mode", "full")) if preset else "full"

    fanouts = resolved("neighbor_fanouts", (15, 10))
    num_layers = resolved("num_layers", 3)

    training = TrainingConfig(
        epochs=resolved("epochs", 500),
        runs=resolved("runs", 1),
        seed=seed,
        device="cpu" if args.cpu else args.device,
        model=args.model,
        model_profile=resolved("model_profile", "auto"),
        hidden_channels=resolved("hidden_channels", 256),
        num_layers=num_layers,
        heads=resolved("heads", 1),
        dropout=resolved("dropout", 0.5),
        input_dropout=resolved("input_dropout", 0.0),
        pre_linear=bool(resolved("pre_linear", False)),
        residual_connections=bool(resolved("residual_connections", False)),
        layer_norm=bool(resolved("layer_norm", False)),
        batch_norm=bool(resolved("batch_norm", False)),
        jumping_knowledge=bool(resolved("jumping_knowledge", False)),
        learning_rate=resolved("learning_rate", 1e-3),
        weight_decay=resolved("weight_decay", 5e-4),
        optimizer=resolved("optimizer", "adam"),
        lr_scheduler=resolved("lr_scheduler", "none"),
        metric=resolved("metric", "acc"),
        train_mode=train_mode,
        partition_parts=resolved("partition_parts", None),
        batch_size=resolved("batch_size", 1024) or 1024,
        eval_batch_size=resolved("eval_batch_size", 4096) or 4096,
        neighbor_fanouts=tuple(fanouts),
        eval_neighbor_fanouts=None,
        eval_every=args.eval_every,
        eval_start_epoch=args.eval_start_epoch,
        log_every=args.log_every,
        checkpoint_dir=args.checkpoint_dir,
    )

    fairness = FairnessConfig(
        terms=tuple(args.fair_terms),
        weights=tuple(args.fair_weights),
        weighting=args.fair_weighting,
        reduction=args.fair_reduction,
        reduction_beta=args.fair_reduction_beta,
        ema=args.fair_ema,
        if_topk=args.if_topk,
        if_candidate_fanout=args.if_candidate_fanout,
        if_pairs_per_step=args.if_pairs_per_step,
        constraint_targets=tuple(args.constraint_targets),
        constraint_lr=args.constraint_lr,
        apply_to=args.fair_apply_to,
    )

    sparsifier = SparsifierConfig(
        enabled=args.method in {"sparse", "sparse-fair"},
        target_ratio=args.target_ratio,
        hidden_channels=args.sparsifier_hidden,
        encoder_layers=args.encoder_layers,
        encoder_fanouts=tuple(args.encoder_fanouts),
        dropout=args.sparsifier_dropout,
        learning_rate=args.sparsifier_lr,
        weight_decay=args.sparsifier_weight_decay,
        sampler=args.sampler,
        neighbor_backend=args.neighbor_backend,
        temperature_init=args.temperature_init,
        temperature_min=args.temperature_min,
        degree_prior_coef=args.degree_prior_coef,
        use_sensitive_feature=args.use_sensitive_feature,
        conditional_update=args.conditional_update,
        ratio_coef=args.ratio_coef,
        homophily_coef=args.homophily_coef,
        consistency_coef=args.consistency_coef,
        balance_coef=args.balance_coef,
        balance_target=args.balance_target,
    )

    return RunConfig(
        method=args.method,
        dataset=DatasetConfig(
            dataset=args.dataset,
            data_root=args.data_root,
            seed=seed,
            train_ratio=args.train_ratio,
            valid_ratio=args.valid_ratio,
            split_protocol=args.split_protocol,
            fb100_task=args.fb100_task,
            fb100_year_bins=args.fb100_year_bins,
        ),
        sensitive=SensitiveConfig(
            kind=args.sensitive,
            degree_quantile=args.degree_quantile,
            feature_column=args.sensitive_feature,
        ),
        fairness=fairness,
        sparsifier=sparsifier,
        training=training,
        output_dir=args.output_dir,
        tag=args.tag,
        leakage_diagnostic=args.leakage_diagnostic,
    )
