"""SparFair command-line entry point."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ..config import (
    ARTIFACTS_ROOT,
    DATA_ROOT,
    RESULTS_ROOT,
    build_parser,
    build_run_config,
    create_runtime_directories,
)
from ..core.results import save_summary
from ..core.training import train
from ..data.datasets import (
    available_datasets,
    dataset_summary,
    load_dataset,
)
from ..data.sensitive import resolve


def _split_cache_root() -> Path:
    return ARTIFACTS_ROOT / "splits"


def _load(args, *, fb100_task: str, fb100_year_bins: int):
    return load_dataset(
        args.data_root or DATA_ROOT,
        args.dataset,
        seed=args.seed if args.seed is not None else 42,
        train_ratio=getattr(args, "train_ratio", 0.5),
        valid_ratio=getattr(args, "valid_ratio", 0.25),
        split_protocol=args.split_protocol,
        fb100_task=fb100_task,
        fb100_year_bins=fb100_year_bins,
        split_cache_root=_split_cache_root(),
    )


def _output_directory(config) -> Path:
    if config.output_dir:
        return Path(config.output_dir)
    terms = ",".join(config.fairness.terms) or "none"
    ratio = (
        f"r{config.sparsifier.target_ratio:g}"
        if config.sparsifier.enabled
        else "rfull"
    )
    parts = [config.method, config.training.model, f"fair-{terms}", ratio]
    if config.tag:
        parts.append(config.tag)
    return RESULTS_ROOT / config.dataset.dataset / "__".join(parts)


def command_run(args) -> int:
    create_runtime_directories()
    config = build_run_config(args)

    bundle = load_dataset(
        config.dataset.data_root or DATA_ROOT,
        config.dataset.dataset,
        seed=config.dataset.seed,
        train_ratio=config.dataset.train_ratio,
        valid_ratio=config.dataset.valid_ratio,
        split_protocol=config.dataset.split_protocol,
        fb100_task=config.dataset.fb100_task,
        fb100_year_bins=config.dataset.fb100_year_bins,
        split_cache_root=_split_cache_root(),
    )
    print(json.dumps(dataset_summary(bundle), indent=2, default=str))

    summary = train(bundle, config)
    output_dir = _output_directory(config)
    json_path, csv_path = save_summary(summary, output_dir)

    aggregate = summary.aggregate()
    print("\n=== result ===")
    print(f"dataset={summary.dataset} method={summary.method} model={summary.model}")
    print(f"fair_terms={summary.fair_terms} target_ratio={summary.target_ratio}")
    for name in (
        "acc", "macro_f1", "auc_roc",
        "dp_max_dem", "eo_max_dem", "eodds_max_dem",
        "dp_max_str", "eo_max_str", "acc_gap_str",
        "if_consistency", "e_usage_pct",
    ):
        mean = aggregate.get(f"{name}_mean")
        if mean is None:
            continue
        std = aggregate.get(f"{name}_std", 0.0)
        print(f"  {name:16s} {mean:.4f} +/- {std:.4f}")
    print(f"training_time_seconds {aggregate.get('training_time_seconds', 0.0):.2f}")
    print(f"\nwrote {json_path}\n      {csv_path}")
    return 0


def command_info(args) -> int:
    bundle = _load(args, fb100_task=args.fb100_task, fb100_year_bins=args.fb100_year_bins)
    demographic, structural = resolve(
        kind="auto",
        data=bundle.data,
        demographic=bundle.sensitive,
        degree_quantile=args.degree_quantile,
    )
    payload = dataset_summary(bundle)
    payload["sensitive_resolved"] = {
        "demographic": demographic.summary() if demographic else None,
        "structural": structural.summary(),
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0


def command_datasets(_args) -> int:
    for name in available_datasets():
        print(name)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "run": command_run,
        "info": command_info,
        "datasets": command_datasets,
    }
    try:
        return handlers[args.command](args)
    except ValueError as error:
        # Configuration mistakes (bad flag combinations, unknown datasets) are
        # user errors, not crashes -- a traceback just buries the message.
        parser.error(str(error))
        return 2


if __name__ == "__main__":
    sys.exit(main())
