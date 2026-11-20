#!/usr/bin/env python3
"""Generate and optionally launch the SparFair experiment matrix.

The comparison in Context.md section 8 is a cross product:

    method in {full, fair, sparse, sparse-fair}
      x fair_terms in {none, dp, eo, eodds, if, degree, all}
      x target_ratio in the sweep

with the invalid corners removed (``full``/``sparse`` take no fairness terms,
``fair`` takes no ratio).  Printing the commands by default makes it easy to hand
them to Slurm or GNU parallel; ``--execute`` runs them in-process instead.

Examples
--------
    # See what the full cora sweep would run.
    python scripts/run_experiment.py --datasets cora

    # Run the FB100 study on a GPU.
    python scripts/run_experiment.py --datasets fb100-penn94 --execute
"""

from __future__ import annotations

import argparse
import itertools
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sparfair.config.configs import FAIR_TERMS  # noqa: E402

# The nineteen EDSparse benchmark datasets, in the order used by
# EDSparse/scripts/run_batch_experiments.sh.
BENCHMARK_DATASETS = (
    "cora", "citeseer", "pubmed",
    "amazon-computer", "amazon-photo",
    "coauthor-cs", "coauthor-physics",
    "wikics", "squirrel", "chameleon",
    "roman-empire", "amazon-ratings", "minesweeper", "questions",
    "reddit", "ogbn-products", "ogbn-arxiv", "ogbn-proteins", "pokec",
)

# FB100 schools worth reporting: the five LINKX benchmark graphs plus a small
# one that runs anywhere.
FB100_DATASETS = (
    "fb100-penn94",
    "fb100-amherst41",
    "fb100-cornell5",
    "fb100-johnshopkins55",
    "fb100-reed98",
)

DEFAULT_RATIOS = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
# One row per fairness term, plus the all-at-once row.
DEFAULT_TERM_SETS = tuple([term] for term in FAIR_TERMS) + (list(FAIR_TERMS),)


def build_commands(args) -> list[list[str]]:
    base = [sys.executable, "-m", "sparfair.cli.cli", "run"]
    commands: list[list[str]] = []

    for dataset, model in itertools.product(args.datasets, args.models):
        shared = base + ["--dataset", dataset, "--model", model]
        if args.cpu:
            shared = shared + ["--cpu"]
        if args.epochs is not None:
            shared = shared + ["--epochs", str(args.epochs)]
        if args.runs is not None:
            shared = shared + ["--runs", str(args.runs)]
        if dataset.startswith("fb100-"):
            shared = shared + ["--fb100-task", args.fb100_task]
        if args.leakage:
            shared = shared + ["--leakage-diagnostic"]

        if "full" in args.methods:
            commands.append(shared + ["--method", "full"])

        if "fair" in args.methods:
            for terms in args.term_sets:
                commands.append(
                    shared
                    + ["--method", "fair", "--fair-terms", ",".join(terms)]
                    + ["--fair-weighting",
                       args.weighting if len(terms) > 1 else "fixed"]
                )

        if "sparse" in args.methods:
            for ratio in args.ratios:
                commands.append(
                    shared + ["--method", "sparse", "--target-ratio", str(ratio)]
                )

        if "sparse-fair" in args.methods:
            for ratio, terms in itertools.product(args.ratios, args.term_sets):
                commands.append(
                    shared
                    + ["--method", "sparse-fair",
                       "--target-ratio", str(ratio),
                       "--fair-terms", ",".join(terms),
                       "--fair-weighting",
                       args.weighting if len(terms) > 1 else "fixed",
                       "--balance-coef", str(args.balance_coef)]
                )
    return commands


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["cora"],
                        help="dataset names, or 'benchmark' / 'fb100' for the presets")
    parser.add_argument("--models", nargs="+", default=["gcn"])
    parser.add_argument("--methods", nargs="+",
                        default=["full", "fair", "sparse", "sparse-fair"])
    parser.add_argument("--ratios", nargs="+", type=float, default=list(DEFAULT_RATIOS))
    parser.add_argument("--terms", nargs="+", default=None,
                        help="term sets, each comma-separated (default: each term "
                             "alone plus all together)")
    parser.add_argument("--weighting", default="lagrangian",
                        choices=("fixed", "uncertainty", "lagrangian"),
                        help="weighting used for multi-term runs")
    parser.add_argument("--balance-coef", type=float, default=0.5)
    parser.add_argument("--fb100-task", default="fair-year")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--leakage", action="store_true",
                        help="also run the sensitive-attribute leakage probe (R5)")
    parser.add_argument("--execute", action="store_true",
                        help="run the commands instead of printing them")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    expanded: list[str] = []
    for name in args.datasets:
        if name == "benchmark":
            expanded.extend(BENCHMARK_DATASETS)
        elif name == "fb100":
            expanded.extend(FB100_DATASETS)
        else:
            expanded.append(name)
    args.datasets = expanded

    args.term_sets = (
        [term.split(",") for term in args.terms]
        if args.terms
        else [list(entry) for entry in DEFAULT_TERM_SETS]
    )

    commands = build_commands(args)
    print(f"# {len(commands)} run(s)", file=sys.stderr)

    if not args.execute:
        for command in commands:
            print(" ".join(shlex.quote(part) for part in command))
        return 0

    failures = 0
    for position, command in enumerate(commands, start=1):
        print(f"\n===== [{position}/{len(commands)}] "
              f"{' '.join(shlex.quote(part) for part in command)}", flush=True)
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1])
        if result.returncode != 0:
            failures += 1
            print(f"FAILED with exit code {result.returncode}", file=sys.stderr)
            if not args.continue_on_error:
                return result.returncode
    if failures:
        print(f"\n{failures}/{len(commands)} run(s) failed", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
