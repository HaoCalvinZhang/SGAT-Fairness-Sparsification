#!/usr/bin/env python3
"""Compile every run under RESULTS_ROOT into one table.

Rows are ``(dataset, model, method, fair_terms, target_ratio)``; the ``fair_terms``
axis is what puts the one-metric-at-a-time rows and the all-at-once row in the
same table.

Beyond the raw columns this applies the R1 instruments from Context.md, which
exist because a fairness gap can shrink simply because the model got worse:

``degenerate``      the gap collapsed to the trivial-predictor floor *and*
                    accuracy fell below the baseline.
``dp@baseline_acc`` fairness interpolated to the accuracy the ``full`` baseline
                    reached -- fairness at no accuracy cost.
``dominates_full``  this row is at least as accurate *and* at least as fair as
                    the baseline.  Dominance is immune to the degradation
                    critique entirely.
``fair_efficiency`` fairness gained per accuracy point lost.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sparfair.config.paths import RESULTS_ROOT  # noqa: E402

KEY_COLUMNS = ["dataset", "model", "method", "fair_terms", "target_ratio"]

DISPLAY_COLUMNS = [
    "acc", "macro_f1", "auc_roc",
    "dp_max_dem", "dp_mean_dem", "eo_max_dem", "eodds_max_dem", "acc_gap_dem",
    "dp_max_str", "dp_mean_str", "eo_max_str", "eodds_max_str", "acc_gap_str",
    "if_consistency", "e_usage_pct",
]


def load_summaries(results_root: Path) -> pd.DataFrame:
    """One row per ``summary.json`` found beneath ``results_root``."""

    rows: list[dict] = []
    for path in sorted(results_root.rglob("summary.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"skipping unreadable summary: {path}", file=sys.stderr)
            continue

        row = {
            "dataset": payload.get("dataset"),
            "model": payload.get("model"),
            "method": payload.get("method"),
            "fair_terms": payload.get("fair_terms", "none"),
            "target_ratio": payload.get("target_ratio"),
            "runs": len(payload.get("runs", [])),
            "tag": payload.get("tag", ""),
            "created_at": payload.get("created_at"),
            "path": str(path.parent),
        }
        row.update(payload.get("aggregate", {}))

        run_records = payload.get("runs", [])
        if run_records:
            first = run_records[0]
            row.update({key: value for key, value in first.get("floor", {}).items()})
            leakage = first.get("leakage", {})
            row["leakage_original_auc"] = leakage.get("original_auc")
            row["leakage_sparse_auc"] = leakage.get("sparse_auc")
            row["degenerate_any"] = any(
                bool(record.get("test_metrics", {}).get("degenerate", False))
                for record in run_records
            )
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=KEY_COLUMNS)
    frame = pd.DataFrame(rows)
    # ``full``/``fair`` have no ratio; treat them as "all edges retained" so they
    # sort alongside the sparsifier sweep.
    frame["target_ratio"] = frame["target_ratio"].fillna(1.0)
    return frame


def _primary_gap_column(frame: pd.DataFrame) -> str:
    """Prefer the demographic gap; fall back to the structural one."""

    demographic = "dp_max_dem_mean"
    if demographic in frame and frame[demographic].notna().any():
        return demographic
    return "dp_max_str_mean"


def add_r1_instruments(
    frame: pd.DataFrame, *, max_acc_drop: float = 0.01
) -> pd.DataFrame:
    """Attach baseline-relative columns, computed per (dataset, model)."""

    if frame.empty:
        return frame
    gap_column = _primary_gap_column(frame)
    frame = frame.copy()
    frame["primary_gap"] = frame.get(gap_column, np.nan)

    frame["baseline_acc"] = np.nan
    frame["baseline_gap"] = np.nan
    for (dataset, model), block in frame.groupby(["dataset", "model"]):
        baseline = block[block["method"] == "full"]
        if baseline.empty:
            continue
        # Several baseline rows can exist (different tags); take the best.
        baseline_acc = float(baseline["acc_mean"].max())
        baseline_gap = float(baseline.loc[baseline["acc_mean"].idxmax(), "primary_gap"])
        mask = (frame["dataset"] == dataset) & (frame["model"] == model)
        frame.loc[mask, "baseline_acc"] = baseline_acc
        frame.loc[mask, "baseline_gap"] = baseline_gap

    accuracy_delta = frame["baseline_acc"] - frame["acc_mean"]
    gap_delta = frame["baseline_gap"] - frame["primary_gap"]

    frame["acc_drop"] = accuracy_delta
    frame["gap_reduction"] = gap_delta
    # Fairness gained per accuracy point lost; large accuracy losses are the
    # denominator, so a good row has a small drop and a large reduction.
    frame["fair_efficiency"] = gap_delta / accuracy_delta.clip(lower=1e-4)
    frame.loc[accuracy_delta <= 0, "fair_efficiency"] = np.inf  # no accuracy lost

    frame["dominates_full"] = (
        (frame["acc_mean"] >= frame["baseline_acc"] - 1e-9)
        & (frame["primary_gap"] <= frame["baseline_gap"] + 1e-9)
        & (frame["method"] != "full")
    )
    frame["over_acc_budget"] = accuracy_delta > float(max_acc_drop)
    return frame


def matched_accuracy_fairness(frame: pd.DataFrame) -> pd.DataFrame:
    """Interpolate each method's fairness at the baseline's accuracy.

    Uses the ratio sweep as the interpolation axis: within one
    ``(dataset, model, method, fair_terms)`` group the rows trace an
    accuracy-fairness curve, and the baseline accuracy is looked up on it.
    Reported only when the sweep actually brackets the baseline accuracy --
    extrapolating here would invent the headline number.
    """

    records: list[dict] = []
    if frame.empty:
        return pd.DataFrame(records)

    for (dataset, model, method, terms), block in frame.groupby(
        ["dataset", "model", "method", "fair_terms"], dropna=False
    ):
        if method == "full":
            continue
        block = block.dropna(subset=["acc_mean", "primary_gap"])
        if block.empty:
            continue
        baseline_acc = float(block["baseline_acc"].iloc[0])
        if not np.isfinite(baseline_acc):
            continue

        ordered = block.sort_values("acc_mean")
        accuracies = ordered["acc_mean"].to_numpy(dtype=float)
        gaps = ordered["primary_gap"].to_numpy(dtype=float)
        brackets = accuracies.min() <= baseline_acc <= accuracies.max()
        records.append(
            {
                "dataset": dataset,
                "model": model,
                "method": method,
                "fair_terms": terms,
                "baseline_acc": baseline_acc,
                "gap_at_baseline_acc": (
                    float(np.interp(baseline_acc, accuracies, gaps))
                    if brackets and accuracies.size >= 2
                    else np.nan
                ),
                "bracketed": bool(brackets and accuracies.size >= 2),
                "num_points": int(accuracies.size),
            }
        )
    return pd.DataFrame(records)


def pareto_front(frame: pd.DataFrame) -> pd.DataFrame:
    """Mark the accuracy-maximizing / gap-minimizing non-dominated rows."""

    if frame.empty:
        return frame
    frame = frame.copy()
    frame["on_pareto_front"] = False
    for (dataset, model), block in frame.groupby(["dataset", "model"]):
        usable = block.dropna(subset=["acc_mean", "primary_gap"])
        for index, row in usable.iterrows():
            dominated = (
                (usable["acc_mean"] >= row["acc_mean"])
                & (usable["primary_gap"] <= row["primary_gap"])
                & (
                    (usable["acc_mean"] > row["acc_mean"])
                    | (usable["primary_gap"] < row["primary_gap"])
                )
            ).any()
            frame.loc[index, "on_pareto_front"] = not dominated
    return frame


def _format(value, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def to_markdown(frame: pd.DataFrame) -> str:
    """A scannable table: mean +/- std per metric, plus the R1 flags."""

    if frame.empty:
        return "_No results found._\n"

    header = KEY_COLUMNS + [
        column for column in DISPLAY_COLUMNS if f"{column}_mean" in frame
    ] + ["degenerate", "dominates"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]

    ordered = frame.sort_values(
        ["dataset", "model", "method", "fair_terms", "target_ratio"]
    )
    for _, row in ordered.iterrows():
        cells = [str(row.get(column, "-")) for column in KEY_COLUMNS]
        for column in DISPLAY_COLUMNS:
            mean_key = f"{column}_mean"
            if mean_key not in frame:
                continue
            mean = row.get(mean_key)
            std = row.get(f"{column}_std")
            if mean is None or (isinstance(mean, float) and not np.isfinite(mean)):
                cells.append("-")
            else:
                cells.append(f"{_format(mean)} ± {_format(std, 3)}")
        cells.append(_format(row.get("degenerate_any")))
        cells.append(_format(row.get("dominates_full")))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(RESULTS_ROOT))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-acc-drop", type=float, default=0.01,
                        help="accuracy-drop budget in absolute units (0.01 = 1 point)")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir) if args.output_dir else results_root / "_compiled"
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_summaries(results_root)
    if frame.empty:
        print(f"No summary.json files found under {results_root}")
        return 1

    frame = add_r1_instruments(frame, max_acc_drop=args.max_acc_drop)
    frame = pareto_front(frame)
    matched = matched_accuracy_fairness(frame)

    csv_path = output_dir / "all_results.csv"
    frame.to_csv(csv_path, index=False)
    markdown_path = output_dir / "results.md"
    markdown_path.write_text(to_markdown(frame), encoding="utf-8")
    matched_path = output_dir / "matched_accuracy.csv"
    matched.to_csv(matched_path, index=False)

    print(f"{len(frame)} run(s) across {frame['dataset'].nunique()} dataset(s)")
    print(f"  {csv_path}")
    print(f"  {markdown_path}")
    print(f"  {matched_path}")

    flagged = frame[frame.get("degenerate_any", False) == True]  # noqa: E712
    if len(flagged):
        print(
            f"\n{len(flagged)} run(s) flagged degenerate "
            "(fairness at the trivial-predictor floor with accuracy below baseline):"
        )
        for _, row in flagged.iterrows():
            print(
                f"  {row['dataset']}/{row['method']}/{row['fair_terms']}"
                f"@r{row['target_ratio']}"
            )

    dominating = frame[frame.get("dominates_full", False) == True]  # noqa: E712
    if len(dominating):
        print(f"\n{len(dominating)} run(s) dominate the full baseline "
              "(>= accuracy and <= gap):")
        for _, row in dominating.iterrows():
            print(
                f"  {row['dataset']}/{row['method']}/{row['fair_terms']}"
                f"@r{row['target_ratio']}  "
                f"acc={_format(row.get('acc_mean'))} gap={_format(row.get('primary_gap'))}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
