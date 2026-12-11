import csv
import json
from types import SimpleNamespace

from src import pilot


def test_paired_sweep_locks_joint_and_fresh_checkpoints_before_test(
    tmp_path, monkeypatch
):
    out = tmp_path / "pilot"
    args = SimpleNamespace(
        out=out,
        graphs=["blocks"],
        suite="smoke",
        tasks=["sparse"],
        seeds=[7],
        budgets=[0.5],
        lrs=[0.01, 0.02],
        epochs=1,
        device="cpu",
        hidden=4,
        chunk_size=512,
        threads=1,
        parts=[2],
        teacher_steps=1,
        accuracy_floor=None,
        fresh_classifier=True,
        plan_only=False,
    )
    score_test = pilot.score_locked
    reviewed = []

    def locked(row):
        locks = json.loads((out / "selection_lock.json").read_text())
        assert len(locks) == 6  # 3 chosen topologies, each with 2 classifiers
        assert row in locks
        for candidate in out.glob("*/result.json"):
            result = json.loads(candidate.read_text())
            assert (
                "test" not in result["split_metrics"]
                and result["metrics_split"] == "validation"
            )
        reviewed.append(row["path"])
        return score_test(row)

    monkeypatch.setattr(pilot, "score_locked", locked)
    pilot.pilot(args)
    assert len(set(reviewed)) == 6
    with (out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all(row["split"] == "test" for row in rows)
    assert {row["phase"] for row in rows} == {"joint", "fresh_ce"}
    assert len(list(out.glob("*/sparse_best.pt"))) == 9  # 6 candidates, 3 refits
    assert (out / "summary.csv").is_file() and (
        out / "paired_differences.csv"
    ).is_file()
