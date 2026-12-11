import json

import pytest

from src.cli import main


def test_evaluate_and_verified_replay(tmp_path):
    run = tmp_path / "original"
    main(
        [
            "run",
            "--out",
            str(run),
            "--trace",
            "full",
            "--graph",
            "blocks",
            "--epochs",
            "1",
            "--threads",
            "1",
            "--hidden",
            "4",
            "--device",
            "cpu",
            "--defer-test",
        ]
    )
    stored = json.loads((run / "result.json").read_text())
    assert "test" not in stored["split_metrics"]
    for split in ("validation", "test"):
        dest = tmp_path / (split + ".json")
        main(["evaluate", str(run), "--out", str(dest), "--split", split])
        result = json.loads(dest.read_text())
        assert result["scope"] == split and result["metrics"]["count"] > 0
        assert result["verified"]["final_frame_decision_verified"]
        if split == "validation":
            assert (
                result["metrics"]["acc"] == stored["split_metrics"]["validation"]["acc"]
            )
    rerun = tmp_path / "rerun"
    main(["run", "--config", str(run / "config.json"), "--out", str(rerun)])
    assert (
        json.loads((rerun / "result.json").read_text())["decision_sha256"]
        == stored["decision_sha256"]
    )
    assert json.loads((run / "result.json").read_text()) == stored
    with pytest.raises(FileExistsError):
        main(["run", "--config", str(run / "config.json"), "--out", str(run)])
    replay = tmp_path / "replay.html"
    main(["replay", str(run), "--out", str(replay)])
    assert "embedded" in replay.read_text()
    log = run / "events.ndjson"
    frames = [json.loads(line) for line in log.read_text().splitlines()]
    frames[-1]["mask"][0] = 1 - frames[-1]["mask"][0]
    log.write_text("".join(json.dumps(f) + "\n" for f in frames))
    with pytest.raises(ValueError, match="replay"):
        main(["replay", str(run), "--out", str(tmp_path / "tampered.html")])


def test_partition_evaluation_and_sweep_alias(tmp_path):
    out = tmp_path / "part"
    main(
        [
            "run",
            "--task",
            "partition",
            "--method",
            "stratified",
            "--parts",
            "3",
            "--threads",
            "1",
            "--device",
            "cpu",
            "--out",
            str(out),
        ]
    )
    dest = tmp_path / "report.json"
    main(["evaluate", str(out), "--out", str(dest)])
    metrics = json.loads(dest.read_text())["metrics"]
    expected = json.loads((out / "result.json").read_text())["metrics"]
    assert metrics["cut"] == expected["cut"] and metrics["sizes"] == expected["sizes"]
    with pytest.raises(ValueError, match="whole graph"):
        main(["evaluate", str(out), "--split", "test"])
    sweep = tmp_path / "planned"
    main(
        [
            "sweep",
            "--out",
            str(sweep),
            "--plan-only",
            "--graphs",
            "karate",
            "--tasks",
            "sparse",
        ]
    )
    assert all(
        r["graph"] == "karate"
        for r in json.loads((sweep / "plan.json").read_text())["runs"]
    )
