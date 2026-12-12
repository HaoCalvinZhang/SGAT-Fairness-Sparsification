import json
from pathlib import Path

import pytest

from src.lab import browser_request, html
from src.notebook_lab import NotebookLab


@pytest.mark.parametrize("policy", ["task_guided", "gumbel"])
def test_notebook_sparse_policy_round_trip(tmp_path, monkeypatch, policy):
    import src.notebook_lab as lab

    monkeypatch.setattr(lab, "notebook_device", lambda: "cpu")
    widget = NotebookLab(
        graph="karate", epochs=1, settings={"sparse": {"sparse_policy": policy}}
    )
    assert '<select id="sparsePolicy">' in widget.page
    replies = []
    monkeypatch.setattr(widget, "send", replies.append)
    widget._run(
        widget,
        {
            "id": "fit",
            "config": {
                "task": "sparse",
                "method": "learned",
                "graph": "karate",
                "epochs": 1,
                "device": "cpu",
                "B": 39,
                "weights": {},
                "sparse_policy": policy,
            },
        },
        [],
    )
    assert replies[0]["event"]["cfg"]["sparse_policy"] == policy
    folder = Path(replies[-1]["run_dir"])
    assert json.loads((folder / "config.json").read_text())["sparse_policy"] == policy
    result = json.loads((folder / "result.json").read_text())
    assert len(result["selected"]) == 39
    plain = result["construction"]["edge_prior"] == "none"
    assert plain == (policy == "gumbel")
    metadata = json.loads((folder / "events.ndjson").read_text().splitlines()[0])
    assert metadata["cfg"]["sparse_policy"] == policy
    # A standalone saved graph may show recorded policy metadata; its JS solver has no policy selector.
    assert 'id="sparsePolicy"' not in html(False)


def test_live_policy_validation():
    base = dict(task="sparse", graph="karate", method="learned", epochs=1, weights={})
    assert browser_request(base, "cpu", None).sparse_policy == "task_guided"
    with pytest.raises(ValueError):
        browser_request({**base, "sparse_policy": "typo"}, "cpu", None)
    for method in ("random", "mst", "full", "knn"):
        assert browser_request({**base, "method": method}, "cpu", None).method == method
        with pytest.raises(ValueError, match="only to learned"):
            browser_request(
                {**base, "method": method, "sparse_policy": "gumbel"}, "cpu", None
            )
    with pytest.raises(ValueError, match="only to learned"):
        browser_request(
            {**base, "task": "partition", "sparse_policy": "gumbel"}, "cpu", None
        )
