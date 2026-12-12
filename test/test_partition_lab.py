"""The UI's named partition method reaches the structural objective used by the CLI."""

import pytest

from src.lab import browser_request, html
from src.data import load_graph
from src.partition import run


@pytest.mark.parametrize("live", [True, False])
def test_partition_option_in_single_and_comparison_views(live):
    page = html(live, catalog=False)
    assert (
        "partition:{learned:LIVE?'Structural fairness partitioning':'Structural fairness partitioning (balanced swaps)'"
        in page
    )
    assert "Object.keys(opts[task]):[$('method').value]" in page
    assert "labMethodTitle(c)" in page and "let name=labMethodTitle(x)" in page
    assert "Structural fairness weights" in page and "Group retention gap" in page


def test_lab_learned_partition_scores_configured_structural_terms(tmp_path):
    weights = dict(node=0.45, edge=0.7, degree=0.2, cluster=0.3, cut=0.4, retention=0.6)
    cfg = browser_request(
        dict(
            task="partition",
            graph="karate",
            method="learned",
            K=3,
            gamma=0.5,
            teacher_steps=0,
            epochs=1,
            seed=7,
            weights=weights,
        ),
        "cpu",
        tmp_path,
    )
    g = load_graph(cfg)
    # The partition task must work when the graph has no classification labels.
    g.y = None
    frames = []
    result = run(
        g, cfg, "cpu", lambda _epoch, metrics, _decision: frames.append(metrics)
    )
    audit = result["metrics"]
    assert audit["sizes"] == [12, 11, 11]
    assert audit["loss"] == pytest.approx(
        sum(weight * audit[k] for k, weight in weights.items())
    )
    assert frames[-1]["scorer_grad"] > 0
