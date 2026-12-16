import subprocess
from copy import deepcopy
from pathlib import Path
from shutil import which

import pytest

from src import layouts
from src.lab import html

GRAPH = {"n": 4, "edges": [[0, 1], [2, 3]]}
DRAWING = {"ids": [2, 0], "xy": [[0.15, 0.6], [0.9, 0.2]], "communities": 2}


def request(action, graph=GRAPH, **extra):
    return layouts.layout_request(dict(action=action, graph=graph, **extra))


def test_saved_layout_follows_original_topology_across_runs_and_reset():
    reordered = {"name": "replay", "n": 4, "edges": [[3, 2], [1, 0]]}
    other = {"n": 4, "edges": [[0, 2], [1, 3]]}
    assert request("get")["layout"] is None
    request("save", layout=DRAWING)
    assert request("get", reordered)["layout"] == DRAWING
    assert request("get", other)["layout"] is None
    request("save", other, layout=DRAWING)
    request("reset", reordered)
    assert request("get")["layout"] is None
    assert request("get", other)["layout"] == DRAWING


@pytest.mark.parametrize(
    "invalid",
    [
        {"ids": [1, 1]},
        {"ids": [-1, 0]},
        {"xy": [[float("nan"), 0], [0, 1]]},
        {"xy": [[0.1, 0.2]]},
        {"communities": 0},
    ],
)
def test_invalid_layout_does_not_replace_previous_positions(invalid):
    request("save", layout=DRAWING)
    with pytest.raises(ValueError):
        request("save", layout=DRAWING | invalid)
    assert request("get")["layout"] == DRAWING


def test_cora_preview_and_completed_run_share_one_layout(monkeypatch):
    graph = GRAPH | {"ids": [0, 1], "xy": [[0, 0], [1, 1]]}
    original = deepcopy(graph)
    monkeypatch.setattr(layouts, "_cora_preview", lambda name: graph | {"id": name})
    preview = {"id": "cora", "preview": True}
    alternate = {"id": "cora-tunedgnn", "preview": True}
    assert request("get", preview) == {"graph": graph | {"id": "cora"}, "layout": None}
    request("save", layout=DRAWING)
    assert request("get", preview)["layout"] == DRAWING
    assert request("get", alternate) == {
        "graph": graph | {"id": "cora-tunedgnn"},
        "layout": DRAWING,
    }
    request("reset", alternate)
    assert graph == original and request("get")["layout"] is None


@pytest.mark.skipif(not which("node"), reason="JavaScript runtime required")
def test_deterministic_community_layout():
    root = Path(__file__).resolve().parents[1]
    source = (root / "visual/community_layout.js").read_text()
    assertions = (root / "test/community_layout_checks.js").read_text()
    subprocess.run(
        ["node", "-"], input=source + "\n" + assertions, text=True, check=True
    )


@pytest.mark.skipif(not which("node"), reason="JavaScript runtime required")
def test_computed_layout_is_ready_for_first_live_frame():
    root = Path(__file__).resolve().parents[1]
    page = html(True, catalog=False)
    start = page.index("async function go(multi)")
    go = page[start : page.index("function stopReplay()", start)]
    scripts = ["layout_store.js", "graph_visualizer.js"]
    source = "\n".join((root / "visual" / name).read_text() for name in scripts)
    checks = (root / "test/live_layout_checks.js").read_text()
    setup, cases = checks.split("// BEGIN ASSERTIONS")
    subprocess.run(
        ["node", "-"], input=setup + source + go + cases, text=True, check=True
    )


@pytest.mark.parametrize("live", [True, False])
def test_boundary_overlay_precedes_edges_and_is_exported(live):
    page = html(live, catalog=False)
    assert page.count('id="partition-boundaries" checked') == 1
    start = page.index("function drawGraph()")
    assert page.index("partitionBoundaries.draw(", start) < page.index(
        "g.edges.forEach(", start
    )
    assert "toggleAttribute('checked', $('partition-boundaries').checked)" in page


@pytest.mark.skipif(not which("node"), reason="JavaScript runtime required")
def test_partition_regions_use_displayed_nodes_and_current_assignments():
    root = Path(__file__).resolve().parents[1]
    source = (root / "visual/partition_boundaries.js").read_text()
    setup, checks = (root / "test/partition_boundary_checks.js").read_text().split(
        "// BEGIN ASSERTIONS"
    )
    subprocess.run(["node", "-"], input=setup + source + checks, text=True, check=True)
