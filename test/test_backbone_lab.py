import json
import re
import subprocess
from shutil import which

import pytest

from src.lab import html
from src.notebook_lab import NotebookLab
from src.storage import ROOT


def test_notebook_default_and_explicit_epoch_counts(monkeypatch):
    monkeypatch.setattr("src.notebook_lab.notebook_device", lambda: "cpu")
    for graph, epochs in (("cora", None), ("cora-tunedgnn", 2)):
        page = NotebookLab(graph=graph, epochs=epochs).page
        encoded = re.search(
            r'id="notebook-settings" type="application/json">(.*?)</script>', page
        )
        assert json.loads(encoded.group(1))["epochs"] == epochs
        assert json.loads(encoded.group(1))["graph"] == graph
        assert "'cora-tunedgnn':coraSplitLabel('cora-tunedgnn')" in page
        assert "labBackbone.seed(options, initial.epochs)" in page
        assert '<select id="backbone">' in page
    standalone = html(False)
    assert '<select id="backbone">' not in standalone
    assert "Browser logistic readout" in standalone
    assert "backboneName(x,a.meta.source)" in standalone


@pytest.mark.skipif(not which("node"), reason="JavaScript runtime required")
def test_model_switching_and_comparison_configs():
    page = html(True)
    start = page.index("function backboneName(config, source)")
    end = page.index(
        "\n})();", page.index("return {refresh,config,seed};", start)
    ) + len("\n})();")
    source = page[start:end]
    checks = (ROOT / "test/backbone_lab_checks.js").read_text()
    setup, cases = checks.split("// BEGIN ASSERTIONS")
    subprocess.run(["node", "-"], input=setup + source + cases, text=True, check=True)
