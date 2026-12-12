import json
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src import notebook_lab, runner
from src.data import ROOT


class LabLayout(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.elements[attrs["id"]] = (tag, attrs)


@pytest.mark.parametrize("available", [False, True])
def test_notebook_opens_one_lab_and_honors_each_device(
    available, tmp_path, monkeypatch
):
    if available and not torch.cuda.is_available():
        pytest.skip("requires a CUDA allocation")
    if not available:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(runner, "choose_run_path", lambda cfg, g, id: tmp_path / id)
    monkeypatch.chdir(ROOT)
    views = []
    scope = {}
    notebook = json.loads((ROOT / "visual/Run_in_Jupyter.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), scope)  # noqa: S102 - run the checked-in notebook
            scope["display"] = views.append
    (lab,) = views
    assert lab.default_device == ("cuda" if available else "cpu")
    layout = LabLayout()
    layout.feed(lab.page)
    for control in (
        "fields",
        "graph",
        "method",
        "weights",
        "run",
        "compare",
        "cv",
        "layout-compute",
    ):
        assert "disabled" not in layout.elements[control][1]
    assert {"graph-visualizer", "layout-reset", "edge-legend"} <= layout.elements.keys()
    assert "run-catalog" not in layout.elements
    assert not list(tmp_path.glob("*/manifest.json"))
    replies = []
    monkeypatch.setattr(lab, "send", replies.append)
    graph = {"n": 2, "edges": [[0, 1]]}
    drawing = {"ids": [0, 1], "xy": [[0.1, 0.1], [0.9, 0.9]], "communities": 1}
    for action, expected in [("save", drawing), ("get", drawing), ("reset", None)]:
        request = {"action": action, "graph": graph, "layout": drawing}
        lab._run(lab, {"id": action, "layout_request": request}, [])
        assert replies[-1] == {"id": action, "result": {"layout": expected}}
    for device in ["cuda", "cpu"] if available else ["cpu"]:
        for task, params in (("sparse", {"B": 39}), ("partition", {"K": 3})):
            replies.clear()
            config = dict(
                task=task,
                graph="karate",
                method="learned",
                epochs=1,
                device=device,
                weights={},
                **params,
            )
            lab._run(lab, {"id": "run", "config": config}, [])
            assert replies[0]["event"]["device"].split(":")[0] == device
            assert replies[-2]["event"]["done"]
            assert (Path(replies[-1]["run_dir"]) / "replay.html").is_file()
    assert len(list(tmp_path.glob("*/manifest.json"))) == (4 if available else 2)
    if not available:
        lab._run(lab, {"id": "unavailable", "config": {"device": "cuda"}}, [])
        assert "available" in replies[-1]["error"]


def test_failed_cuda_probe_chooses_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def failed_probe(*args, **kwargs):
        raise RuntimeError("CUDA driver initialization failed")

    monkeypatch.setattr(torch, "ones", failed_probe)
    assert notebook_lab.notebook_device() == "cpu"


def test_ondemand_widget_uses_its_parent_servers_authenticated_url(
    tmp_path, monkeypatch
):
    module = tmp_path / "Support Graph" / "notebook_widget.js"
    module.parent.mkdir()
    module.write_text("export default {};")
    monkeypatch.setattr(notebook_lab, "WIDGET_MODULE", module)
    monkeypatch.setattr(notebook_lab, "jupyter_runtime_dir", lambda: str(tmp_path))
    monkeypatch.setenv("OOD_STAGED_ROOT", str(tmp_path))
    monkeypatch.setenv("JPY_PARENT_PID", "123")
    for pid, port in [(123, 40123), (456, 40456)]:
        server = {"base_url": f"/node/a100-01/{port}/", "root_dir": str(tmp_path)}
        (tmp_path / f"jpserver-{pid}.json").write_text(json.dumps(server))
    widget = notebook_lab.NotebookLab()
    url = widget.get_state("_esm")["_esm"]
    assert url.startswith(
        "https://ondemand.pnl.gov/node/a100-01/40123/files/Support%20Graph/notebook_widget.js?v="
    )
    module.write_text("export default {render() {}};")
    assert notebook_lab.notebook_module() != url
    monkeypatch.setattr(
        notebook_lab,
        "get_ipython",
        lambda: SimpleNamespace(user_ns={"__vsc_ipynb_file__": "lab.ipynb"}),
    )
    assert notebook_lab.notebook_module() == module.read_text()
    monkeypatch.delenv("OOD_STAGED_ROOT")
    monkeypatch.setattr(notebook_lab, "get_ipython", lambda: None)
    assert notebook_lab.notebook_module() == module.read_text()
