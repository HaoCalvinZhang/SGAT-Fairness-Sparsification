"""Connect the original graph lab controls to the current Jupyter kernel."""

import json
import os
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote

import anywidget
import torch
from IPython import get_ipython
from jupyter_core.paths import jupyter_runtime_dir
from traitlets import Unicode

from .data import BUILTINS
from .lab import browser_request, html, replay
from .layouts import layout_request
from .runner import execute
from .storage import ROOT

WIDGET_MODULE = ROOT / "visual/notebook_widget.js"
ONDEMAND_ORIGIN = "https://ondemand.pnl.gov"


def notebook_module():
    """Use a same-origin HTTPS module in PNNL OnDemand's JupyterLab."""
    pid = os.environ.get("JPY_PARENT_PID", "")
    shell = get_ipython()
    if (
        not os.environ.get("OOD_STAGED_ROOT")
        or not pid.isdecimal()
        or (shell is not None and "__vsc_ipynb_file__" in shell.user_ns)
    ):
        return WIDGET_MODULE.read_text()

    # The parent record identifies this server even when several allocations
    # share the same home and Jupyter runtime directory.
    record = Path(jupyter_runtime_dir()) / f"jpserver-{pid}.json"
    if not record.is_file():
        return WIDGET_MODULE.read_text()
    server = json.loads(record.read_text())
    if not server["base_url"].startswith("/node/"):
        return WIDGET_MODULE.read_text()
    path = WIDGET_MODULE.resolve().relative_to(Path(server["root_dir"]).resolve())
    version = sha256(WIDGET_MODULE.read_bytes()).hexdigest()[:12]
    return f"{ONDEMAND_ORIGIN}{server['base_url'].rstrip('/')}/files/{quote(path.as_posix())}?v={version}"


def notebook_device():
    """Check that this kernel can execute an operation on its first visible GPU."""
    try:
        if torch.cuda.is_available():
            torch.ones(1, device="cuda:0").sum().item()
            print(f"CUDA available · {torch.cuda.get_device_name(0)} (cuda:0)")
            return "cuda"
        reason = "no CUDA device is visible to this kernel"
    except (RuntimeError, torch.cuda.DeferredCudaCallError) as exc:
        reason = str(exc)
    print(f"Defaulting to CPU · {reason}")
    return "cpu"


class NotebookLab(anywidget.AnyWidget):
    """One graph lab per output, using Jupyter's existing widget connection."""

    _esm = Unicode().tag(sync=True)
    page = Unicode().tag(sync=True)

    def __init__(self, *, graph="karate", epochs=None, seed=7, settings=None):
        self.default_device = notebook_device()
        initial = json.dumps(
            {
                "device": self.default_device,
                "graph": graph,
                "epochs": epochs,
                "seed": seed,
                "settings": settings or {},
            },
            allow_nan=False,
        ).replace("<", "\\u003c")
        client = (ROOT / "visual/notebook_lab.js").read_text()
        page = (
            html(True, catalog=False)
            .replace("<head>", '<head><meta name="fair-lab-kernel" data-notebook>', 1)
            .replace(
                "if(LIVE)await remote(c)",
                "if(window.runInNotebook)await window.runInNotebook(c);else if(LIVE)await remote(c)",
            )
            .replace(
                "LIVE?'PyTorch · auto':'Offline · CPU'",
                "LIVE?'PyTorch · '+($('notebook-device')?.value||'auto'):'Offline · CPU'",
            )
        )
        super().__init__(
            _esm=notebook_module(),
            page=page.replace(
                "</body>",
                f'<script data-notebook id="notebook-settings" type="application/json">{initial}</script>'
                f"<script data-notebook>{client}</script></body>",
                1,
            ),
        )
        self.on_msg(self._run)

    def _run(self, widget, request, buffers):
        request_id = request["id"]
        try:
            if "layout_request" in request:
                result = layout_request(request["layout_request"])
                self.send({"id": request_id, "result": result})
                return
            data = request["config"]
            device = data["device"]
            if device not in ("cuda", "cpu") or (
                device == "cuda" and self.default_device == "cpu"
            ):
                raise ValueError("Choose a device available in this kernel.")
            cfg = browser_request(data, device, out=None)
            result = execute(
                cfg, lambda event: self.send({"id": request_id, "event": event})
            )
            folder = Path(result["run_dir"])
            if cfg.graph in BUILTINS:
                replay(folder, folder / "replay.html")
            self.send({"id": request_id, "run_dir": str(folder)})
        except Exception as exc:  # noqa: BLE001 - report solver errors in the panel
            self.send({"id": request_id, "error": str(exc)})
