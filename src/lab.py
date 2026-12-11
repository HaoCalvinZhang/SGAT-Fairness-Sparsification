"""Loopback-only live backend for the supplied FairGNN graph lab."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.parse import urlsplit
import uuid

from .config import PARTITION, SPARSE, WEIGHTS, resolve
from .data import BUILTINS, LAB
from .runner import execute
from .storage import ROOT, catalog_records, public_record


def html(live, record=None, *, catalog=True):
    page = (
        LAB.read_text()
        .replace("python fairgnn.py run", "python -m src run")
        .replace(" FairGNN <b>Graph Lab", " FairSparsePart <b>Graph Lab")
    )
    # Keep the offline engine and export controls from the supplied lab intact.
    page = page.replace("fetch('/run'", "fetch('run'").replace(
        "FairGNN · Graph Lab", "FairSparsePart · Graph Lab"
    )
    page = page.replace(
        "const methodTitles={",
        "const methodTitles={teacher:'Teacher',teacher_only:'Imitation only',fair_swap:'Fair swaps',metis_multi:'METIS multi-constraint',gap_style:'GNN cut control',stratified_ldg:'Stratified LDG',",
    )
    # The reference viewer calls the per-part internal edge totals "counts".
    # Accept either trace schema, including saved traces made before this adapter.
    page = page.replace(
        "if(p.counts?.some", "const counts=p.edge_counts??p.counts; if(counts?.some"
    )
    page = page.replace("if(!s&&p.sizes){", "if(!s&&p.sizes&&counts){")
    page = page.replace("p.counts[j]", "counts[j]").replace(
        "Math.max(...p.counts,1)", "Math.max(...counts,1)"
    )
    # Saved Python runs should retain their phases and solver description offline.
    page = page.replace(
        "meta.source==='PyTorch reference'", "meta.source?.startsWith('PyTorch')"
    )
    page = page.replace(
        "(s?'Train ':'Step ')",
        "(f.phase==='validation'?'Validation ':s?'Train ':'Step ')",
    )
    page = page.replace(
        "(s?'Test':'Final')",
        "(f.phase==='validation_locked'?'Validation (locked)':f.phase==='test'?'Test':'Final')",
    )
    if live and catalog:
        panel = """<section class="card pad" id="run-catalog"><div class="bt">
        <strong class="big">Run catalog</strong><button id="catalog-refresh">Refresh</button></div>
        <p><a href="demo/">Open the recorded GPU demo</a></p>
        <div id="catalog-list" aria-live="polite"></div></section>"""
        page = page.replace(
            '<details class="card pad notes">',
            panel + '<details class="card pad notes">',
            1,
        )
        page = page.replace(
            "</body>",
            '<script id="catalog-script">'
            + (ROOT / "visual/catalog.js").read_text()
            + "</script></body>",
            1,
        )
        page = page.replace(
            "doc.querySelector('#embedded')?.remove();",
            "doc.querySelector('#embedded')?.remove(); doc.querySelector('#run-catalog')?.remove(); doc.querySelector('#catalog-script')?.remove();",
        )
    if live:
        page = page.replace("const LIVE=false;", "const LIVE=true;", 1)
        page = page.replace(
            "fennel:'FENNEL · capacity constrained'",
            "fennel:'FENNEL · capacity constrained',teacher:'LDG / stratified teacher',teacher_only:'Imitation only',fair_swap:'Fair swaps',metis_multi:'METIS · multi-constraint',gap_style:'GNN · normalized cut',stratified_ldg:'Stratified LDG'",
        )
        page = page.replace(
            "LIVE&&method==='learned'?val('teacher'):0",
            "LIVE&&['learned','teacher','teacher_only','fair_swap'].includes(method)?val('teacher'):0",
        )
        page = page.replace(
            "!LIVE||m!=='learned'",
            "!LIVE||!['learned','teacher','teacher_only','fair_swap'].includes(m)",
        )
        page = page.replace(
            "Macro one-vs-rest gaps. Custom stratified splits.",
            "Macro one-vs-rest gaps. Planetoid public splits.",
        )
        page = page.replace(
            "On first use, Python downloads two checksum-verified Cora files.",
            "Python uses the verified Planetoid Cora cache.",
        )
    if record:
        payload = json.dumps(record, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        )
        page = page.replace(
            "<body>",
            '<body><script type="application/json" id="embedded">'
            + payload
            + "</script>",
            1,
        )
    return page


def read_record(source):
    source = Path(source)
    if source.is_dir():
        source = source / "events.ndjson"
    if source.stat().st_size > 160_000_000:
        raise ValueError("full replay exceeds the viewer limit")
    with source.open() as f:
        meta = json.loads(next(f))
        frames = [json.loads(line) for line in f]
    if (
        "graph" not in meta
        or not frames
        or not frames[-1].get("done")
        or any("mask" not in f for f in frames)
    ):
        raise ValueError("a completed --trace full run is required for replay")
    return dict(meta=meta, frames=frames)


def replay(source, dest):
    Path(dest).write_text(html(False, read_record(source)))


def browser_request(data, device, out):
    allowed = {
        "task",
        "graph",
        "method",
        "seed",
        "epochs",
        "weights",
        "lr",
        "temperature",
        "device",
        "B",
        "K",
        "gamma",
        "kNN",
        "teacher_steps",
    }
    if not isinstance(data, dict) or data.keys() - allowed:
        raise ValueError("invalid browser fields")
    task = data["task"]
    if task not in WEIGHTS or data["graph"] not in (*BUILTINS, "cora"):
        raise ValueError("unsupported lab dataset or task")
    if data["method"] not in (
        set(SPARSE) - {"frozen"}
        if task == "sparse"
        else set(PARTITION) - {"frozen_transfer"}
    ):
        raise ValueError("unsupported lab method")
    if (
        not 1 <= data["epochs"] <= 300
        or not 0 <= data.get("teacher_steps", 0) <= 200
        or not 2 <= data.get("K", 2) <= 16
    ):
        raise ValueError("lab limits are 300 epochs, 200 teacher attempts and 16 parts")
    values = {
        k: data[k]
        for k in (
            "task",
            "method",
            "graph",
            "seed",
            "epochs",
            "lr",
            "temperature",
            "gamma",
            "teacher_steps",
        )
        if k in data
    }
    for k, v in data["weights"].items():
        if k not in WEIGHTS[task] or type(v) not in (float, int) or not 0 <= v <= 10:
            raise ValueError("invalid loss weight")
        values["w_" + k] = v
    for k, dst in (("B", "edges"), ("K", "parts"), ("kNN", "knn_k")):
        if k in data:
            values[dst] = data[k]
    return resolve(
        dict(
            **values,
            trace="full",
            device=device,
            out=str(Path(out) / uuid.uuid4().hex) if out else None,
        )
    )


def serve(port, device, out):
    gate = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            content_type = "application/json"
            if path in ("/", "/index.html"):
                content_type = "text/html; charset=utf-8"
                body = html(True).encode()
            elif path in ("/demo", "/demo/"):
                content_type = "text/html; charset=utf-8"
                body = (ROOT / "visual/FairSparsePart.html").read_bytes()
            elif path == "/health":
                body = json.dumps(
                    {"ready": True, "busy": gate.locked(), "device": device}
                ).encode()
            elif path == "/catalog":
                body = json.dumps(catalog_records(), allow_nan=False).encode()
            elif path.startswith("/catalog/"):
                try:
                    body = json.dumps(
                        public_record(path.rsplit("/", 1)[-1]),
                        allow_nan=False,
                        separators=(",", ":"),
                    ).encode()
                except (KeyError, OSError, ValueError):
                    self.send_error(404, "Verified public replay unavailable")
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            origin = self.headers.get("Origin")
            if self.headers.get("Host", "").split(":")[0] not in (
                "127.0.0.1",
                "localhost",
            ) or (origin and urlsplit(origin).netloc != self.headers["Host"]):
                self.send_error(403)
                return
            if (
                self.path != "/run"
                or self.headers.get_content_type() != "application/json"
            ):
                self.send_error(400)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192:
                    raise ValueError("invalid request size")
                cfg = browser_request(json.loads(self.rfile.read(size)), device, out)
            except (KeyError, ValueError, TypeError) as ex:
                self.send_error(400, str(ex))
                return
            if not gate.acquire(blocking=False):
                self.send_error(409, "A run is already active")
                return

            def publish(obj):
                self.wfile.write((json.dumps(obj, allow_nan=False) + "\n").encode())
                self.wfile.flush()

            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                execute(cfg, publish)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as ex:
                publish({"kind": "error", "message": str(ex)})
            finally:
                gate.release()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"FairSparsePart lab on http://127.0.0.1:{server.server_port}/", flush=True)
    server.serve_forever()
