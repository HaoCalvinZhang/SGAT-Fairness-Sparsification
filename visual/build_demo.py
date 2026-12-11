"""Build the offline interactive lab from two real completed PyTorch traces."""

import argparse
import json
import sys
from pathlib import Path

VISUAL = Path(__file__).resolve().parent
sys.path.insert(0, str(VISUAL.parent))
from src.lab import html


def read_trace(root, task):
    folder = root / task
    with (folder / "events.ndjson").open() as stream:
        meta = json.loads(next(stream))
        frames = [json.loads(line) for line in stream]
    if (
        meta["cfg"]["task"] != task
        or not str(meta.get("device", "")).startswith("cuda")
        or not frames
        or not frames[-1].get("done")
        or frames[-1].get("status") != "completed"
        or any("mask" not in f for f in frames)
    ):
        raise ValueError("supply one completed --trace full run of each task")
    manifest_path = folder / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["status"] != "completed" or manifest["run_id"] != meta["run_id"]:
            raise ValueError(f"run manifest disagrees with {folder}/events.ndjson")
        meta["gpu"] = manifest["gpu"]
    else:
        meta.setdefault("gpu", f"GPU ({meta['device']})")
    return {"meta": meta, "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        type=Path,
        nargs="?",
        default=VISUAL / "records",
        help="parent of sparse/ and partition/ traces (default: visual/records)",
    )
    parser.add_argument("--out", type=Path, default=VISUAL / "FairSparsePart.html")
    args = parser.parse_args()
    records = {task: read_trace(args.runs, task) for task in ("sparse", "partition")}
    payload = json.dumps(records, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    controls = """<div class="intro"><h1>FairSparsePart experiments</h1>
<p id="blurb"></p><div class="row"><button id="showSparse">Recorded GPU sparsification</button>
<button id="showPartition">Recorded GPU partitioning</button></div></div>"""
    script = """
const demos=JSON.parse(document.getElementById('gpu-records').textContent);
function openDemo(taskName) {
  if(busy) return;
  const record=demos[taskName], c=record.meta.cfg;
  mode(taskName);
  $('graph').value=c.graph; $('method').value=c.method;
  $('seed').value=c.seed; $('epochs').value=c.epochs;
  if(c.K) $('parts').value=c.K;
  loadRecord(record);
  text('blurb',record.meta.gpu+' · '+c.epochs+' training epochs. Replay or scrub this recorded Python run. Run experiment starts a new small-graph simulation in your browser.');
}
$('showSparse').onclick=()=>openDemo('sparse');
$('showPartition').onclick=()=>openDemo('partition');
if (!$('embedded')) openDemo('sparse');
"""
    page = html(False).replace(
        '<div class="intro"><h1>Graph experiments</h1><p id="blurb"></p></div>',
        controls,
    )
    page = page.replace(
        "</body>",
        '<script id="gpu-records" type="application/json">'
        + payload
        + "</script><script>"
        + script
        + "</script></body>",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)


if __name__ == "__main__":
    main()
