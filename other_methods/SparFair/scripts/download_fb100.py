#!/usr/bin/env python3
"""Download and extract the Facebook100 collection.

Source: the original Traud-Mucha-Porter matrices, mirrored on the Internet
Archive as ``oxford-2005-facebook-matrix`` (facebook100.zip, ~197 MB, 101
universities).

Everything lands under ``<data-root>/fb100/``, which is a *new* directory: the
five LINKX graphs already in ``<data-root>/facebook100/`` are never touched, and
SparFair addresses these as ``fb100-<school>`` so the names cannot collide with
EDSparse's existing ``penn94`` / ``reed98`` / etc.

Idempotent: re-running skips the download when the archive is already complete
and skips extraction for schools already present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import scipy.io  # noqa: E402

from sparfair.config.paths import DATA_ROOT, FB100_ARCHIVE_URL  # noqa: E402
from sparfair.data.fb100 import COLUMN_NAMES  # noqa: E402


def _download(url: str, destination: Path, *, chunk: int = 1 << 20) -> None:
    """Stream the archive to disk, resuming a partial download when possible."""

    partial = destination.with_suffix(destination.suffix + ".part")
    existing = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url)
    if existing:
        request.add_header("Range", f"bytes={existing}-")
        print(f"Resuming from {existing / 1e6:.1f} MB")

    with urllib.request.urlopen(request) as response:
        mode = "ab" if existing and response.status == 206 else "wb"
        if mode == "wb":
            existing = 0
        total = int(response.headers.get("Content-Length", 0)) + existing
        written = existing
        with open(partial, mode) as handle:
            while True:
                block = response.read(chunk)
                if not block:
                    break
                handle.write(block)
                written += len(block)
                if total:
                    print(
                        f"\r  {written / 1e6:7.1f} / {total / 1e6:.1f} MB "
                        f"({100 * written / total:5.1f}%)",
                        end="",
                        flush=True,
                    )
    print()
    partial.replace(destination)


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _extract(archive: Path, raw_root: Path) -> int:
    raw_root.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(archive) as zipped:
        for name in zipped.namelist():
            # ``__MACOSX`` holds resource forks, not data.
            if not name.endswith(".mat") or name.startswith("__MACOSX"):
                continue
            target = raw_root / Path(name).name
            if target.exists():
                continue
            with zipped.open(name) as source, open(target, "wb") as handle:
                shutil.copyfileobj(source, handle)
            extracted += 1
    return extracted


def _manifest(raw_root: Path) -> dict:
    """Per-school node/edge counts and missing-value rates for each column."""

    schools = {}
    for path in sorted(raw_root.glob("*.mat")):
        try:
            values = scipy.io.loadmat(path)
            adjacency = values["A"]
            info = np.asarray(values["local_info"]).astype(np.int64)
        except Exception as error:  # pragma: no cover - corrupt archive member
            schools[path.stem.lower()] = {"error": str(error)}
            continue
        schools[path.stem.lower()] = {
            "file": path.name,
            "num_nodes": int(info.shape[0]),
            "num_directed_edges": int(adjacency.nnz),
            "missing": {
                COLUMN_NAMES[column]: int((info[:, column] == 0).sum())
                for column in range(min(info.shape[1], len(COLUMN_NAMES)))
            },
        }
    return {"source": FB100_ARCHIVE_URL, "num_schools": len(schools), "schools": schools}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    parser.add_argument("--url", default=FB100_ARCHIVE_URL)
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="retain facebook100.zip after extracting (default: keep)",
        default=True,
    )
    parser.add_argument(
        "--force", action="store_true", help="re-download even if the archive exists"
    )
    args = parser.parse_args()

    fb100_root = Path(args.data_root) / "fb100"
    raw_root = fb100_root / "raw"
    fb100_root.mkdir(parents=True, exist_ok=True)
    archive = fb100_root / "facebook100.zip"

    if args.force and archive.exists():
        archive.unlink()
    if not archive.exists():
        print(f"Downloading {args.url}")
        _download(args.url, archive)
    else:
        print(f"Archive already present: {archive} ({archive.stat().st_size / 1e6:.1f} MB)")

    checksum_path = fb100_root / "facebook100.zip.sha256"
    if not checksum_path.exists():
        digest = _sha256(archive)
        checksum_path.write_text(f"{digest}  facebook100.zip\n", encoding="utf-8")
        print(f"Recorded sha256 {digest}")
    else:
        print(f"sha256 on record: {checksum_path.read_text().split()[0]}")

    count = _extract(archive, raw_root)
    print(f"Extracted {count} new .mat file(s) into {raw_root}")

    manifest_path = fb100_root / "manifest.json"
    manifest = _manifest(raw_root)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path}: {manifest['num_schools']} schools")

    largest = sorted(
        (
            (entry.get("num_nodes", 0), name)
            for name, entry in manifest["schools"].items()
        ),
        reverse=True,
    )[:5]
    print("Largest schools:")
    for nodes, name in largest:
        print(f"  fb100-{name:<20s} {nodes:>8,d} nodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
