"""Persistent storage paths for SparFair runtime data.

Mirrors ``EDSparse/edsparse/config/paths.py``.  The dataset cache is shared with
EDSparse (read-mostly) so the nineteen already-materialized datasets do not have
to be downloaded again; every SparFair *output* goes to its own scratch tree.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"

# Shared with EDSparse.  SparFair only ever reads the pre-existing subtrees; the
# one directory it writes is FB100_ROOT, which is new and cannot collide with the
# existing ``facebook100/`` directory holding the five LINKX graphs.
DATA_ROOT = Path("/rcfs/scratch/dass304/EDSparse/data")
FB100_ROOT = DATA_ROOT / "fb100"
FB100_RAW_ROOT = FB100_ROOT / "raw"

# Owned entirely by SparFair.
SCRATCH_ROOT = Path("/rcfs/scratch/dass304/SparFair")
RESULTS_ROOT = SCRATCH_ROOT / "results"
ARTIFACTS_ROOT = SCRATCH_ROOT / "artifacts"
CHECKPOINTS_ROOT = SCRATCH_ROOT / "checkpoints"
LOGS_ROOT = SCRATCH_ROOT / "logs"
TMP_ROOT = Path(os.environ.get("SPARFAIR_TMPDIR", SCRATCH_ROOT / "tmp"))

FB100_ARCHIVE_URL = (
    "https://archive.org/download/oxford-2005-facebook-matrix/facebook100.zip"
)


def create_runtime_directories() -> None:
    """Create the SparFair scratch layout when a command needs to write to it."""

    for path in (RESULTS_ROOT, ARTIFACTS_ROOT, CHECKPOINTS_ROOT, LOGS_ROOT, TMP_ROOT):
        path.mkdir(parents=True, exist_ok=True)
    # Multiprocessing queues create Unix sockets below TMPDIR.  The default
    # home-directory temp location is network-backed on this cluster and can
    # leave busy ``pymp-*`` sockets behind when loader workers exit.
    os.environ["TMPDIR"] = str(TMP_ROOT)
    tempfile.tempdir = str(TMP_ROOT)
