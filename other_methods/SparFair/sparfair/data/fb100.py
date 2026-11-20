"""FB100 (Facebook100) loading.

The archive is the original Traud-Mucha-Porter collection (101 universities),
mirrored at ``archive.org/details/oxford-2005-facebook-matrix``.  Each ``.mat``
has two keys:

``A``           sparse symmetric adjacency
``local_info``  N x 7 integer metadata, columns
                [status, gender, major, major2, dorm, year, highschool]

**Zero encodes missing in every column.**

Three task framings are supported (Context.md section 6).  In all of them both
the label column and the sensitive column are removed from ``x`` -- leaving
gender in the features leaks the protected attribute straight into the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

# Column layout of ``local_info``.
STATUS, GENDER, MAJOR, MAJOR2, DORM, YEAR, HIGHSCHOOL = range(7)
COLUMN_NAMES = (
    "status",
    "gender",
    "major",
    "major2",
    "dorm",
    "year",
    "highschool",
)

FB100_TASKS = ("fair-year", "fair-status", "linkx")


@dataclass(frozen=True)
class FB100Task:
    """Which metadata column becomes Y, which becomes S."""

    label_column: int
    sensitive_column: int
    label_kind: str  # "bin-year" | "categorical"
    description: str


TASK_SPECS: dict[str, FB100Task] = {
    # Fairness convention: predict cohort, protect gender.
    "fair-year": FB100Task(YEAR, GENDER, "bin-year", "Y=class year (binned), S=gender"),
    # Fairness convention: predict student/faculty role, protect gender.
    "fair-status": FB100Task(STATUS, GENDER, "categorical", "Y=status flag, S=gender"),
    # LINKX benchmark parity: reproduces the published Penn94 numbers.
    "linkx": FB100Task(GENDER, STATUS, "categorical", "Y=gender, S=status (LINKX)"),
}


def available_schools(raw_root: str | Path) -> list[str]:
    """Return the lowercase school identifiers present on disk."""

    raw_root = Path(raw_root)
    if not raw_root.is_dir():
        return []
    return sorted(path.stem.lower() for path in raw_root.glob("*.mat"))


def resolve_mat_path(raw_root: str | Path, school: str) -> Path:
    """Locate ``<school>.mat`` case-insensitively (files ship as ``Penn94.mat``)."""

    raw_root = Path(raw_root)
    direct = raw_root / f"{school}.mat"
    if direct.exists():
        return direct
    wanted = school.lower()
    for path in raw_root.glob("*.mat"):
        if path.stem.lower() == wanted:
            return path
    raise FileNotFoundError(
        f"FB100 graph '{school}' not found under {raw_root}. "
        "Run scripts/download_fb100.py to fetch the collection."
    )


def _bin_years(raw: np.ndarray, num_bins: int) -> np.ndarray:
    """Map raw graduation years to ``num_bins`` roughly equal-frequency classes.

    Years are heavy-tailed (a handful of 1960s entries alongside thousands of
    2000s ones), so equal-width bins would produce near-empty classes.  Missing
    (0) maps to -1.
    """

    labels = np.full(raw.shape[0], -1, dtype=np.int64)
    mask = raw > 0
    observed = raw[mask]
    if observed.size == 0:
        return labels
    # Quantile edges over the observed years only.
    quantiles = np.linspace(0.0, 1.0, num_bins + 1)[1:-1]
    edges = np.unique(np.quantile(observed, quantiles))
    # Heavy ties can collapse bins, so re-index to a dense 0..C-1 range.
    _, dense = np.unique(np.digitize(observed, edges, right=True), return_inverse=True)
    labels[mask] = dense
    return labels


def _dense_categorical(raw: np.ndarray) -> np.ndarray:
    """Map a metadata column to dense 0..C-1 labels; 0 (missing) becomes -1."""

    labels = np.full(raw.shape[0], -1, dtype=np.int64)
    observed = np.unique(raw[raw > 0])
    lookup = {int(value): index for index, value in enumerate(observed)}
    mask = raw > 0
    labels[mask] = np.array([lookup[int(value)] for value in raw[mask]], dtype=np.int64)
    return labels


def _one_hot_columns(info: np.ndarray, columns: tuple[int, ...]) -> torch.Tensor:
    """One-hot each metadata column and concatenate, matching PyG's LINKXDataset.

    ``torch.unique(..., return_inverse=True)`` keeps the missing value (0) as its
    own category, which is what LINKXDataset does; dropping it instead would
    change the feature width and break the published-accuracy comparison.
    """

    parts: list[torch.Tensor] = []
    for column in columns:
        raw = torch.as_tensor(info[:, column].astype(np.int64))
        _, encoded = torch.unique(raw, sorted=True, return_inverse=True)
        parts.append(F.one_hot(encoded).float())
    return torch.cat(parts, dim=1)


def load_fb100(
    raw_root: str | Path,
    school: str,
    *,
    task: str = "fair-year",
    year_bins: int = 4,
) -> tuple[Data, torch.Tensor, dict]:
    """Load one FB100 graph.

    Returns ``(data, sensitive, meta)`` where ``data.y`` uses ``-1`` for missing
    labels and ``sensitive`` uses ``-1`` for missing group membership.  Callers
    must exclude both from the loss and the metrics respectively.
    """

    if task not in TASK_SPECS:
        raise ValueError(f"fb100 task must be one of: {', '.join(FB100_TASKS)}")
    spec = TASK_SPECS[task]

    values = scipy.io.loadmat(resolve_mat_path(raw_root, school))
    adjacency = values["A"].tocoo()
    info = np.asarray(values["local_info"]).astype(np.int64)
    num_nodes = int(info.shape[0])

    edge_index = torch.from_numpy(
        np.vstack((adjacency.row, adjacency.col))
    ).long()

    if spec.label_kind == "bin-year":
        y = torch.from_numpy(_bin_years(info[:, spec.label_column], year_bins))
    else:
        y = torch.from_numpy(_dense_categorical(info[:, spec.label_column]))
    sensitive = torch.from_numpy(_dense_categorical(info[:, spec.sensitive_column]))

    feature_columns = tuple(
        column
        for column in range(info.shape[1])
        if column not in {spec.label_column, spec.sensitive_column}
    )
    x = _one_hot_columns(info, feature_columns)

    data = Data(x=x, y=y, edge_index=edge_index, num_nodes=num_nodes)
    meta = {
        "school": school,
        "task": task,
        "task_description": spec.description,
        "label_column": COLUMN_NAMES[spec.label_column],
        "sensitive_column": COLUMN_NAMES[spec.sensitive_column],
        "feature_columns": [COLUMN_NAMES[column] for column in feature_columns],
        "num_nodes": num_nodes,
        "num_directed_edges": int(edge_index.size(1)),
        "num_features": int(x.size(1)),
        "num_classes": int(y.max().item()) + 1 if int((y >= 0).sum()) else 0,
        "labeled_nodes": int((y >= 0).sum()),
        "sensitive_groups": int(sensitive.max().item()) + 1
        if int((sensitive >= 0).sum())
        else 0,
        "sensitive_known_nodes": int((sensitive >= 0).sum()),
    }
    return data, sensitive, meta


def load_fb100_linkx_features(raw_root: str | Path, school: str) -> torch.Tensor:
    """Reproduce PyG ``LINKXDataset`` features exactly, for the parity test.

    LINKXDataset drops only the gender column (the label) and one-hots the rest,
    including the status flag.  This differs from :func:`load_fb100` under
    ``task='linkx'``, which additionally removes the status column because status
    is the protected attribute there.
    """

    values = scipy.io.loadmat(resolve_mat_path(raw_root, school))
    info = np.asarray(values["local_info"]).astype(np.int64)
    columns = tuple(column for column in range(info.shape[1]) if column != GENDER)
    return _one_hot_columns(info, columns)
