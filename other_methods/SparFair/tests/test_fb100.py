"""FB100 loading: task framings, missing-value handling, and LINKX parity."""

import numpy as np
import pytest
import scipy.io
import scipy.sparse as sp
import torch

from sparfair.data.fb100 import (
    COLUMN_NAMES,
    GENDER,
    TASK_SPECS,
    available_schools,
    load_fb100,
    load_fb100_linkx_features,
)

# local_info columns: [status, gender, major, major2, dorm, year, highschool]
# 0 encodes missing everywhere.
_SYNTHETIC = np.array(
    [
        [1, 1, 10, 0, 5, 2006, 100],
        [1, 2, 11, 0, 5, 2007, 101],
        [2, 1, 10, 0, 6, 2008, 100],
        [1, 0, 12, 0, 6, 2009, 102],  # gender missing
        [2, 2, 11, 0, 5, 0, 101],     # year missing
        [1, 1, 10, 0, 6, 2006, 100],
    ],
    dtype=np.int64,
)


@pytest.fixture
def synthetic_school(tmp_path):
    adjacency = sp.csr_matrix(
        np.array(
            [
                [0, 1, 1, 0, 0, 0],
                [1, 0, 0, 1, 0, 0],
                [1, 0, 0, 0, 1, 0],
                [0, 1, 0, 0, 0, 1],
                [0, 0, 1, 0, 0, 1],
                [0, 0, 0, 1, 1, 0],
            ]
        )
    )
    scipy.io.savemat(
        tmp_path / "Testville00.mat", {"A": adjacency, "local_info": _SYNTHETIC}
    )
    return tmp_path


def test_available_schools_is_lowercased(synthetic_school):
    assert available_schools(synthetic_school) == ["testville00"]


def test_school_lookup_is_case_insensitive(synthetic_school):
    # Files ship as ``Penn94.mat`` but SparFair names them ``fb100-penn94``.
    data, _, _ = load_fb100(synthetic_school, "testville00", task="fair-year")
    assert data.num_nodes == 6


def test_fair_year_uses_gender_as_the_protected_attribute(synthetic_school):
    _, sensitive, meta = load_fb100(synthetic_school, "testville00", task="fair-year")

    assert meta["sensitive_column"] == "gender"
    assert meta["label_column"] == "year"
    # Node 3 has gender 0 (missing) -> excluded from fairness metrics.
    assert int(sensitive[3]) == -1
    assert meta["sensitive_known_nodes"] == 5


def test_missing_year_becomes_an_unlabeled_node(synthetic_school):
    data, _, meta = load_fb100(synthetic_school, "testville00", task="fair-year")

    # Node 4 has year 0 (missing).
    assert int(data.y[4]) == -1
    assert meta["labeled_nodes"] == 5


def test_labels_are_dense_and_zero_based(synthetic_school):
    data, _, _ = load_fb100(synthetic_school, "testville00", task="fair-year")
    observed = data.y[data.y >= 0]
    assert int(observed.min()) == 0
    assert set(observed.tolist()) == set(range(int(observed.max()) + 1))


@pytest.mark.parametrize("task", sorted(TASK_SPECS))
def test_label_and_sensitive_columns_are_dropped_from_features(synthetic_school, task):
    """Leaving the protected attribute in ``x`` would leak it into the model."""

    _, _, meta = load_fb100(synthetic_school, "testville00", task=task)
    spec = TASK_SPECS[task]

    assert COLUMN_NAMES[spec.label_column] not in meta["feature_columns"]
    assert COLUMN_NAMES[spec.sensitive_column] not in meta["feature_columns"]
    assert len(meta["feature_columns"]) == len(COLUMN_NAMES) - 2


def test_linkx_task_predicts_gender_and_protects_status(synthetic_school):
    data, sensitive, meta = load_fb100(synthetic_school, "testville00", task="linkx")

    assert meta["label_column"] == "gender"
    assert meta["sensitive_column"] == "status"
    # Gender 0 (missing) must not be a third class.
    assert int(data.y[3]) == -1
    assert meta["num_classes"] == 2
    assert int(sensitive.max()) == 1


def test_fair_status_predicts_status_and_protects_gender(synthetic_school):
    data, _, meta = load_fb100(synthetic_school, "testville00", task="fair-status")

    assert meta["label_column"] == "status"
    assert meta["sensitive_column"] == "gender"
    assert meta["num_classes"] == 2


def test_year_binning_respects_the_requested_bin_count(synthetic_school):
    _, _, meta = load_fb100(
        synthetic_school, "testville00", task="fair-year", year_bins=2
    )
    assert meta["num_classes"] <= 2


def test_edge_index_is_symmetric(synthetic_school):
    data, _, _ = load_fb100(synthetic_school, "testville00", task="fair-year")

    edges = {(int(a), int(b)) for a, b in data.edge_index.t().tolist()}
    for a, b in edges:
        assert (b, a) in edges


def test_linkx_feature_helper_drops_only_gender(synthetic_school):
    """Parity helper: LINKXDataset removes the gender column and keeps the rest."""

    features = load_fb100_linkx_features(synthetic_school, "testville00")

    expected_width = sum(
        int(np.unique(_SYNTHETIC[:, column]).size)
        for column in range(_SYNTHETIC.shape[1])
        if column != GENDER
    )
    assert features.size(1) == expected_width


def test_unknown_task_is_rejected(synthetic_school):
    with pytest.raises(ValueError, match="fb100 task"):
        load_fb100(synthetic_school, "testville00", task="nonsense")


def test_missing_school_names_the_download_script(synthetic_school):
    with pytest.raises(FileNotFoundError, match="download_fb100"):
        load_fb100(synthetic_school, "nowhere99", task="fair-year")


# --- Parity against the real collection, when it is present -----------------

REAL_ROOT = "/rcfs/scratch/dass304/EDSparse/data/fb100/raw"


def _has_real_data() -> bool:
    from pathlib import Path

    return Path(REAL_ROOT).is_dir() and bool(list(Path(REAL_ROOT).glob("*.mat")))


requires_fb100 = pytest.mark.skipif(
    not _has_real_data(), reason="FB100 collection not downloaded"
)


@requires_fb100
def test_real_school_loads_with_expected_shape():
    data, sensitive, meta = load_fb100(REAL_ROOT, "reed98", task="fair-year")

    assert data.num_nodes == 962
    assert int(data.edge_index.size(1)) == 37624
    assert meta["sensitive_column"] == "gender"
    # reed98 has 97 nodes with gender 0.
    assert int((sensitive < 0).sum()) == 97


@requires_fb100
def test_linkx_parity_on_penn94():
    """``--fb100-task linkx`` must reproduce PyG's LINKXDataset construction.

    Without this the published GCN ~82% reference is not comparable.
    """

    pytest.importorskip("torch_geometric.datasets")
    from pathlib import Path

    if not (Path(REAL_ROOT) / "Penn94.mat").exists():
        pytest.skip("Penn94 not present")

    values = scipy.io.loadmat(Path(REAL_ROOT) / "Penn94.mat")
    info = np.asarray(values["local_info"]).astype(np.int64)

    # LINKXDataset: y = metadata[:, 1] - 1, so 0 (missing) becomes -1.
    expected_y = torch.from_numpy(info[:, GENDER] - 1)
    data, _, _ = load_fb100(REAL_ROOT, "penn94", task="linkx")

    labeled = expected_y >= 0
    assert torch.equal(data.y[labeled], expected_y[labeled])
    assert int((data.y < 0).sum()) == int((~labeled).sum())

    # And the parity feature helper matches LINKX's column selection.
    features = load_fb100_linkx_features(REAL_ROOT, "penn94")
    expected_width = sum(
        int(np.unique(info[:, column]).size)
        for column in range(info.shape[1])
        if column != GENDER
    )
    assert features.size(1) == expected_width
