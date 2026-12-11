import pytest


@pytest.fixture(autouse=True)
def isolate_experiment_storage(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "FAIRSPARSEPART_CATALOG", str(tmp_path / "research-catalog.jsonl")
    )
    monkeypatch.setenv("FAIRSPARSEPART_SCRATCH", str(tmp_path / "research-scratch"))
