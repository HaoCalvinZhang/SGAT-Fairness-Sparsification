"""Independent tiny graph checks from the design guide."""

import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.partition import run
from src.partition_audit import Reference, capacities, hard_audit
from src.partition_baselines import repair
from src.partition_model import InducedObjective, round_capacity


def fixture(edges=None):
    es = (
        edges if edges is not None else [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5)]
    )
    edges = torch.tensor(es, dtype=torch.long).reshape(-1, 2).T.contiguous()
    return SimpleNamespace(
        n=6,
        m=len(es),
        edges=edges,
        group=torch.tensor([0, 0, 1, 0, 1, 1]),
        x=torch.randn(6, 4, generator=torch.Generator().manual_seed(42)),
    )


def config(tmp_path, **kw):
    base = {
        "out": tmp_path,
        "method": "learned",
        "parts": 2,
        "teacher_steps": 0,
        "seed": 3,
        "epochs": 2,
        "temperature": 1.0,
        "hidden": 8,
        "trace": "full",
        "chunk_size": 2,
        "lr": 0.01,
        "gamma": 1.0,
        "w_node": 1.0,
        "w_edge": 1.0,
        "w_cut": 0.5,
        "w_degree": 1.0,
        "w_cluster": 0.5,
        "w_retention": 0.5,
        "triangle_limit": 5000,
    }
    return SimpleNamespace(**(base | kw))


def test_induced_hand_example(tmp_path):
    g = fixture()
    cfg = config(tmp_path)
    owner = np.array([0, 0, 0, 1, 1, 1])
    ref = Reference.build(g, cfg)
    audit = hard_audit(ref, owner, 2, cfg)
    expected = {
        "cut": 1 / 6,
        "node": 1 / 6,
        "edge": 1 / 3,
        "degree": 0.6,
        "cluster": 11 / 18,
        "retention": 1 / 18,
    }
    for key, value in expected.items():
        assert audit[key] == pytest.approx(value)
    cap = torch.tensor([3, 3])
    objective = InducedObjective(ref, g.group, g.edges, cap, cfg)
    p = torch.nn.functional.one_hot(torch.from_numpy(owner), 2).float().requires_grad_()
    loss, terms = objective(p)
    loss.backward()
    assert p.grad.abs().sum() > 0 and p.grad.isfinite().all()
    for key, value in expected.items():
        assert float(terms[key].detach()) == pytest.approx(value, abs=1e-6)
    renamed = hard_audit(ref, 1 - owner, 2, cfg)
    assert renamed["loss"] == pytest.approx(audit["loss"])


def test_star_and_empty_part_repair(tmp_path):
    g = fixture([(0, i) for i in range(1, 6)])
    cfg = config(tmp_path)
    ref = Reference.build(g, cfg)
    owner = np.array([0, 0, 0, 1, 1, 1])
    audit = hard_audit(ref, owner, 2, cfg)
    assert audit["cut_count"] == 3 and audit["edgeless_parts"] == [False, True]
    assert audit["per_part"]["edge"][1] == 1 and audit["components"] == [1, 3]
    fixed, moves = repair(ref, np.zeros(6, dtype=np.int64), np.array([3, 3]))
    assert moves == 3 and np.bincount(fixed).tolist() == [3, 3]


@pytest.mark.parametrize("n,k", [(7, 3), (9, 9), (12, 2)])
def test_rounding_ties(n, k):
    cap = torch.tensor(capacities(n, k))
    owners = round_capacity(torch.ones(n, k), cap)
    assert torch.equal(owners, torch.repeat_interleave(torch.arange(k), cap))


@pytest.mark.parametrize(
    "method",
    [
        "random",
        "stratified",
        "cut",
        "stratified_ldg",
        "ldg",
        "fennel",
        "fair_swap",
        "teacher",
        "metis",
        "metis_rb",
        "metis_multi",
    ],
)
def test_classical(tmp_path, method):
    if method.startswith("metis") and not shutil.which("gpmetis"):
        pytest.skip("gpmetis unavailable")
    cfg = config(tmp_path, method=method, teacher_steps=2)
    g = fixture()
    res = run(g, cfg, "cpu", lambda *args: None)
    assert res["metrics"]["sizes"] == [3, 3]
    assert res["metrics"]["kept"] + res["metrics"]["cut_count"] == g.m
    assert (
        np.intersect1d(
            np.load(tmp_path / "internal_edge_ids.npy"),
            np.load(tmp_path / "cut_edge_ids.npy"),
        ).size
        == 0
    )
    if method.startswith("metis"):
        assert (
            res["backend"]["backend"] == "gpmetis"
            and (tmp_path / "native_owners.npy").exists()
        )


def test_direct_partition_gradient_and_resume(tmp_path):
    g = fixture()
    cfg = config(tmp_path, epochs=1)
    frames = []
    res = run(g, cfg, "cpu", lambda *a: frames.append(a))
    assert frames[0][1]["scorer_grad"] > 0
    assert res["metrics"]["sizes"] == [3, 3]
    cfg.out = tmp_path / "resume"
    cfg.resume = tmp_path / "checkpoint.pt"
    cfg.epochs = 2
    resumed = run(g, cfg, "cpu", lambda *args: None)
    cfg.out = tmp_path / "full"
    cfg.resume = None
    full = run(g, cfg, "cpu", lambda *args: None)
    assert resumed["owners"] == full["owners"]
    assert resumed["metrics"] == full["metrics"]


def test_native_absence(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="native METIS unavailable"):
        run(fixture(), config(tmp_path, method="metis"), "cpu", lambda *a: None)


def test_prefix_wasserstein_and_parallel_triangles(tmp_path):
    from scipy.stats import wasserstein_distance

    from src.partition_audit import EmpiricalReference

    rng = np.random.default_rng(5)
    base = rng.integers(0, 10, 47).astype(float) / 9
    ref = EmpiricalReference(base)
    for size in [1, 2, 3, 16, 72]:
        sample = rng.random(size)
        assert ref.distance(sample) == pytest.approx(
            wasserstein_distance(base, sample), abs=1e-10
        )
    pytest.importorskip("numba")
    from src.partition_triangles import enumerate_parallel

    g = fixture()
    exact = Reference.build(g, config(tmp_path))
    tri = enumerate_parallel(exact.edges, exact.degree, 5, 2)
    assert {tuple(sorted(t)) for t in tri.T} == {tuple(sorted(t)) for t in exact.tri.T}
    with pytest.raises(ValueError, match="exceeds cap"):
        enumerate_parallel(exact.edges, exact.degree, 0, 2)


def test_multilevel_lift_and_audit(tmp_path):
    g = fixture()
    cfg = config(
        tmp_path, method="multilevel", coarse_nodes=4, candidate_parts=1, refine_steps=2
    )
    events = []
    res = run(g, cfg, "cpu", lambda *a: events.append(a))
    owner = np.asarray(res["owners"])
    assert res["backend"]["coarse_nodes"] <= 4
    assert res["metrics"]["sizes"] == [3, 3]
    for group in (0, 1):
        counts = np.bincount(owner[g.group.numpy() == group], minlength=2)
        assert counts.max() - counts.min() <= 1
    quotient = np.load(tmp_path / "quotient.npz")
    assert (
        quotient["coarse_edge_multiplicity"].sum() + quotient["internal_edges"].sum()
        == g.m
    )
    assert all(ev[1]["stage"] == "quotient" for ev in events)
    assert res["metrics"]["loss"] == pytest.approx(
        hard_audit(Reference.build(g, cfg), owner, 2, cfg)["loss"]
    )


def test_frozen_inference_replays_and_transfers(tmp_path):
    g = fixture()
    cfg = config(tmp_path / "train")
    fit = run(g, cfg, "cpu", lambda *args: None)
    cfg.frozen_from = cfg.out
    cfg.method = "frozen_transfer"
    cfg.out = tmp_path / "same"
    replay = run(g, cfg, "cpu", lambda *args: None)
    assert replay["owners"] == fit["owners"]
    cfg.out = tmp_path / "new"
    transfer = run(
        fixture([(0, i) for i in range(1, 6)]), cfg, "cpu", lambda *args: None
    )
    assert transfer["metrics"]["sizes"] == [3, 3]
    assert transfer["backend"]["fit_epochs"] == 0


def test_edgeless_graph_and_missing_attributes(tmp_path):
    g = fixture([])
    g.group.fill_(-1)
    cfg = config(
        tmp_path,
        method="learned",
        parts=6,
        w_node=0.0,
        w_edge=0.0,
        w_cut=0.0,
        w_retention=0.0,
    )
    res = run(g, cfg, "cpu", lambda *a: None)
    assert res["metrics"]["sizes"] == [1] * 6
    assert res["metrics"]["degree"] == 0
    assert res["metrics"]["original_isolates"] == 6
    assert res["metrics"]["node"] is None and res["metrics"]["retention"] is None
    assert res["metrics"]["cut"] is None
    cfg.w_retention = 0.5
    with pytest.raises(ValueError, match="no eligible support"):
        run(g, cfg, "cpu", lambda *a: None)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 16, 41])
def test_fixed_order_prefix_and_gradient(n):
    from src.partition_model import _Prefix

    x = torch.linspace(-1.0, 2.0, n, dtype=torch.float64).requires_grad_()
    probe = torch.arange(n, dtype=x.dtype).sin()
    actual = _Prefix.apply(x)
    expected = x.cumsum(0)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, probe)[0],
        torch.autograd.grad(expected, x, probe)[0],
    )


def test_feasibility_precedes_loss_and_status(tmp_path):
    from src.config import resolve
    from src.partition_audit import constraint_rank, constraint_report

    cfg = config(tmp_path, max_cut=0.2, min_group_retention=0.6)
    feasible = dict(loss=0.9, **constraint_report(0.2, {"0": 0.6, "1": 0.8}, cfg))
    violating = dict(loss=0.1, **constraint_report(0.3, {"0": 0.4, "1": 0.8}, cfg))
    assert constraint_rank(feasible) < constraint_rank(violating)
    assert violating["constraint_violation"] == pytest.approx(0.2)
    cfg.method = "stratified"
    cfg.max_cut = 0.0
    cfg.min_group_retention = 1.0
    fixed = run(fixture(), cfg, "cpu", lambda *args: None)
    assert fixed["status"] == "no_feasible_candidate_found"
    assert fixed["constraint_selection"]["diagnostic_only"]
    metrics = fixed["metrics"]
    violation = max(metrics["cut"], 1 - min(metrics["retention_by_group"].values()))
    assert fixed["constraint_selection"][
        "smallest_observed_violation"
    ] == pytest.approx(violation)
    for key in ("max_cut", "min_group_retention"):
        with pytest.raises(ValueError, match=key):
            resolve({"task": "sparse", key: 0.1})
        with pytest.raises(ValueError, match=key):
            resolve({"task": "partition", key: 1.01})


@pytest.mark.parametrize(
    ("method", "cap", "floor"),
    [("learned", 1.0, 0.0), ("learned", 0.0, 1.0), ("multilevel", 0.5, 0.25)],
)
def test_constrained_epoch_selection(tmp_path, method, cap, floor):
    cfg = config(
        tmp_path,
        method=method,
        epochs=4,
        max_cut=cap,
        min_group_retention=floor,
        coarse_nodes=4,
        candidate_parts=2,
        refine_steps=0,
    )
    frames = []
    report = run(
        fixture(),
        cfg,
        "cpu",
        lambda e, m, _: frames.append((m["constraint_violation"], m["loss"], e)),
    )
    chosen = min(frames)
    assert report["best_epoch"] == chosen[2]
    assert report["constraint_selection"][
        "smallest_observed_violation"
    ] == pytest.approx(chosen[0])
    assert report["metrics"]["loss"] == pytest.approx(chosen[1])
    assert report["status"] == (
        "completed" if chosen[0] == 0 else "no_feasible_candidate_found"
    )
    if method == "multilevel":
        assert report["backend"]["selection_graph"] == "lifted original graph"


def test_undefined_min_group_retention_is_rejected(tmp_path):
    g = fixture()
    g.group.fill_(-1)
    cfg = config(
        tmp_path,
        method="random",
        w_node=0.0,
        w_edge=0.0,
        w_retention=0.0,
        min_group_retention=0.1,
    )
    with pytest.raises(ValueError, match="original nonisolated vertices"):
        run(g, cfg, "cpu", lambda *args: None)
