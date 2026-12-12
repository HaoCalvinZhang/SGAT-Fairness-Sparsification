from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.common import propagate
from src.predictive import SplitMetrics
from src.sparse import (
    Classifier,
    budget_gate,
    diffusion_targets,
    edge_budget,
    fixed_mask,
    predict_frozen,
    relaxed,
    run,
    task_edge_prior,
)


def graph():
    n = 24
    rng = torch.Generator().manual_seed(17)
    y = torch.arange(n) % 2
    group = torch.arange(n) // 2 % 2
    arcs = {
        (min(i, j), max(i, j))
        for i in range(n)
        for j in ((i + 1) % n, (i + 3) % n, (i + 8) % n)
    }
    ids = torch.arange(n)
    edges = torch.tensor(sorted(arcs)).T.contiguous()
    return SimpleNamespace(
        n=n,
        m=edges.shape[1],
        edges=edges,
        x=torch.randn(n, 5, generator=rng),
        y=y,
        group=group,
        train=ids < 12,
        val=(ids >= 12) & (ids < 20),
        test=ids >= 20,
    )


def cfg(out, **opts):
    args = {
        "epochs": 2,
        "hidden": 8,
        "lr": 0.01,
        "seed": 11,
        "chunk_size": 16,
        "out": out,
        "resume": None,
        "edges": None,
        "budget": 0.3,
        "temperature": 1.0,
        "trace": "summary",
        "method": "learned",
        "w_dp": 0.1,
        "w_acc": 1.0,
        "w_eo": 0.1,
        "w_eod": 0.1,
        "w_cegap": 0.1,
        "w_retention": 0.1,
        "dropout": 0.2,
    }
    return SimpleNamespace(**(args | opts))


def test_gate_budget_gradient_and_ties():
    v = torch.tensor([1.0, -2.0, 0.0, 2.5], dtype=torch.double)
    logits = torch.tensor(
        [-0.6, 0.3, 0.8, -0.2], dtype=torch.double, requires_grad=True
    )

    def weighted(s):
        return (relaxed(s, 2, 0.8) * v).sum()

    grad = torch.autograd.grad(weighted(logits), logits)[0]
    h = 1e-5
    dirs = torch.eye(4, dtype=torch.double)
    numerical = torch.stack(
        [(weighted(logits + h * e) - weighted(logits - h * e)) / (2 * h) for e in dirs]
    )
    torch.testing.assert_close(grad, numerical, atol=1e-7, rtol=1e-6)
    assert abs(grad.sum().item()) < 1e-9
    for b in range(5):
        deterministic = budget_gate(torch.zeros_like(logits), b, 0.8, training=False)
        assert deterministic.tolist() == [1.0] * b + [0.0] * (4 - b)
        noisy = budget_gate(
            logits, b, 0.8, training=True, generator=torch.Generator().manual_seed(42)
        )
        assert torch.equal(noisy.sort().values, deterministic.sort().values)
        if b in (1, 2, 3):
            assert (
                torch.autograd.grad((v * noisy).sum(), logits)[0][noisy == 0]
                .abs()
                .max()
                > 0
            )
    assert edge_budget(cfg(None, budget=0.3), 78) == 23


def test_full_candidate_gradient_and_physically_sliced_prediction():
    g = graph()
    model = Classifier(5, 6, 2, 0.0).eval()
    mask = (torch.arange(g.m) % 3 != 0).float().requires_grad_()
    dense = model(g.x, g.edges, mask, 7)
    selected = mask.bool()
    sparse = model(g.x, g.edges[:, selected], torch.ones(int(selected.sum())), 7)
    torch.testing.assert_close(dense, sparse)
    loss = dense[g.train, 0].square().mean()
    dropped = torch.autograd.grad(loss, mask)[0][~selected]
    assert dropped.abs().max() > 0
    empty = propagate(g.x, g.edges, torch.zeros(g.m), 7)
    torch.testing.assert_close(empty, g.x)


def test_task_prior_uses_training_endpoints_and_is_symmetric_and_chunk_invariant():
    g = graph()
    ids = g.train.nonzero().flatten()
    labels = g.y[ids]
    belief, confidence, _ = diffusion_targets(g.x, g.edges, ids, labels, 2, 5)
    assert not confidence[ids].any()
    torch.testing.assert_close(
        belief[ids], torch.nn.functional.one_hot(labels, 2).to(g.x)
    )
    args = (ids, labels, belief)
    prior = task_edge_prior(g.x, g.edges, *args, 5)
    assert torch.isfinite(prior).all() and prior.std() > 0
    reverse = task_edge_prior(g.x, g.edges.flip(0), *args, g.m)
    torch.testing.assert_close(prior, reverse)
    other_labels = g.y[ids].roll(3)
    other_labels[0] = other_labels[1]
    updated, _, _ = diffusion_targets(g.x, g.edges, ids, other_labels, 2, 5)
    changed = task_edge_prior(g.x, g.edges, ids, other_labels, updated, 5)
    assert not torch.allclose(prior, changed)


def test_first_order_edge_update_and_readout_are_present_in_export(tmp_path):
    torch.set_num_threads(1)
    g = graph()
    frames = []
    run(g, cfg(tmp_path), "cpu", lambda e, m, ids: frames.append(m))
    final = torch.load(tmp_path / "sparse_last.pt", weights_only=True)
    assert final["model"]["scorer.edge_utility"].abs().max() > 0
    assert frames[0]["noise_scale"] == 1 and frames[1]["noise_scale"] < 1
    assert all(0 <= m["sampled_deployed_jaccard"] <= 1 for m in frames)


def test_predictive_gaps_and_missing_support():
    labels = torch.tensor([0, 1, 0, 1])
    groups = torch.tensor([0, 0, 1, 1])
    split = torch.ones(4, dtype=torch.bool)
    logits = torch.tensor([[2.0, 0.0], [0.0, 1.0], [3.0, 0.0], [1.0, 0.0]])

    def eval_split(c):
        return SplitMetrics(c, groups, split, 2, torch.arange(2)).evaluate(
            logits, hard=True, detailed=True
        )

    result = eval_split(labels)
    assert [result[k] for k in ("acc", "dp", "eo", "eod")] == [0.75, 0.5, 1.0, 1.0]
    ce = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    assert result["cegap"] == pytest.approx(
        np.mean([abs(float(ce[groups == i].mean() - ce.mean())) for i in (0, 1)])
    )
    labels[3] = 0
    missing = eval_split(labels)
    assert missing["eo"] is None and missing["eod"] is None
    assert "eo" in missing["undefined"]


def test_multiclass_macro_conditional_support():
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    groups = torch.tensor([0, 0, 0, 1, 1, 1])
    logits = torch.eye(3)[torch.tensor([0, 1, 2, 0, 0, 0])] * 10
    measures = SplitMetrics(labels, groups, labels >= 0, 3, torch.arange(2))
    report = measures.evaluate(logits, hard=True, detailed=True)
    assert report["eo"] == pytest.approx(2 / 3)
    assert report["eod"] == 1
    assert report["supported_classes"]["eod"] == 3


def test_fixed_masks_and_components():
    edges = torch.tensor([[0, 0, 1, 3], [1, 2, 2, 4]])
    g = SimpleNamespace(n=6, m=4, edges=edges, x=torch.ones(6, 2))
    for method in ["random", "knn", "mst", "full"]:
        for b in range(5):
            mask, audit = fixed_mask(method, g, b, 1, 9, 2)
            assert int(mask.sum()) == (4 if method == "full" else b)
            assert audit["original_components"] == 3
            if method == "mst":
                assert audit["connectivity_feasible"] == (b >= 3)
                assert audit["output_components"] == max(6 - b, 3)
            if method == "knn" and b == 2:
                assert mask.tolist() == [1, 1, 0, 0]


def test_test_labels_do_not_select_mask_and_resume(tmp_path):
    torch.set_num_threads(1)
    g = graph()
    frames = []
    first = run(g, cfg(tmp_path / "first"), "cpu", lambda *args: frames.append(args))
    assert frames[0][1]["scorer_grad_max"] > 0
    assert frames[0][2] is None
    g.y[g.test] = 1 - g.y[g.test]
    second = run(g, cfg(tmp_path / "second"), "cpu", lambda *args: None)
    assert first["selected"] == second["selected"]
    assert first["selection_epoch"] == second["selection_epoch"]
    for k in ("model", "logits"):
        a = torch.load(tmp_path / "first" / "sparse_best.pt", weights_only=True)[k]
        b = torch.load(tmp_path / "second" / "sparse_best.pt", weights_only=True)[k]
        torch.testing.assert_close(a, b)
    short = cfg(tmp_path / "short", epochs=1)
    run(g, short, "cpu", lambda *args: None)
    again = run(
        g,
        cfg(tmp_path / "resumed", resume=short.out / "sparse_last.pt"),
        "cpu",
        lambda *args: None,
    )
    assert again["selected"] == first["selected"]
    assert again["split_metrics"] == second["split_metrics"]

    # Frozen inference neither needs a scorer forward nor access to labels.
    g.y = None
    checkpoint = tmp_path / "resumed" / "sparse_best.pt"
    torch.testing.assert_close(
        predict_frozen(g, checkpoint),
        torch.load(checkpoint, weights_only=True)["logits"],
    )
    g.x[0, 0] += 1
    with pytest.raises(ValueError, match="feature rows"):
        predict_frozen(g, checkpoint)
