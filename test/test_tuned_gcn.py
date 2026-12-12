"""Cora protocol compatibility and independent checks of the deployed tuned GCN."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import resolve
from src.data import load_graph, tunedgnn_cora_split
from src.evaluate import evaluate
from src.runner import execute
from src.sparse import predict_frozen
from src.tuned_gcn import TunedGCN, fixed_operator


def test_cora_preset_and_legacy_materialized_config(tmp_path):
    short = tmp_path / "experiment.json"
    short.write_text(
        json.dumps(
            {"schema_version": 1, "graph": "cora", "sparse_policy": "task_guided"}
        )
    )
    cfg = resolve({"config": short})
    assert (cfg.backbone, cfg.gnn_hidden, cfg.gnn_layers, cfg.hidden) == (
        "tuned_gcn",
        256,
        3,
        64,
    )
    assert (cfg.epochs, cfg.lr, cfg.dropout, cfg.weight_decay) == (
        500,
        0.003,
        0.5,
        0.0005,
    )
    for graph in ("cora-custom", "cora-tunedgnn"):
        reference = resolve({"graph": graph})
        assert (reference.backbone, reference.gnn_layers, reference.gnn_hidden) == (
            "tuned_gcn",
            3,
            512,
        )
        assert (reference.lr, reference.dropout) == (0.001, 0.7)
    assert resolve({"graph": "karate"}).backbone == "gcn"
    overrides = resolve(
        {"config": short, "gnn_hidden": 17, "gnn_layers": 2, "dropout": 0.45}
    )
    assert (overrides.gnn_hidden, overrides.gnn_layers, overrides.dropout) == (
        17,
        2,
        0.45,
    )

    # A complete prior config can predate both sparse_policy and the backbone flag.
    previous = vars(
        resolve({"graph": "cora", "backbone": "gcn", "epochs": 12, "dropout": 0.31})
    ).copy()
    for key in ("backbone", "gnn_layers", "gnn_hidden", "sparse_policy"):
        previous.pop(key)
    archive = tmp_path / "archived.json"
    archive.write_text(json.dumps(previous))
    restored = resolve({"config": archive})
    assert (restored.backbone, restored.epochs, restored.dropout) == ("gcn", 12, 0.31)
    assert resolve(previous).backbone == "gcn"
    assert resolve({"config": archive, "backbone": "tuned_gcn"}).backbone == "tuned_gcn"
    with pytest.raises(ValueError, match="positive"):
        resolve({"graph": "cora", "gnn_layers": 0})


def _index_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def test_class_split_matches_upstream_indices_without_consuming_training_rng():
    # Golden arrays from upstream medium_graph/data_utils.py class_rand_splits,
    # seed 123, 20/500/1000, using this fixed label vector. Order is significant.
    labels = torch.arange(2800) % 7
    expected = [
        "836b2342672e9d24e9b2ca5fc90859d31ae90ebe889c33be9adf17e0dfe2a68f",
        "19e166367e8f6c269d00fab5b768d54fad8284ce51fc443cfa7cbd53d458e3b4",
        "bb6df8546dfbf369e868601971721472de70e7f29852893b20f705d574cb1727",
    ]
    with torch.random.fork_rng(devices=[]):
        for seed in (3, 819):
            torch.manual_seed(seed)
            before = torch.get_rng_state()
            train, val, test = tunedgnn_cora_split(labels)
            assert torch.equal(before, torch.get_rng_state())
            assert [_index_hash(ix) for ix in (train, val, test)] == expected
            assert len(np.unique(np.concatenate((train, val, test)))) == 1640
            assert torch.equal(torch.bincount(labels[train]), torch.full((7,), 20))


def test_pinned_cora_adapter_matches_upstream_split_membership():
    cache = Path(
        os.environ.get(
            "FAIRSPARSEPART_CORA",
            "/rcfs/scratch/dass304/EDSparse/data/Planetoid/Cora/processed/data.pt",
        )
    )
    if not cache.exists():
        pytest.skip("verified Cora data cache unavailable")
    pytest.importorskip("torch_geometric")
    g = load_graph(resolve({"graph": "cora-tunedgnn"}))
    # The graph adapter exposes masks, so these reference hashes use sorted IDs.
    assert [
        _index_hash(mask.nonzero().flatten()) for mask in (g.train, g.val, g.test)
    ] == [
        "1e81acf8df8cb8e2cd9840bf2dd332d204bf9360dbd403053de5eb3ee1505a0f",
        "7b56a5fbdc9d679a73766c9bd0a3b7a11dafe34933f86b1782acc2980a501c38",
        "a98adfa8ab73228a93d2e0726fe30ef29941d1874994b02c1226603aefb6f7a8",
    ]


def test_weighted_and_cached_gcn_match_dense_normalization_and_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        net = TunedGCN(3, 5, 2, 0.7, 3).double().eval()
        x = torch.randn(6, 3, dtype=torch.double, requires_grad=True)
    # Irregular degree and isolated vertex distinguish normalization and self-loops.
    edges = torch.tensor([[0, 1, 1, 2], [1, 2, 4, 3]])
    basis = torch.zeros(4, 6, 6, dtype=x.dtype)
    basis[torch.arange(4), edges[0], edges[1]] = 1
    basis += basis.transpose(1, 2).clone()

    def dense(weights):
        adj = torch.eye(len(x), dtype=x.dtype) + (weights[:, None, None] * basis).sum(0)
        scale = adj.sum(1).rsqrt()
        norm = scale[:, None] * adj * scale[None, :]
        h = x
        for layer, bias in zip(net.convolutions, net.biases):
            h = (norm @ (h @ layer.weight.T) + bias).relu()
        return h @ net.readout.weight.T + net.readout.bias

    weights = torch.tensor([0.1, 0.35, 0.72, 0.9], dtype=x.dtype, requires_grad=True)
    measured, reference = net(x, edges, weights, 2), dense(weights)
    torch.testing.assert_close(measured, reference)
    actual_grad = torch.autograd.grad(measured.square().sum(), (x, weights))
    target_grad = torch.autograd.grad(reference.square().sum(), (x, weights))
    torch.testing.assert_close(actual_grad, target_grad)
    assert actual_grad[1].abs().max() > 0

    measured = net.forward_fixed(x, fixed_operator(x, edges))
    reference = dense(torch.ones_like(weights))
    torch.testing.assert_close(measured, reference)
    torch.testing.assert_close(
        torch.autograd.grad(measured.sum(), x), torch.autograd.grad(reference.sum(), x)
    )


@pytest.mark.parametrize("method", ["full", "learned"])
def test_tuned_fit_and_label_free_frozen_replay(tmp_path, monkeypatch, method):
    monkeypatch.setenv("FAIRSPARSEPART_CATALOG", str(tmp_path / "catalog.jsonl"))
    monkeypatch.setenv("FAIRSPARSEPART_SCRATCH", str(tmp_path / "scratch"))
    cfg = resolve(
        {
            "task": "sparse",
            "graph": "karate",
            "method": method,
            "backbone": "tuned_gcn",
            "gnn_hidden": 12,
            "gnn_layers": 3,
            "hidden": 5,
            "epochs": 2,
            "dropout": 0.3,
            "edges": 20,
            "trace": "summary",
            "device": "cpu",
            "threads": 1,
            "defer_test": True,
            "out": str(tmp_path / method),
        }
    )
    report = execute(cfg)
    folder = Path(report["run_dir"])
    state = torch.load(folder / "sparse_best.pt", map_location="cpu", weights_only=True)
    identity = state["identity"]
    assert (identity["backbone"], identity["gnn_hidden"], identity["gnn_layers"]) == (
        "tuned_gcn",
        12,
        3,
    )
    assert "diffusion_teacher" not in identity
    assert report["construction"]["readout_initialization"] == "linear initialization"
    assert set(report["split_metrics"]) == {"train", "validation"}
    graph = load_graph(cfg)
    assert len(state["selected"]) == (graph.m if method == "full" else 20)
    graph.y = None
    prediction = predict_frozen(graph, folder / "sparse_best.pt", chunk_size=3)
    torch.testing.assert_close(prediction, state["logits"])
    recomputed = evaluate(folder, split="validation", device="cpu")
    assert recomputed["metrics"]["acc"] == pytest.approx(
        report["split_metrics"]["validation"]["acc"]
    )
