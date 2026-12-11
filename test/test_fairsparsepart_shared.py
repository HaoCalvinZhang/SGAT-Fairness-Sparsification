import numpy as np
import pytest
import torch

from src.common import EdgeScorer, propagate, retention
from src.config import resolve
from src.data import bundle, from_arrays


def test_canonical_ids_splits_and_original_isolates():
    g = bundle(
        [[1.0], [2.0], [3.0], [4.0]],
        [1, 0, 0, 3, 1],
        [0, 1, 1, 3, 2],
        [0, 1, 0, -1],
        [0, 1, 1, 0],
        [[0, 1], [2], [3]],
        ["b", "a", "c", "isolated"],
    )
    assert g.edges.T.tolist() == [[0, 1], [1, 2]]
    assert g.ids.tolist() == ["b", "a", "c", "isolated"]
    assert (g.audit["dropped_loops"], g.audit["merged_arcs"]) == (1, 2)
    r = retention(torch.tensor([1.0, 0.0]), g.edges, g.group, g.n)
    assert r["gap"] == 0 and r["rates"]["0"] == 0.5 and r["support"]["0"] == 2
    assert r["new_isolates"] == 1 and r["original_isolates"] == 1
    with pytest.raises(ValueError, match="disjoint"):
        bundle([[1], [1]], [0], [1], splits=[[0], [0], [1]])
    with pytest.raises(ValueError, match="weighted"):
        from_arrays(dict(u=[0], v=[1], x=[[1], [1]], weight=[-0.5]))
    csr = from_arrays(dict(x=np.eye(4), indptr=[0, 1, 3, 4, 4], indices=[1, 0, 2, 1]))
    torch.testing.assert_close(csr.edges, g.edges)


def test_chunked_spmm_has_correct_feature_and_gate_gradients():
    x = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    edges = torch.tensor([[0, 0, 2], [1, 2, 3]])
    weights = torch.tensor([0.0, 0.5, 1.0], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: propagate(a, edges, b, 1), (x, weights)
    )


def test_scorer_chunk_and_endpoint_invariance():
    torch.manual_seed(53)
    x = torch.randn(6, 3)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 5]])
    model = EdgeScorer(3, 8)

    def probe(e, block):
        model.zero_grad()
        scores = model(x, e, block)
        scores.square().sum().backward()
        return scores.detach(), [p.grad.detach().clone() for p in model.parameters()]

    dense, grad = probe(edges, 10)
    chunked, other = probe(edges.flip(0), 2)
    torch.testing.assert_close(dense, chunked)
    for a, b in zip(grad, other):
        torch.testing.assert_close(a, b)


def test_aliases_and_override_layers(tmp_path):
    path = tmp_path / "base.json"
    path.write_text('{"w_sp": 0.3, "budget": 0.4}')
    cfg = resolve(dict(config=path, w_dp=0.5, edges=2))
    assert cfg.w_dp == 0.5 and cfg.budget is None and cfg.edges == 2
    with pytest.raises(ValueError, match="duplicate"):
        resolve(dict(w_sp=0.5, w_dp=0.3))
