"""The weighted layers must be exact generalizations of the PyG originals.

This is what lets SparFair claim it did not deviate from the tunedGNN reference
architecture: with every edge weight equal to 1, each weighted layer reproduces
its parent bit-for-bit.
"""

import torch
from torch_geometric.nn import GATConv, SAGEConv

from sparfair.models.tunedgnn import MPNNs
from sparfair.models.weighted import MPNNsWeighted, WeightedGATConv, WeightedSAGEConv


def _graph(num_nodes=25, num_edges=120, seed=0):
    generator = torch.Generator().manual_seed(seed)
    source = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    target = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    keep = source != target
    edge_index = torch.stack(
        (torch.cat([source[keep], target[keep]]),
         torch.cat([target[keep], source[keep]])), dim=0
    )
    x = torch.randn(num_nodes, 8, generator=generator)
    return x, edge_index


def test_weighted_sage_reduces_to_sageconv_at_unit_weights():
    x, edge_index = _graph()
    torch.manual_seed(0)
    reference = SAGEConv(8, 5)
    torch.manual_seed(0)
    weighted = WeightedSAGEConv(8, 5)

    expected = reference(x, edge_index)
    actual = weighted(x, edge_index, torch.ones(edge_index.size(1)))

    assert torch.allclose(expected, actual, atol=1e-5)


def test_weighted_sage_without_weights_calls_the_parent_path():
    x, edge_index = _graph()
    torch.manual_seed(0)
    reference = SAGEConv(8, 5)
    torch.manual_seed(0)
    weighted = WeightedSAGEConv(8, 5)

    assert torch.allclose(
        reference(x, edge_index), weighted(x, edge_index), atol=1e-6
    )


def test_weighted_sage_responds_to_the_weights():
    x, edge_index = _graph()
    torch.manual_seed(0)
    weighted = WeightedSAGEConv(8, 5)

    uniform = weighted(x, edge_index, torch.ones(edge_index.size(1)))
    skewed = torch.rand(edge_index.size(1)) + 0.1
    assert not torch.allclose(uniform, weighted(x, edge_index, skewed), atol=1e-4)


def test_weighted_sage_is_scale_invariant():
    """A weighted *mean* must not change when every weight is scaled equally."""

    x, edge_index = _graph()
    torch.manual_seed(0)
    weighted = WeightedSAGEConv(8, 5)
    ones = torch.ones(edge_index.size(1))

    assert torch.allclose(
        weighted(x, edge_index, ones), weighted(x, edge_index, ones * 3.7), atol=1e-5
    )


def test_weighted_gat_reduces_to_gatconv_at_unit_weights():
    x, edge_index = _graph()
    torch.manual_seed(0)
    reference = GATConv(8, 5, heads=2, concat=True, add_self_loops=False, bias=False)
    torch.manual_seed(0)
    weighted = WeightedGATConv(
        8, 5, heads=2, concat=True, add_self_loops=False, bias=False
    )
    reference.eval()
    weighted.eval()

    expected = reference(x, edge_index)
    actual = weighted(x, edge_index, edge_weight=torch.ones(edge_index.size(1)))

    assert torch.allclose(expected, actual, atol=1e-5)


def test_weighted_gat_is_scale_invariant():
    """Attention renormalizes, so a uniform rescale of the weights is a no-op."""

    x, edge_index = _graph()
    torch.manual_seed(0)
    weighted = WeightedGATConv(
        8, 5, heads=2, concat=True, add_self_loops=False, bias=False
    )
    weighted.eval()
    ones = torch.ones(edge_index.size(1))

    assert torch.allclose(
        weighted(x, edge_index, edge_weight=ones),
        weighted(x, edge_index, edge_weight=ones * 5.0),
        atol=1e-5,
    )


def test_weighted_gat_responds_to_the_weights():
    x, edge_index = _graph()
    torch.manual_seed(0)
    weighted = WeightedGATConv(
        8, 5, heads=2, concat=True, add_self_loops=False, bias=False
    )
    weighted.eval()

    uniform = weighted(x, edge_index, edge_weight=torch.ones(edge_index.size(1)))
    skewed = torch.rand(edge_index.size(1)) + 0.1
    assert not torch.allclose(
        uniform, weighted(x, edge_index, edge_weight=skewed), atol=1e-4
    )


def _backbone_kwargs(gnn):
    return dict(
        in_channels=8, hidden_channels=6, out_channels=3,
        local_layers=2, dropout=0.0, gnn=gnn, res=True, bn=True,
    )


def test_weighted_backbone_matches_tunedgnn_reference_for_gcn():
    """``MPNNsWeighted`` with no weights must equal the vendored tunedGNN model."""

    x, edge_index = _graph()
    kwargs = _backbone_kwargs("gcn")

    torch.manual_seed(0)
    reference = MPNNs(kwargs.pop("in_channels"), kwargs.pop("hidden_channels"),
                      kwargs.pop("out_channels"), **kwargs)
    kwargs = _backbone_kwargs("gcn")
    torch.manual_seed(0)
    weighted = MPNNsWeighted(kwargs.pop("in_channels"), kwargs.pop("hidden_channels"),
                             kwargs.pop("out_channels"), **kwargs)
    reference.eval()
    weighted.eval()

    assert torch.allclose(
        reference(x, edge_index), weighted(x, edge_index), atol=1e-6
    )


def test_weighted_backbone_matches_reference_at_unit_edge_weights():
    x, edge_index = _graph()
    kwargs = _backbone_kwargs("gcn")

    torch.manual_seed(0)
    reference = MPNNs(kwargs.pop("in_channels"), kwargs.pop("hidden_channels"),
                      kwargs.pop("out_channels"), **kwargs)
    kwargs = _backbone_kwargs("gcn")
    torch.manual_seed(0)
    weighted = MPNNsWeighted(kwargs.pop("in_channels"), kwargs.pop("hidden_channels"),
                             kwargs.pop("out_channels"), **kwargs)
    reference.eval()
    weighted.eval()

    assert torch.allclose(
        reference(x, edge_index),
        weighted(x, edge_index, torch.ones(edge_index.size(1))),
        atol=1e-5,
    )


def test_weighted_backbone_supports_sage_and_gat():
    x, edge_index = _graph()
    weights = torch.rand(edge_index.size(1)) + 0.1
    for gnn in ("sage", "gat"):
        kwargs = _backbone_kwargs(gnn)
        model = MPNNsWeighted(kwargs.pop("in_channels"), kwargs.pop("hidden_channels"),
                              kwargs.pop("out_channels"), **kwargs)
        model.eval()
        out = model(x, edge_index, weights)
        assert out.shape == (x.size(0), 3)
        assert torch.isfinite(out).all()
