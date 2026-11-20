"""Native CSR fanout sampling."""

import torch

from sparfair.graph import (
    build_csr,
    canonical_undirected,
    csr_fanout_mask,
    csr_fanout_sample,
    multi_hop_fanout_sample,
)


def _random_symmetric_graph(num_nodes=60, num_edges=400, seed=0):
    generator = torch.Generator().manual_seed(seed)
    source = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    target = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    keep = source != target
    source, target = source[keep], target[keep]
    return torch.stack(
        (torch.cat([source, target]), torch.cat([target, source])), dim=0
    )


def test_csr_rowptr_matches_in_degree():
    edge_index = _random_symmetric_graph()
    csr = build_csr(edge_index, 60)

    expected = torch.bincount(edge_index[1], minlength=60)
    assert torch.equal(csr.degrees, expected)
    assert int(csr.rowptr[-1]) == edge_index.size(1)


def test_csr_is_sorted_by_destination():
    csr = build_csr(_random_symmetric_graph(), 60)
    destinations = csr.edge_index[1]
    assert torch.all(destinations[1:] >= destinations[:-1])


def test_csr_order_maps_back_to_the_original_edges():
    edge_index = _random_symmetric_graph()
    csr = build_csr(edge_index, 60)
    assert torch.equal(csr.edge_index, edge_index[:, csr.order])


def test_fanout_caps_in_degree():
    edge_index = _random_symmetric_graph()
    csr = build_csr(edge_index, 60)
    fanout = 3

    sampled = csr_fanout_sample(edge_index, 60, fanout, csr=csr)

    degrees = torch.bincount(sampled[1], minlength=60)
    assert int(degrees.max()) <= fanout


def test_fanout_keeps_every_edge_of_low_degree_nodes():
    """A node with degree below the fanout must not lose any neighbor."""

    edge_index = _random_symmetric_graph()
    csr = build_csr(edge_index, 60)
    fanout = 5

    mask = csr_fanout_mask(csr, fanout)
    kept = torch.bincount(csr.edge_index[1][mask], minlength=60)
    expected = torch.minimum(csr.degrees, torch.full_like(csr.degrees, fanout))
    assert torch.equal(kept, expected)


def test_sampled_edges_are_a_subset_of_the_real_edges():
    edge_index = _random_symmetric_graph()
    csr = build_csr(edge_index, 60)
    sampled = csr_fanout_sample(edge_index, 60, 4, csr=csr)

    original = {(int(a), int(b)) for a, b in edge_index.t().tolist()}
    for a, b in sampled.t().tolist():
        assert (int(a), int(b)) in original


def test_fanout_is_deterministic_under_a_seeded_generator():
    edge_index = _random_symmetric_graph()
    csr = build_csr(edge_index, 60)

    first = csr_fanout_mask(csr, 3, generator=torch.Generator().manual_seed(7))
    second = csr_fanout_mask(csr, 3, generator=torch.Generator().manual_seed(7))
    assert torch.equal(first, second)


def test_fanout_varies_across_seeds():
    edge_index = _random_symmetric_graph()
    csr = build_csr(edge_index, 60)

    first = csr_fanout_mask(csr, 3, generator=torch.Generator().manual_seed(1))
    second = csr_fanout_mask(csr, 3, generator=torch.Generator().manual_seed(2))
    assert not torch.equal(first, second)


def test_negative_fanout_keeps_everything():
    edge_index = _random_symmetric_graph()
    csr = build_csr(edge_index, 60)
    assert bool(csr_fanout_mask(csr, -1).all())


def test_multi_hop_returns_one_edge_set_per_layer():
    csr = build_csr(_random_symmetric_graph(), 60)
    samples = multi_hop_fanout_sample(csr, (3, 5))

    assert len(samples) == 2
    assert int(torch.bincount(samples[0][1], minlength=60).max()) <= 3
    assert int(torch.bincount(samples[1][1], minlength=60).max()) <= 5


def test_canonical_undirected_halves_a_symmetric_edge_list():
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    unique, inverse = canonical_undirected(edge_index)

    assert unique.size(1) == 2
    assert bool((unique[0] <= unique[1]).all())
    # Both directions of the same edge map to the same undirected id.
    assert int(inverse[0]) == int(inverse[1])
    assert int(inverse[2]) == int(inverse[3])


def test_canonical_undirected_inverse_reconstructs_endpoints():
    edge_index = _random_symmetric_graph()
    unique, inverse = canonical_undirected(edge_index)

    low = torch.minimum(edge_index[0], edge_index[1])
    high = torch.maximum(edge_index[0], edge_index[1])
    assert torch.equal(unique[0][inverse], low)
    assert torch.equal(unique[1][inverse], high)
