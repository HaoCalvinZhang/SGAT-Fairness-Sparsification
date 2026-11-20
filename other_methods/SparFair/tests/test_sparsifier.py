"""The supervised sparsifier: budget, symmetry, and gradient flow."""

import pytest
import torch

from sparfair.graph import build_csr, canonical_undirected
from sparfair.models.sparsifier import (
    SupervisedSparsifier,
    group_balance_penalty,
    gumbel_topk_weights,
    multinomial_st_weights,
    ratio_penalty,
)


def _fixture(num_nodes=40, num_edges=200, seed=0):
    generator = torch.Generator().manual_seed(seed)
    source = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    target = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    keep = source != target
    edge_index = torch.stack(
        (torch.cat([source[keep], target[keep]]),
         torch.cat([target[keep], source[keep]])), dim=0
    )
    x = torch.randn(num_nodes, 6, generator=generator)
    csr = build_csr(edge_index, num_nodes)
    undirected, inverse = canonical_undirected(csr.edge_index)
    sensitive = torch.randint(0, 2, (num_nodes,), generator=generator)
    return x, csr, undirected, inverse, sensitive, num_nodes


def test_gumbel_topk_retains_exactly_k_edges():
    logits = torch.randn(100)
    mask, _ = gumbel_topk_weights(logits, 30, temperature=0.5)
    assert int(mask.sum()) == 30


def test_gumbel_topk_weights_are_one_in_the_forward_pass():
    """Straight-through: the forward value is the hard mask, not the sigmoid."""

    logits = torch.randn(50)
    mask, weights = gumbel_topk_weights(logits, 20, temperature=0.5)
    assert torch.allclose(weights[mask], torch.ones(int(mask.sum())), atol=1e-6)
    assert torch.allclose(weights[~mask], torch.zeros(int((~mask).sum())), atol=1e-6)


def test_gumbel_topk_passes_gradient_to_the_logits():
    logits = torch.randn(60, requires_grad=True)
    _, weights = gumbel_topk_weights(logits, 20, temperature=0.5)
    weights.sum().backward()

    assert logits.grad is not None
    assert float(logits.grad.abs().sum()) > 0.0


def test_multinomial_sampler_retains_exactly_k_edges():
    probabilities = torch.rand(80) + 0.05
    mask, weights = multinomial_st_weights(probabilities, 25)
    assert int(mask.sum()) == 25
    assert torch.isfinite(weights).all()


def test_sampler_respects_the_target_ratio():
    x, csr, undirected, inverse, sensitive, num_nodes = _fixture()
    sparsifier = SupervisedSparsifier(in_channels=6, hidden_channels=8)

    for ratio in (0.25, 0.5, 1.0):
        sample = sparsifier(
            x, csr, undirected, inverse, sensitive,
            target_ratio=ratio, temperature=0.5,
        )
        expected = max(1, round(ratio * sample.num_candidates))
        assert sample.num_retained == expected


def test_full_ratio_keeps_every_edge_but_still_weights_them():
    """At ratio 1.0 the sparsifier must become a learned edge *reweighting*."""

    x, csr, undirected, inverse, sensitive, _ = _fixture()
    sparsifier = SupervisedSparsifier(in_channels=6, hidden_channels=8)

    sample = sparsifier(
        x, csr, undirected, inverse, sensitive,
        target_ratio=1.0, temperature=0.5,
    )

    assert sample.num_retained == sample.num_candidates
    assert sample.edge_index.size(1) == csr.edge_index.size(1)
    # The learned probabilities are still non-degenerate, so they carry signal.
    assert float(sample.probabilities.std()) > 0.0
    # And gradients still reach the scorer through the weights.
    sample.edge_weight.sum().backward()
    assert any(
        parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0
        for parameter in sparsifier.scorer.parameters()
    )


def test_sampled_subgraph_is_symmetric():
    """Scoring per undirected edge must keep both directions in or out together."""

    x, csr, undirected, inverse, sensitive, _ = _fixture()
    sparsifier = SupervisedSparsifier(in_channels=6, hidden_channels=8)

    sample = sparsifier(
        x, csr, undirected, inverse, sensitive,
        target_ratio=0.5, temperature=0.5,
    )

    edges = {(int(a), int(b)) for a, b in sample.edge_index.t().tolist()}
    assert edges
    for a, b in edges:
        assert (b, a) in edges


def test_gradient_reaches_both_the_encoder_and_the_scorer():
    x, csr, undirected, inverse, sensitive, _ = _fixture()
    sparsifier = SupervisedSparsifier(in_channels=6, hidden_channels=8)

    sample = sparsifier(
        x, csr, undirected, inverse, sensitive,
        target_ratio=0.5, temperature=0.5,
    )
    sample.edge_weight.sum().backward()

    encoder_grad = sum(
        float(p.grad.abs().sum()) for p in sparsifier.encoder.parameters()
        if p.grad is not None
    )
    scorer_grad = sum(
        float(p.grad.abs().sum()) for p in sparsifier.scorer.parameters()
        if p.grad is not None
    )
    assert encoder_grad > 0.0
    assert scorer_grad > 0.0


def test_retained_edges_are_a_subset_of_the_original_edges():
    x, csr, undirected, inverse, sensitive, _ = _fixture()
    sparsifier = SupervisedSparsifier(in_channels=6, hidden_channels=8)
    sample = sparsifier(
        x, csr, undirected, inverse, sensitive,
        target_ratio=0.4, temperature=0.5,
    )

    original = {(int(a), int(b)) for a, b in csr.edge_index.t().tolist()}
    for a, b in sample.edge_index.t().tolist():
        assert (int(a), int(b)) in original


def test_ratio_penalty_is_zero_at_the_target():
    probabilities = torch.full((50,), 0.3)
    assert float(ratio_penalty(probabilities, 0.3)) == pytest.approx(0.0)


def test_group_balance_penalty_is_zero_when_every_node_hits_the_target():
    """Two groups fully interconnected: every node's cross-group ratio is 1.0,
    and the graph prior is also 1.0, so the penalty must vanish."""

    # Complete bipartite graph between {0,1} (group 0) and {2,3} (group 1).
    undirected = torch.tensor([[0, 0, 1, 1], [2, 3, 2, 3]])
    probabilities = torch.ones(4)
    sensitive = torch.tensor([0, 0, 1, 1])

    penalty = group_balance_penalty(
        probabilities, undirected, sensitive, 4, target="prior"
    )
    assert float(penalty) == pytest.approx(0.0, abs=1e-6)


def test_group_balance_penalty_is_positive_for_segregated_neighborhoods():
    """Half the target: a graph with no cross-group edges must be penalized."""

    undirected = torch.tensor([[0, 2], [1, 3]])  # 0-1 (same), 2-3 (same)
    probabilities = torch.ones(2)
    sensitive = torch.tensor([0, 0, 1, 1])

    penalty = group_balance_penalty(
        probabilities, undirected, sensitive, 4, target="half"
    )
    assert float(penalty) == pytest.approx(0.25, abs=1e-6)


def test_group_balance_penalty_is_differentiable():
    undirected = torch.tensor([[0, 0, 1], [1, 2, 2]])
    probabilities = torch.rand(3, requires_grad=True)
    sensitive = torch.tensor([0, 1, 1])

    group_balance_penalty(
        probabilities, undirected, sensitive, 3, target="half"
    ).backward()
    assert float(probabilities.grad.abs().sum()) > 0.0


def test_group_balance_penalty_ignores_unknown_group_members():
    undirected = torch.tensor([[0, 0], [1, 2]])
    probabilities = torch.ones(2)
    all_unknown = torch.tensor([-1, -1, -1])

    penalty = group_balance_penalty(
        probabilities, undirected, all_unknown, 3, target="half"
    )
    assert float(penalty) == pytest.approx(0.0)
