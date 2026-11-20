"""The supervised sparsifier (Context.md section 5).

Pipeline for one training step:

1. ``NeighborEncoder`` runs GraphSAGE layers over a *fanout-limited* edge sample,
   producing ``h_u = F(u, NeighborSample(u))`` for every node in one pass.
2. ``EdgeScorer`` maps ``(h_u, h_v)`` to ``e(u,v) = sigmoid(MLP(...)) in (0,1)``,
   scored once per **undirected** edge so the sampled graph stays symmetric.
3. ``select_edges`` samples a target-ratio subgraph with a straight-through
   estimator, so gradients reach the scorer through the discrete choice.

At ``target_ratio == 1.0`` every edge is retained but the straight-through
weight still scales each message, which turns the sparsifier into a learned edge
reweighting rather than a no-op.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import scatter

from ..graph import CSRGraph, multi_hop_fanout_sample


class NeighborEncoder(nn.Module):
    """GraphSAGE encoder over an independently fanout-sampled edge set per layer."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("encoder must have at least one layer")
        self.convs = nn.ModuleList()
        dimensions = [in_channels] + [hidden_channels] * num_layers
        for layer in range(num_layers):
            self.convs.append(SAGEConv(dimensions[layer], dimensions[layer + 1]))
        self.dropout = dropout

    def reset_parameters(self) -> None:
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x: Tensor, edge_indices: list[Tensor]) -> Tensor:
        if len(edge_indices) != len(self.convs):
            raise ValueError("one sampled edge set is required per encoder layer")
        for conv, edges in zip(self.convs, edge_indices):
            x = F.relu(conv(x, edges))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class EdgeScorer(nn.Module):
    """Score undirected edges from their endpoints' sampled-neighborhood embeddings.

    The ``[h_u * h_v || |h_u - h_v|]`` pairing follows SGS-GNN's ``x*y | x-y``
    edge featurization.  The optional same-group indicator lets the scorer see
    whether an edge crosses the protected-attribute boundary, which is what makes
    fairness-driven edge selection learnable rather than incidental.
    """

    def __init__(
        self,
        hidden_channels: int,
        dropout: float = 0.2,
        use_sensitive_feature: bool = True,
    ):
        super().__init__()
        self.use_sensitive_feature = use_sensitive_feature
        width = 2 * hidden_channels + (2 if use_sensitive_feature else 0)
        self.fc1 = nn.Linear(width, hidden_channels)
        self.fc2 = nn.Linear(hidden_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def reset_parameters(self) -> None:
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()

    def forward(
        self,
        h: Tensor,
        undirected_edges: Tensor,
        sensitive: Tensor | None = None,
    ) -> Tensor:
        """Return one **logit** per undirected edge."""

        source = h[undirected_edges[0]]
        target = h[undirected_edges[1]]
        features = torch.cat([source * target, (source - target).abs()], dim=1)
        if self.use_sensitive_feature:
            features = torch.cat([features, _group_indicator(sensitive, undirected_edges,
                                                             features.device)], dim=1)
        hidden = F.relu(self.fc1(features))
        hidden = self.dropout(hidden)
        return self.fc2(hidden).reshape(-1)


def _group_indicator(
    sensitive: Tensor | None,
    undirected_edges: Tensor,
    device: torch.device,
) -> Tensor:
    """Two-column [same-group, known-group] indicator for each undirected edge."""

    num_edges = int(undirected_edges.size(1))
    if sensitive is None:
        return torch.zeros((num_edges, 2), device=device)
    groups = sensitive.to(device)
    source = groups[undirected_edges[0]]
    target = groups[undirected_edges[1]]
    known = (source >= 0) & (target >= 0)
    same = known & (source == target)
    return torch.stack([same.float(), known.float()], dim=1)


@dataclass
class SparseSample:
    """One sampled subgraph plus everything the loss terms need."""

    edge_index: Tensor  # [2, 2*K] symmetric, retained edges only
    edge_weight: Tensor  # [2*K] straight-through weights in (0, 1]
    undirected_edges: Tensor  # [2, U] all candidate undirected edges
    probabilities: Tensor  # [U] sigmoid(logit) per candidate edge
    retained_mask: Tensor  # [U] bool
    num_retained: int
    num_candidates: int

    @property
    def kept_fraction(self) -> float:
        return float(self.num_retained) / max(1, self.num_candidates)


def gumbel_topk_weights(
    logits: Tensor,
    k: int,
    *,
    temperature: float,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Perturbed top-k with a straight-through estimator.

    Returns ``(hard_mask, weights)``.  ``weights`` equals 1 in the forward pass on
    retained edges but carries the gradient of ``sigmoid((logit + g)/tau)``, so
    the scorer is trained through the discrete selection.
    """

    num_edges = int(logits.numel())
    k = max(1, min(int(k), num_edges))
    uniform = torch.rand(num_edges, device=logits.device, generator=generator)
    # Gumbel(0,1) = -log(-log(U)); clamp keeps log finite at the endpoints.
    gumbel = -torch.log(-torch.log(uniform.clamp(min=1e-10, max=1 - 1e-7)))
    perturbed = logits + gumbel
    soft = torch.sigmoid(perturbed / max(temperature, 1e-6))

    topk = torch.topk(perturbed, k=k, sorted=False).indices
    hard = torch.zeros_like(soft)
    hard[topk] = 1.0
    weights = (hard - soft).detach() + soft
    return hard.bool(), weights


def multinomial_st_weights(
    probabilities: Tensor,
    k: int,
    *,
    prior: Tensor | None = None,
    prior_coef: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """SGS-GNN's without-replacement sampler, kept for parity with prior work."""

    num_edges = int(probabilities.numel())
    k = max(1, min(int(k), num_edges))
    distribution = probabilities / probabilities.sum().clamp(min=1e-12)
    if prior is not None and prior_coef > 0.0:
        distribution = (1.0 - prior_coef) * distribution + prior_coef * prior
    sampled = torch.multinomial(
        distribution.clamp(min=1e-12), k, replacement=False, generator=generator
    )
    hard = torch.zeros_like(distribution)
    hard[sampled] = 1.0
    weights = (hard - distribution).detach() + distribution
    return hard.bool(), weights


def degree_prior(
    undirected_edges: Tensor,
    num_nodes: int,
) -> Tensor:
    """Normalized ``1/sqrt(d_u d_v)`` prior over undirected edges (SGS-GNN)."""

    degrees = torch.bincount(
        undirected_edges.reshape(-1), minlength=int(num_nodes)
    ).float().clamp(min=1.0)
    score = 1.0 / torch.sqrt(
        degrees[undirected_edges[0]] * degrees[undirected_edges[1]]
    )
    return score / score.sum().clamp(min=1e-12)


class SupervisedSparsifier(nn.Module):
    """Neighbor encoder + edge scorer + differentiable selection."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        encoder_layers: int = 1,
        encoder_fanouts: tuple[int, ...] = (10,),
        dropout: float = 0.2,
        sampler: str = "gumbel-topk",
        use_sensitive_feature: bool = True,
        degree_prior_coef: float = 0.0,
        neighbor_backend: str = "native",
    ):
        super().__init__()
        if len(encoder_fanouts) != encoder_layers:
            raise ValueError("encoder_fanouts must have one entry per encoder layer")
        self.encoder = NeighborEncoder(
            in_channels, hidden_channels, encoder_layers, dropout
        )
        self.scorer = EdgeScorer(hidden_channels, dropout, use_sensitive_feature)
        self.encoder_fanouts = tuple(encoder_fanouts)
        self.sampler = sampler
        self.neighbor_backend = neighbor_backend
        self.degree_prior_coef = float(degree_prior_coef)
        self._prior_cache: Tensor | None = None

    def reset_parameters(self) -> None:
        self.encoder.reset_parameters()
        self.scorer.reset_parameters()
        self._prior_cache = None

    def edge_logits(
        self,
        x: Tensor,
        csr: CSRGraph,
        undirected_edges: Tensor,
        sensitive: Tensor | None,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        sampled = multi_hop_fanout_sample(
            csr, self.encoder_fanouts, generator=generator,
            backend=self.neighbor_backend,
        )
        h = self.encoder(x, sampled)
        return self.scorer(h, undirected_edges, sensitive)

    def forward(
        self,
        x: Tensor,
        csr: CSRGraph,
        undirected_edges: Tensor,
        inverse: Tensor,
        sensitive: Tensor | None,
        *,
        target_ratio: float,
        temperature: float,
        generator: torch.Generator | None = None,
    ) -> SparseSample:
        logits = self.edge_logits(
            x, csr, undirected_edges, sensitive, generator=generator
        )
        probabilities = torch.sigmoid(logits)
        num_candidates = int(undirected_edges.size(1))
        k = max(1, int(round(float(target_ratio) * num_candidates)))

        if self.sampler == "multinomial-st":
            prior = None
            if self.degree_prior_coef > 0.0:
                if self._prior_cache is None or self._prior_cache.numel() != num_candidates:
                    self._prior_cache = degree_prior(undirected_edges, int(x.size(0)))
                prior = self._prior_cache.to(probabilities.device)
            mask, weights = multinomial_st_weights(
                probabilities, k, prior=prior,
                prior_coef=self.degree_prior_coef, generator=generator,
            )
        else:
            mask, weights = gumbel_topk_weights(
                logits, k, temperature=temperature, generator=generator
            )

        # Broadcast the undirected decision to both stored directions.
        directed_mask = mask[inverse]
        directed_weight = weights[inverse]
        source, target = csr.edge_index[0], csr.edge_index[1]
        kept = torch.stack((source[directed_mask], target[directed_mask]), dim=0)
        return SparseSample(
            edge_index=kept,
            edge_weight=directed_weight[directed_mask],
            undirected_edges=undirected_edges,
            probabilities=probabilities,
            retained_mask=mask,
            num_retained=int(mask.sum()),
            num_candidates=num_candidates,
        )


# ---------------------------------------------------------------------------
# Sparsifier regularizers.
# ---------------------------------------------------------------------------


def ratio_penalty(probabilities: Tensor, target_ratio: float) -> Tensor:
    """Keep the mean retention probability near the requested ratio."""

    return (probabilities.mean() - float(target_ratio)).abs()


def homophily_penalty(
    probabilities: Tensor,
    undirected_edges: Tensor,
    y: Tensor,
    train_mask: Tensor,
) -> Tensor:
    """SGS-GNN's assortativity regularizer, restricted to train-train edges."""

    source, target = undirected_edges[0], undirected_edges[1]
    usable = train_mask[source] & train_mask[target] & (y[source] >= 0) & (y[target] >= 0)
    if not bool(usable.any()):
        return probabilities.sum() * 0.0
    same_class = (y[source] == y[target]).float()
    return F.binary_cross_entropy(
        probabilities[usable].clamp(1e-6, 1 - 1e-6), same_class[usable]
    )


def consistency_penalty(
    probabilities: Tensor,
    undirected_edges: Tensor,
    embeddings: Tensor,
) -> Tensor:
    """SGS-GNN's consistency loss: align edge probability with endpoint similarity."""

    source, target = undirected_edges[0], undirected_edges[1]
    similarity = F.cosine_similarity(embeddings[source], embeddings[target], dim=-1)
    return F.mse_loss(probabilities, similarity.clamp(0.0, 1.0).detach())


def group_balance_penalty(
    probabilities: Tensor,
    undirected_edges: Tensor,
    sensitive: Tensor,
    num_nodes: int,
    *,
    target: str = "prior",
) -> Tensor:
    """Group-balanced neighborhood regularizer -- SparFair's new fairness term.

    For each node, the retained cross-group edge mass

        r_v = sum_u e(u,v) * 1[S_u != S_v] / sum_u e(u,v)

    is pushed toward a target: either the graph-level cross-group prior (keep the
    original mixing rate, so sparsification does not resegregate neighborhoods)
    or ``0.5`` (actively balance them).  Differentiable in ``e`` and computed with
    two scatters, so it costs one extra pass over the edge list.
    """

    source, target_node = undirected_edges[0], undirected_edges[1]
    groups = sensitive.to(probabilities.device)
    known = (groups[source] >= 0) & (groups[target_node] >= 0)
    if not bool(known.any()):
        return probabilities.sum() * 0.0

    cross = (groups[source] != groups[target_node]).float() * known.float()
    mass = probabilities * known.float()
    cross_mass = probabilities * cross

    # Accumulate on both endpoints: an undirected edge belongs to both nodes.
    endpoints = torch.cat([source, target_node])
    total = scatter(
        torch.cat([mass, mass]), endpoints, dim=0, dim_size=num_nodes, reduce="sum"
    )
    crossing = scatter(
        torch.cat([cross_mass, cross_mass]), endpoints, dim=0,
        dim_size=num_nodes, reduce="sum",
    )
    active = total > 1e-8
    if not bool(active.any()):
        return probabilities.sum() * 0.0
    ratio = crossing[active] / total[active]

    if target == "half":
        goal = torch.full_like(ratio, 0.5)
    else:
        # Graph-level cross-group rate on the original (unweighted) edge set.
        goal = torch.full_like(ratio, float(cross.sum() / known.sum().clamp(min=1)))
    return ((ratio - goal) ** 2).mean()
