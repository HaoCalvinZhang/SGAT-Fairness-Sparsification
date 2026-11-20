"""Native per-node neighbor fanout sampling.

``NeighborLoader`` needs ``pyg-lib`` or ``torch-sparse``, neither of which is
installed on the login node, and it also pays a Python-side batching cost we do
not need: the sparsifier wants a fanout-limited edge set over *all* nodes at
once, not per-seed subgraphs.

``csr_fanout_sample`` builds that in pure torch.  Sorting by destination and the
resulting ``rowptr`` are computed once per graph and cached, so each epoch costs
one ``rand`` plus one segmented ``argsort``.  Runs on GPU unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CSRGraph:
    """Destination-sorted edge list plus its row pointer.

    ``order[i]`` is the position of CSR edge ``i`` in the original ``edge_index``,
    so sampled edges can always be mapped back to their original ids.
    """

    edge_index: torch.Tensor  # [2, E], sorted by destination
    order: torch.Tensor  # [E] original edge id of each CSR slot
    rowptr: torch.Tensor  # [num_nodes + 1]
    num_nodes: int

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.size(1))

    @property
    def degrees(self) -> torch.Tensor:
        return self.rowptr[1:] - self.rowptr[:-1]

    def to(self, device: torch.device) -> "CSRGraph":
        return CSRGraph(
            edge_index=self.edge_index.to(device),
            order=self.order.to(device),
            rowptr=self.rowptr.to(device),
            num_nodes=self.num_nodes,
        )


def build_csr(edge_index: torch.Tensor, num_nodes: int) -> CSRGraph:
    """Sort ``edge_index`` by destination and build the row pointer."""

    edge_index = torch.as_tensor(edge_index, dtype=torch.long)
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, E]")
    num_nodes = int(num_nodes)
    destination = edge_index[1]
    order = torch.argsort(destination, stable=True)
    sorted_edges = edge_index[:, order]
    counts = torch.bincount(destination, minlength=num_nodes)
    rowptr = torch.zeros(num_nodes + 1, dtype=torch.long, device=edge_index.device)
    rowptr[1:] = torch.cumsum(counts, dim=0)
    return CSRGraph(
        edge_index=sorted_edges, order=order, rowptr=rowptr, num_nodes=num_nodes
    )


def _segment_rank(
    destination: torch.Tensor,
    rowptr: torch.Tensor,
    keys: torch.Tensor,
) -> torch.Tensor:
    """Rank of each edge within its destination segment, ordered by ``keys``.

    Sorting by key and then stable-sorting by destination groups the edges by
    destination with keys ascending inside each group.  Because the CSR segments
    are contiguous and in increasing node order, each group starts at
    ``rowptr[node]``, so the rank is just the offset from that start.
    """

    by_key = torch.argsort(keys, stable=True)
    grouped = by_key[torch.argsort(destination[by_key], stable=True)]
    positions = torch.arange(grouped.numel(), device=grouped.device)
    ranks = torch.empty_like(positions)
    ranks[grouped] = positions - rowptr[destination[grouped]]
    return ranks


def csr_fanout_mask(
    csr: CSRGraph,
    fanout: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Boolean mask over ``csr.edge_index`` keeping <= ``fanout`` edges per node.

    ``fanout <= 0`` or ``-1`` keeps everything.  Nodes with degree below the
    fanout keep all of their edges.
    """

    num_edges = csr.num_edges
    if fanout is None or int(fanout) < 0 or num_edges == 0:
        return torch.ones(num_edges, dtype=torch.bool, device=csr.edge_index.device)
    fanout = int(fanout)
    if fanout == 0:
        return torch.zeros(num_edges, dtype=torch.bool, device=csr.edge_index.device)

    degrees = csr.degrees
    if int(degrees.max()) <= fanout:
        return torch.ones(num_edges, dtype=torch.bool, device=csr.edge_index.device)

    keys = torch.rand(num_edges, device=csr.edge_index.device, generator=generator)
    ranks = _segment_rank(csr.edge_index[1], csr.rowptr, keys)
    return ranks < fanout


def csr_fanout_sample(
    edge_index: torch.Tensor,
    num_nodes: int,
    fanout: int,
    *,
    csr: CSRGraph | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return an edge_index keeping at most ``fanout`` in-edges per node."""

    csr = csr if csr is not None else build_csr(edge_index, num_nodes)
    mask = csr_fanout_mask(csr, fanout, generator=generator)
    return csr.edge_index[:, mask]


def pyg_backend_available() -> bool:
    """Whether PyG's own neighbor sampler can run here.

    ``NeighborLoader`` needs ``pyg-lib`` or ``torch-sparse``; on nodes without
    them the import raises, so the native sampler is the only option.
    """

    try:  # pragma: no cover - depends on the installed extensions
        import torch_geometric.typing as pyg_typing

        return bool(
            getattr(pyg_typing, "WITH_PYG_LIB", False)
            or getattr(pyg_typing, "WITH_TORCH_SPARSE", False)
        )
    except ImportError:  # pragma: no cover
        return False


def pyg_fanout_sample(
    edge_index: torch.Tensor,
    num_nodes: int,
    fanouts: tuple[int, ...],
) -> torch.Tensor:
    """Fanout sample via PyG's ``NeighborLoader``, for cross-checking.

    Semantically equivalent to :func:`csr_fanout_sample` over all seed nodes but
    routed through the upstream sampler.  Slower (Python-side batching) and
    requires ``pyg-lib``/``torch-sparse``; the native path is the default.
    """

    if not pyg_backend_available():
        raise RuntimeError(
            "--neighbor-backend pyg requires pyg-lib or torch-sparse; "
            "the default 'native' backend has no such dependency"
        )
    from torch_geometric.data import Data
    from torch_geometric.loader import NeighborLoader

    num_nodes = int(num_nodes)
    data = Data(edge_index=edge_index.cpu(), num_nodes=num_nodes)
    loader = NeighborLoader(
        data,
        num_neighbors=list(fanouts),
        batch_size=num_nodes,
        input_nodes=torch.arange(num_nodes),
        shuffle=False,
    )
    batch = next(iter(loader))
    # Map the batch-local edge list back to global node ids.
    return batch.n_id[batch.edge_index].to(edge_index.device)


def multi_hop_fanout_sample(
    csr: CSRGraph,
    fanouts: tuple[int, ...],
    *,
    generator: torch.Generator | None = None,
    backend: str = "native",
) -> list[torch.Tensor]:
    """One fanout-limited edge set per encoder layer.

    Drawing an independent sample per layer is what makes the encoder a
    GraphSAGE-style multi-hop neighbor sample rather than repeated aggregation
    over one fixed subsample.
    """

    if backend == "pyg":
        return [
            pyg_fanout_sample(csr.edge_index, csr.num_nodes, (fanout,))
            for fanout in fanouts
        ]
    return [
        csr.edge_index[:, csr_fanout_mask(csr, fanout, generator=generator)]
        for fanout in fanouts
    ]


def canonical_undirected(
    edge_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a symmetric edge list into unique undirected edges plus a back-map.

    Returns ``(unique_edges, inverse)`` where ``unique_edges`` has shape ``[2, U]``
    with ``row <= col``, and ``inverse[i]`` is the undirected edge id of directed
    edge ``i``.  Scoring each undirected edge once and broadcasting through
    ``inverse`` is what keeps the sampled subgraph symmetric.
    """

    edge_index = torch.as_tensor(edge_index, dtype=torch.long)
    low = torch.minimum(edge_index[0], edge_index[1])
    high = torch.maximum(edge_index[0], edge_index[1])
    pairs = torch.stack((low, high), dim=0)
    unique, inverse = torch.unique(pairs, dim=1, return_inverse=True)
    return unique, inverse
