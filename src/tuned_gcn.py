"""Weighted implementation of the tunedGNN medium-graph Cora GCN architecture."""

import torch
from torch import nn
from torch.nn import functional as F

from .common import _Messages


def fixed_operator(x, edges):
    """Symmetric normalized CSR, including one unit self-loop per input vertex."""
    n = x.shape[0]
    u, v = edges
    nodes = torch.arange(n, device=x.device)
    degree = torch.bincount(edges.reshape(-1), minlength=n).to(x.dtype) + 1
    scale = degree.rsqrt()
    w = scale[u] * scale[v]
    indices = torch.stack((torch.cat((u, v, nodes)), torch.cat((v, u, nodes))))
    values = torch.cat((w, w, scale.square()))
    return torch.sparse_coo_tensor(indices, values, (n, n)).coalesce().to_sparse_csr()


class _SymmetricProduct(torch.autograd.Function):
    """Reuse the fixed symmetric operator for gradients with respect to features."""

    @staticmethod
    def forward(ctx, operator, x):
        ctx.save_for_backward(operator)
        return torch.sparse.mm(operator, x)

    @staticmethod
    def backward(ctx, gradient):
        (operator,) = ctx.saved_tensors
        return None, torch.sparse.mm(operator, gradient.contiguous())


class TunedGCN(nn.Module):
    """GCNConv, ReLU and dropout per hidden layer, followed by a linear readout."""

    def __init__(self, features, hidden, classes, dropout, layers):
        super().__init__()
        if hidden < 1 or layers < 1:
            raise ValueError("tuned_gcn requires a positive hidden width and depth")
        self.dropout = dropout
        self.convolutions = nn.ModuleList(
            nn.Linear(features if i == 0 else hidden, hidden, bias=False)
            for i in range(layers)
        )
        # PyG GCNConv uses Glorot-initialized weights and adds bias *after* message passing.
        self.biases = nn.ParameterList(
            nn.Parameter(torch.zeros(hidden)) for _ in range(layers)
        )
        for projection in self.convolutions:
            nn.init.xavier_uniform_(projection.weight)
        self.readout = nn.Linear(hidden, classes)

    def _classify(self, x, aggregate):
        for projection, bias in zip(self.convolutions, self.biases):
            x = (aggregate(projection(x)) + bias).relu()
            x = F.dropout(x, self.dropout, self.training)
        return self.readout(x)

    def forward_fixed(self, x, operator):
        return self._classify(x, lambda h: _SymmetricProduct.apply(operator, h))

    def forward(self, x, edges, weight, chunk_size):
        """Weighted GCN normalization stays differentiable in the learned mask."""
        u, v = edges
        degree = x.new_ones(len(x)).index_add_(0, u, weight).index_add_(0, v, weight)
        scale = degree.rsqrt()
        normalized = weight * scale[u] * scale[v]
        loops = scale.square()[:, None]
        chunk = min(chunk_size, max(1, 2**22 // self.readout.in_features))

        def aggregate(h):
            return loops * h + _Messages.apply(h, edges, normalized, chunk)

        return self._classify(x, aggregate)
