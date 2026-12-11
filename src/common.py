"""Shared differentiable sparse operators. All tensors stay on their input device."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class _Messages(torch.autograd.Function):
    """Undirected weighted SpMM, streaming each edge block again in backward."""

    @staticmethod
    def forward(ctx, x, edges, weights, chunk):
        out = torch.zeros_like(x)
        for i in range(0, weights.numel(), chunk):
            u, v = edges[:, i : i + chunk]
            w = weights[i : i + chunk, None]
            out.index_add_(0, u, x[v] * w)
            out.index_add_(0, v, x[u] * w)
        ctx.save_for_backward(x, edges, weights)
        ctx.chunk = chunk
        return out

    @staticmethod
    def backward(ctx, grad):
        x, edges, weights = ctx.saved_tensors
        dx = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weights) if ctx.needs_input_grad[2] else None
        for i in range(0, weights.numel(), ctx.chunk):
            sl = slice(i, i + ctx.chunk)
            u, v = edges[:, sl]
            if dx is not None:
                dx.index_add_(0, v, grad[u] * weights[sl, None])
                dx.index_add_(0, u, grad[v] * weights[sl, None])
            if dw is not None:
                dw[sl] = (grad[u] * x[v]).sum(1) + (grad[v] * x[u]).sum(1)
        return dx, None, dw, None


def propagate(x, edges, weights, chunk_size):
    """Symmetrically normalized convolution with one unit self-loop per node."""
    u, v = edges
    degree = x.new_ones(x.shape[0]).index_add_(0, u, weights).index_add_(0, v, weights)
    scale = degree.rsqrt().unsqueeze(1)
    return scale * (x * scale + _Messages.apply(x * scale, edges, weights, chunk_size))


class EdgeScorer(nn.Module):
    """Encode the original graph; score each canonical edge symmetrically."""

    def __init__(self, in_dim, hidden):
        super().__init__()
        self.enc1 = nn.Linear(in_dim, hidden)
        self.enc2 = nn.Linear(hidden, hidden)
        self.edge = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def block(self, h, edges):
        a, b = h[edges[0]], h[edges[1]]
        return self.edge(torch.cat(((a - b).abs(), a * b), dim=1)).flatten()

    def forward(self, x, edges, chunk_size):
        unit = x.new_ones(edges.shape[1])
        h = propagate(self.enc1(x), edges, unit, chunk_size).relu()
        h = propagate(self.enc2(h), edges, unit, chunk_size)
        if not edges.numel():
            return h[:0, 0]
        pieces = []
        for block in edges.split(chunk_size, dim=1):
            if torch.is_grad_enabled() and edges.shape[1] > chunk_size:
                scores = checkpoint(self.block, h, block, use_reentrant=False)
            else:
                scores = self.block(h, block)
            pieces.append(scores)
        return torch.cat(pieces)


def retention(mask, edges, group, n):
    """Mean fraction of original neighbors per eligible vertex, by observed group."""
    u, v = edges
    degree = torch.bincount(u, minlength=n) + torch.bincount(v, minlength=n)
    kept = mask.new_zeros(n).index_add_(0, u, mask).index_add_(0, v, mask)
    rates, support, lost_all = {}, {}, {}
    for gid in torch.unique(group[group >= 0]).tolist():
        valid = (group == gid) & (degree > 0)
        denom = int(valid.sum())
        key = str(gid)
        support[key] = denom
        rates[key] = (kept[valid] / degree[valid]).mean() if denom else None
        lost_all[key] = (kept[valid] == 0).to(mask.dtype).mean() if denom else None
    usable = [v for v in rates.values() if v is not None]
    gap = None
    if len(usable) >= 2 and len(usable) == len(rates):
        values = torch.stack(usable)
        gap = values.max() - values.min()
    return dict(
        gap=gap,
        rates=rates,
        support=support,
        lost_all=lost_all,
        original_isolates=(degree == 0).sum(),
        new_isolates=((degree > 0) & (kept == 0)).sum(),
        kept_rate=mask.mean() if mask.numel() else None,
    )
