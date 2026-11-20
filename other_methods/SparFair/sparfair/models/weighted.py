"""Edge-weight-aware convolutions and the weighted tunedGNN backbone.

The supervised sparsifier emits a straight-through weight ``w_e in (0, 1]`` per
retained edge, and those weights have to reach the message-passing layers -- at
``--target-ratio 1.0`` they are the *only* thing the sparsifier contributes.
``GCNConv`` already accepts ``edge_weight``; ``SAGEConv`` and ``GATConv`` do not.

Rather than deviate from the tunedGNN reference architecture, the two missing
layers are implemented here as **exact generalizations**: each reuses the parent
class's parameters and reduces to it when every weight equals 1.  See
``tests/test_weighted_convs.py``, which asserts that numerically.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import scatter, softmax


class WeightedSAGEConv(SAGEConv):
    """``SAGEConv`` with mean aggregation generalized to a weighted mean.

    ``mean`` aggregation is ``sum_j x_j / deg(i)``; the weighted form is
    ``sum_j w_ij x_j / sum_j w_ij``.  With ``w = 1`` the denominator is exactly
    ``deg(i)``, so this reduces to the parent implementation.
    """

    def forward(  # type: ignore[override]
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
        size=None,
    ) -> Tensor:
        if edge_weight is None:
            return super().forward(x, edge_index, size=size)
        if self.aggr != "mean":
            raise ValueError(
                f"WeightedSAGEConv only generalizes mean aggregation, got '{self.aggr}'"
            )

        source, target = edge_index[0], edge_index[1]
        num_nodes = int(x.size(0))
        weight = edge_weight.reshape(-1, 1).to(x.dtype)

        features = x
        if self.project and hasattr(self, "lin"):
            features = self.lin(features).relu()

        numerator = scatter(
            features[source] * weight, target, dim=0, dim_size=num_nodes, reduce="sum"
        )
        denominator = scatter(
            weight, target, dim=0, dim_size=num_nodes, reduce="sum"
        ).clamp(min=1e-12)
        out = self.lin_l(numerator / denominator)

        if self.root_weight:
            out = out + self.lin_r(x)
        if self.normalize:
            out = F.normalize(out, p=2.0, dim=-1)
        return out


class WeightedGATConv(GATConv):
    """``GATConv`` whose attention coefficients are scaled by the edge weight.

    Adding ``log(w)`` to the attention logits before the softmax is identical to
    multiplying the normalized coefficients by ``w`` and renormalizing:

        softmax(z + log w)_e = w_e exp(z_e) / sum_f w_f exp(z_f)

    At ``w = 1`` the added term is zero, so this reduces to the parent exactly.
    """

    def forward(  # type: ignore[override]
        self,
        x,
        edge_index,
        edge_attr=None,
        size=None,
        return_attention_weights=None,
        edge_weight: Tensor | None = None,
    ):
        self._edge_log_weight = (
            None
            if edge_weight is None
            else edge_weight.reshape(-1, 1).clamp(min=1e-12).log()
        )
        try:
            return super().forward(
                x,
                edge_index,
                edge_attr=edge_attr,
                size=size,
                return_attention_weights=return_attention_weights,
            )
        finally:
            self._edge_log_weight = None

    def edge_update(  # type: ignore[override]
        self, alpha_j, alpha_i, edge_attr, index, ptr, dim_size
    ) -> Tensor:
        alpha = alpha_j if alpha_i is None else alpha_j + alpha_i
        if index.numel() == 0:
            return alpha
        if edge_attr is not None and self.lin_edge is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.view(-1, 1)
            edge_attr = self.lin_edge(edge_attr)
            edge_attr = edge_attr.view(-1, self.heads, self.out_channels)
            alpha = alpha + (edge_attr * self.att_edge).sum(dim=-1)

        alpha = F.leaky_relu(alpha, self.negative_slope)
        log_weight = getattr(self, "_edge_log_weight", None)
        if log_weight is not None:
            # Broadcast one weight per edge across attention heads.
            alpha = alpha + log_weight.to(alpha.dtype)
        alpha = softmax(alpha, index, ptr, dim_size)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return alpha


def _make_conv(gnn: str, in_channels: int, out_channels: int, heads: int):
    """Build one layer, matching tunedGNN's medium_graph/model.py construction."""

    if gnn == "gat":
        return WeightedGATConv(
            in_channels, out_channels, heads=heads, concat=True,
            add_self_loops=False, bias=False,
        )
    if gnn == "sage":
        return WeightedSAGEConv(in_channels, out_channels)
    return GCNConv(in_channels, out_channels, cached=False, normalize=True)


class MPNNsWeighted(torch.nn.Module):
    """tunedGNN's ``MPNNs`` with ``edge_weight`` threaded through.

    Layer stack, flag semantics, parameter shapes and initialization order are
    identical to ``sparfair/models/tunedgnn/medium_model.py``; only the forward
    signature gains an optional ``edge_weight``.  Passing ``edge_weight=None``
    reproduces the reference model (``tests/test_weighted_convs.py``).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        local_layers: int = 3,
        dropout: float = 0.5,
        heads: int = 1,
        pre_ln: bool = False,
        pre_linear: bool = False,
        res: bool = False,
        ln: bool = False,
        bn: bool = False,
        jk: bool = False,
        gnn: str = "gcn",
    ):
        super().__init__()
        self.dropout = dropout
        self.pre_ln = pre_ln
        self.pre_linear = pre_linear
        self.res = res
        self.ln = ln
        self.bn = bn
        self.jk = jk
        self.gnn = gnn

        self.h_lins = torch.nn.ModuleList()
        self.local_convs = torch.nn.ModuleList()
        self.lins = torch.nn.ModuleList()
        self.lns = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        if self.pre_ln:
            self.pre_lns = torch.nn.ModuleList()

        self.lin_in = torch.nn.Linear(in_channels, hidden_channels)

        if not self.pre_linear:
            self.local_convs.append(_make_conv(gnn, in_channels, hidden_channels, heads))
            self.lins.append(torch.nn.Linear(in_channels, hidden_channels))
            self.lns.append(torch.nn.LayerNorm(hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
            if self.pre_ln:
                self.pre_lns.append(torch.nn.LayerNorm(in_channels))
            local_layers = local_layers - 1

        for _ in range(local_layers):
            self.local_convs.append(_make_conv(gnn, hidden_channels, hidden_channels, heads))
            self.lins.append(torch.nn.Linear(hidden_channels, hidden_channels))
            self.lns.append(torch.nn.LayerNorm(hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
            if self.pre_ln:
                self.pre_lns.append(torch.nn.LayerNorm(hidden_channels))

        self.pred_local = torch.nn.Linear(hidden_channels, out_channels)

    def reset_parameters(self) -> None:
        for local_conv in self.local_convs:
            local_conv.reset_parameters()
        for lin in self.lins:
            lin.reset_parameters()
        for ln in self.lns:
            ln.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        if self.pre_ln:
            for p_ln in self.pre_lns:
                p_ln.reset_parameters()
        self.lin_in.reset_parameters()
        self.pred_local.reset_parameters()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        if self.pre_linear:
            x = self.lin_in(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x_final = 0

        for index, local_conv in enumerate(self.local_convs):
            if edge_weight is None:
                message = local_conv(x, edge_index)
            else:
                message = local_conv(x, edge_index, edge_weight)
            x = message + self.lins[index](x) if self.res else message
            if self.ln:
                x = self.lns[index](x)
            elif self.bn:
                x = self.bns[index](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x_final = x_final + x if self.jk else x

        return self.pred_local(x_final)
