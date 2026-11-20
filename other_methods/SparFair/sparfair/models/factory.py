"""Model construction.

``full``/``fair`` runs use the **verbatim** tunedGNN ``MPNNs`` so the baseline is
measured against unmodified reference code.  Sparsifier runs use
``MPNNsWeighted``, which is the same architecture with ``edge_weight`` threaded
through and is asserted equivalent at unit weights in the test suite.
"""

from __future__ import annotations

import torch

from .tunedgnn import MPNNs
from .weighted import MPNNsWeighted


def create_model(
    *,
    model: str,
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
    dropout: float,
    heads: int = 1,
    residual: bool = False,
    pre_layer_norm: bool = False,
    pre_linear: bool = False,
    layer_norm: bool = False,
    batch_norm: bool = False,
    jumping_knowledge: bool = False,
    weighted: bool = False,
) -> torch.nn.Module:
    """Instantiate the tunedGNN medium architecture."""

    model = str(model).lower()
    if model not in {"gcn", "sage", "gat"}:
        raise ValueError("model must be one of: gcn, sage, gat")
    if int(num_layers) < 1:
        raise ValueError("num_layers must be at least one")
    if not 0.0 <= float(dropout) <= 1.0:
        raise ValueError("dropout must be in [0, 1]")

    factory = MPNNsWeighted if weighted else MPNNs
    return factory(
        in_channels,
        hidden_channels,
        out_channels,
        local_layers=num_layers,
        dropout=dropout,
        heads=heads,
        pre_ln=pre_layer_norm,
        pre_linear=pre_linear,
        res=residual,
        ln=layer_norm,
        bn=batch_norm,
        jk=jumping_knowledge,
        gnn=model,
    )
