"""Sampling primitives, training loops, and result serialization."""

from ..graph import (
    CSRGraph,
    build_csr,
    canonical_undirected,
    csr_fanout_mask,
    csr_fanout_sample,
    multi_hop_fanout_sample,
)
from .results import EpochRecord, RunRecord, RunSummary, save_summary
from .training import (
    Trainer,
    load_or_build_if_pairs,
    resolve_device,
    set_seed,
    train,
    with_tunedgnn_self_loops,
)

__all__ = [
    "CSRGraph",
    "EpochRecord",
    "RunRecord",
    "RunSummary",
    "Trainer",
    "build_csr",
    "canonical_undirected",
    "csr_fanout_mask",
    "csr_fanout_sample",
    "load_or_build_if_pairs",
    "multi_hop_fanout_sample",
    "resolve_device",
    "save_summary",
    "set_seed",
    "train",
    "with_tunedgnn_self_loops",
]
