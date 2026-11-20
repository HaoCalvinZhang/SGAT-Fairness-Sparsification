"""Verbatim tunedGNN model definitions. See UPSTREAM.md; do not edit.

``data_utils.py`` from the same upstream file lives at
``sparfair/data/tunedgnn_splits.py`` -- it is a data utility, and keeping it out
of this package avoids a ``data -> models -> core -> data`` import cycle.
"""

from .medium_model import MPNNs

__all__ = ["MPNNs"]
