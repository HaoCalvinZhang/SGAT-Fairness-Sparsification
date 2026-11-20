#!/usr/bin/env python3
"""Entry point for SparFair.

This script delegates to the CLI module.
The codebase is organized using a layered architecture:
  - sparfair/config/: Configuration parsing, paths, vendored tunedGNN presets
  - sparfair/core/: Training loops and result serialization
  - sparfair/data/: Dataset loading, FB100, protected-attribute resolution
  - sparfair/models/: tunedGNN backbone, weighted convs, supervised sparsifier
  - sparfair/fairness/: Metrics, differentiable surrogates, diagnostics
  - sparfair/graph.py: Native CSR fanout sampling (no pyg-lib required)
  - scripts/: High-level workflows
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sparfair.cli import main

if __name__ == "__main__":
    main()
