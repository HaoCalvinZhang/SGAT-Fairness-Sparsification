# SparFair

Fairness-aware supervised graph sparsification for GNN node classification.

**Read [Context.md](Context.md) first** — it is the standing design record: why the
project exists, where it sits relative to prior work, what the novelty claims are,
and how each known failure mode is instrumented.

## Quick start

```bash
# One baseline run (the accuracy contract).
python -m sparfair.cli.cli run --dataset cora --model gcn --method full

# Fairness terms in the loss, full graph.
python -m sparfair.cli.cli run --dataset cora --model gcn \
    --method fair --fair-terms dp

# The proposed method: supervised sparsifier + all fairness terms.
python -m sparfair.cli.cli run --dataset fb100-penn94 --model gcn \
    --method sparse-fair --fair-terms all --fair-weighting lagrangian \
    --target-ratio 0.5 --balance-coef 0.5

# Inspect a dataset and its protected attribute without training.
python -m sparfair.cli.cli info --dataset fb100-penn94

# Every dataset name SparFair accepts (19 benchmarks + 101 FB100 schools).
python -m sparfair.cli.cli datasets
```

## The four methods

| `--method` | Graph | Loss | Role |
|---|---|---|---|
| `full` | original | cross-entropy | tunedGNN baseline; the accuracy contract (cora GCN = 85.10 ± 0.57) |
| `fair` | original | CE + fairness terms | isolates the fairness objective |
| `sparse` | learned subgraph | cross-entropy | isolates the sparsifier |
| `sparse-fair` | learned subgraph | CE + fairness terms | the proposal |

`--train-mode` is `full` (default), `partition` (random induced node partitions,
tunedGNN's scheme for Pokec/Products), or `neighbor` (multi-hop neighbor batches,
its scheme for Proteins). The sparsifier scores each minibatch's own edges, so no
step materializes the full edge list. Multi-label targets are supported.

`--fair-terms` takes `none`, `all`, or any comma-separated subset of
`dp,eo,eodds,if,degree`. Running each term alone and then all together is what
produces the ablation rows in the compiled table.

At `--target-ratio 1.0` the sparsifier keeps every edge but still applies its
learned straight-through weights, so it degrades into a learned edge reweighting
rather than a no-op.

## Experiment matrix

```bash
# Print the full sweep (49 runs for one dataset/model).
python scripts/run_experiment.py --datasets cora

# Run the FB100 study on a GPU.
python scripts/run_experiment.py --datasets fb100 --execute

# The nineteen EDSparse benchmark datasets.
python scripts/run_experiment.py --datasets benchmark --execute

# Compile everything into one table, with the R1 degradation instruments.
python scripts/compile_results.py
```

`compile_results.py` writes `all_results.csv`, `results.md`, and
`matched_accuracy.csv` under `RESULTS_ROOT/_compiled/`, and flags any run whose
fairness "gain" is explained by degraded predictions.

## Data

- **19 benchmark datasets** are read from EDSparse's existing cache at
  `/rcfs/scratch/dass304/EDSparse/data` (read-only; SparFair never writes there
  except to `fb100/`).
- **FB100** is 101 universities from the Internet Archive:
  ```bash
  python scripts/download_fb100.py
  ```
  Downloads to `<data-root>/fb100/`, extracts to `fb100/raw/`, writes
  `manifest.json`. Idempotent. Addressed as `fb100-<school>`, e.g.
  `fb100-penn94`, so there is no collision with the five LINKX graphs already in
  `data/facebook100/`.

Three FB100 task framings via `--fb100-task`:

| value | Y | S |
|---|---|---|
| `fair-year` (default) | class year, binned | gender |
| `fair-status` | student/faculty status | gender |
| `linkx` | gender | status |

In all three, both the label and the sensitive column are dropped from `x`.
`linkx` exists to check GCN ≈ 82% on Penn94 against the published reference.

## Outputs

Everything SparFair produces lives under `/rcfs/scratch/dass304/SparFair`:

```
results/<dataset>/<method>__<model>__fair-<terms>__r<ratio>/
    summary.json      full record: per-epoch history, per-run metrics, config
    results.csv       one flat row
artifacts/            individual-fairness pair caches, split caches
checkpoints/ logs/ tmp/
```

## Tests

```bash
python -m pytest tests/ -q
```

The suite is the correctness argument, not a smoke screen. It asserts that:

- each differentiable surrogate converges to the hard metric it claims to
  optimize as predictions sharpen;
- `WeightedSAGEConv` / `WeightedGATConv` / `MPNNsWeighted` reduce exactly to the
  PyG and tunedGNN originals at unit edge weights;
- the Gumbel top-k sampler retains exactly `k` edges, keeps the subgraph
  symmetric, and passes gradient to both the encoder and the scorer;
- `y == -1` and `S == -1` are excluded from the loss and the metrics
  respectively (the standard FB100 trap);
- `--fb100-task linkx` reproduces PyG's `LINKXDataset` construction on real
  Penn94.

## Layout

```
sparfair/
  config/    paths, vendored tunedGNN presets, dataclasses, argparse
  data/      19-dataset loader, FB100, protected-attribute resolution
  models/    vendored tunedGNN backbone, weighted generalization, sparsifier
  fairness/  hard metrics, differentiable surrogates, R1/R5 diagnostics
  core/      training loops, result serialization
  graph.py   native CSR fanout sampling (no pyg-lib required)
  cli/
scripts/     download_fb100, run_experiment, compile_results
tests/
```

`sparfair/models/tunedgnn/` is a verbatim copy of the upstream reference model;
see `UPSTREAM.md` there. Do not edit it — anything that needs to change lives in
`sparfair/models/weighted.py` with an equivalence test.
