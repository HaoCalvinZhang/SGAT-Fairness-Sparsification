# Running the study

Everything below assumes a GPU node. The design rationale is in
[../Context.md](../Context.md); this file is the operational plan.

## Step 0 — the accuracy contract

Nothing downstream is trustworthy until this matches.

```bash
python -m sparfair.cli.cli run --dataset cora --model gcn --method full \
    --epochs 500 --runs 5
```

**Target: 85.10 ± 0.57** — the `GCN*` row for Cora in Table 2 of *Classic GNNs are
Strong Baselines*, i.e. the tunedGNN authors' own implementation.

Do **not** target 81.60: that is the `GCN` row in the same table, the
previously-published un-tuned baseline the paper beats by +3.50. (EDSparse's
`results_3seed/accuracy.csv` records 81.60 for "TunedGNN", which is that un-tuned
figure.)

The preset resolves to the paper's Table 8 Cora config automatically — no ResNet,
no normalization, dropout 0.7, 3 layers, hidden 512, lr 1e-3, 500 epochs, seed
123, 5 runs — with the `rand_split_class` protocol (20 per class / 500 valid /
1000 test) and best-validation model selection.

### Verified

Cora GCN, 500 epochs x 5 runs, identical hyperparameters and split protocol:

| Source | Test accuracy |
|---|---|
| **SparFair** `--method full` | **84.64 +/- 0.56** |
| **Original tunedGNN code**, `Final Test` | **84.36 +/- 1.04** |
| Paper Table 2, `GCN*` | 85.10 +/- 0.57 |
| Original tunedGNN code, `Highest Test` | 85.32 +/- 0.38 |
| Paper Table 2, `GCN` (un-tuned baseline) | 81.60 +/- 0.40 |

SparFair is **0.28 points from the original implementation** under the same
protocol -- far inside the +/- 1.04 spread. That is the reproduction check that
matters, because both numbers were produced on this machine from the same splits.

Two things worth knowing about the reference numbers:

* `Final Test` is the documented protocol (Appendix A.2: test accuracy at the
  epoch with the best validation score). `Highest Test` is the maximum test
  accuracy over all epochs, which peeks at the test set -- do not compare against
  it. The paper's 85.10 sits between the two.
* The chosen epoch is consistently early (30-44 of 500); the model reaches its
  best validation score quickly and then overfits slightly. A short run is *not*
  a valid shortcut though -- it lands near 81 and looks deceptively like the
  un-tuned baseline.

Reproduce the reference yourself:

```bash
cd /rcfs/scratch/dass304/SparFair/tunedgnn_reference   # copy of medium_graph
python main.py --gnn gcn --dataset cora --lr 0.001 --local_layers 3 \
    --hidden_channels 512 --weight_decay 5e-4 --dropout 0.7 --rand_split_class \
    --valid_num 500 --test_num 1000 --seed 123 --runs 5 \
    --data_dir /rcfs/scratch/dass304/EDSparse/data
```

If it does not match, check in this order:

1. the split — `info --dataset cora` must report `140 / 500 / 1000`;
2. the preset — `--preset-profile original` is the default and matches Table 8;
3. self-loop handling — tunedGNN removes existing self-loops then adds exactly
   one per node (`with_tunedgnn_self_loops`, covered by a unit test).

Then the FB100 sanity check against the published LINKX reference
(MLP ≈ 73, GCN ≈ 82, GAT ≈ 81, LINKX ≈ 85):

```bash
python -m sparfair.cli.cli run --dataset fb100-penn94 --model gcn \
    --method full --fb100-task linkx --epochs 500 --runs 5
```

A GCN near 50% means the `y >= 0` mask was lost — about a fifth of Penn94 has no
gender recorded.

## Step 1 — the four-way comparison

```bash
# Print first, inspect, then execute.
python scripts/run_experiment.py --datasets fb100-penn94
python scripts/run_experiment.py --datasets fb100-penn94 --execute --leakage
```

49 runs per dataset/model: 1 baseline, 6 `fair` (five single terms + all),
6 `sparse` (one per ratio), 36 `sparse-fair` (6 ratios × 6 term sets).

Ratios sweep `0.1, 0.3, 0.5, 0.7, 0.9, 1.0`. **Do not drop the 1.0 point** — it
is the ablation that separates "sparsification helped" from "the learned edge
weights helped", since at 1.0 no edge is removed and only the weights act.

## Step 2 — the benchmark sweep

```bash
python scripts/run_experiment.py --datasets benchmark --execute --continue-on-error
```

These 19 datasets have no demographic attribute, so their demographic block
reports `-` and the fairness story rests on the **structural** block (degree
groups) plus individual fairness.

The large ones need `ogb` installed and `--train-mode partition`:

```bash
python -m sparfair.cli.cli run --dataset pokec --method sparse-fair \
    --fair-terms all --train-mode partition --batch-size 550000 --target-ratio 0.5
python -m sparfair.cli.cli run --dataset ogbn-products --method sparse-fair \
    --fair-terms all --train-mode partition --partition-parts 10 --target-ratio 0.5
```

`ogbn-proteins` is multi-label; use neighbor-sampled minibatches and ROC-AUC:

```bash
python -m sparfair.cli.cli run --dataset ogbn-proteins --method sparse-fair \
    --fair-terms all --train-mode neighbor --neighbor-fanouts 32,32,32 \
    --batch-size 8662 --metric rocauc --target-ratio 0.5
```

The loss becomes masked per-task BCE and every fairness term switches to its
per-task binary form automatically.

Loaded and verified on CPU: cora, citeseer, pubmed, amazon-computer, wikics,
squirrel, chameleon, roman-empire, amazon-ratings, minesweeper, questions.
The remainder (coauthor-*, reddit, ogbn-*, pokec) need `ogb` and/or more memory
than the login node has.

## Step 3 — compile

```bash
python scripts/compile_results.py
```

Writes to `RESULTS_ROOT/_compiled/`:

| file | contents |
|---|---|
| `all_results.csv` | every run, every metric, plus the R1 columns |
| `results.md` | the scannable table |
| `matched_accuracy.csv` | fairness interpolated to the baseline's accuracy |

## Reading the results honestly

The failure mode to guard against is that **fairness improves because accuracy
got worse** (FS-GNN documents this). Four columns exist for that:

- **`degenerate_any`** — the gap collapsed to the trivial-predictor floor *and*
  accuracy fell below baseline. Treat any flagged row as a non-result.
- **`dominates_full`** — accuracy ≥ baseline *and* gap ≤ baseline. This is the
  claim worth making, because it cannot be explained by degradation.
- **`gap_at_baseline_acc`** (in `matched_accuracy.csv`) — fairness at the
  accuracy the baseline reached. Reported only when the ratio sweep brackets that
  accuracy; a blank means the sweep did not cover it, and extrapolating would
  invent the number.
- **`fair_efficiency`** — gap reduction per unit accuracy lost; `inf` when no
  accuracy was lost.

For the paper, lead with dominance and matched-accuracy fairness. A raw
"we reduced ΔDP from X to Y" line without the accuracy beside it will be
challenged, correctly.

## Weighting the five terms

- Single-term rows use `fixed` (λ = 1). Reproducible, no tuning.
- The all-terms row uses `lagrangian` by default: fairness becomes a constraint
  `L_i ≤ ε_i` with `ε` set by `--constraint-targets`, and the multipliers adapt.
  This states the goal the way it is actually meant — maximize accuracy subject
  to holding fairness — rather than guessing a trade-off scalar.
- `uncertainty` (Kendall et al. homoscedastic weighting) is the alternative if a
  reviewer objects to hand-set `ε`.

```bash
# Tighten the constraint if the multipliers saturate.
--fair-weighting lagrangian --constraint-targets 0.005 --constraint-lr 0.05
```

## Sparsifier knobs that matter

| Flag | Default | Note |
|---|---|---|
| `--target-ratio` | 0.5 | fraction of undirected edges retained |
| `--balance-coef` | 0.0 | the new group-balance regularizer; **set it** (0.5 is a reasonable start) for `sparse-fair` |
| `--balance-target` | `prior` | `prior` preserves the graph's cross-group mixing rate; `half` actively balances |
| `--encoder-fanouts` | `10` | per-layer neighbor cap in the edge encoder; raise for dense graphs |
| `--sampler` | `gumbel-topk` | `multinomial-st` reproduces SGS-GNN's sampler for parity |
| `--degree-prior-coef` | 0.0 | set 0.3 to mix in SGS-GNN's degree prior |
| `--ratio-coef` | 0.0 | soft penalty keeping mean(e) near the ratio |

## Cost

Measured on a **CPU** login node, so GPU numbers will be well under these:

| dataset | nodes | edges | method | per epoch |
|---|---|---|---|---|
| cora | 2,708 | 10,556 | full | ~0.5 s |
| fb100-reed98 | 962 | 37,624 | sparse-fair, all terms | ~0.5 s |
| fb100-penn94 | 41,554 | 2,724,458 | sparse-fair, all terms | ~21 s |

The individual-fairness pair set is built once per dataset and cached to
`ARTIFACTS_ROOT/<dataset>/ifpairs_k<k>.pt`; the first run on a new dataset pays
that cost and later runs do not.

## Hyperparameter selection (R6)

Penn94 ships five fixed 50/25/25 splits. Selecting hyperparameters on them and
then reporting on them is a real hazard. Tune with a disjoint seed set
(`--seed`), and report on the default splits. `summary.json` records the full
config for every run, so the tuning trail stays auditable.
