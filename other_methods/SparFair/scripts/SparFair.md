# load

module load python/miniconda25.5.1 && \
source /share/apps/python/miniconda25.5.1/etc/profile.d/conda.sh && \
conda activate py312 && \
cd "/people/dass304/dass304/Support Graph/SparFair" && \
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# SparFair commands by dataset

Every command below trains a GNN and reports accuracy, macro-F1, AUC-ROC,
runtime, and the full fairness suite (DP / EO / EOdds / individual fairness /
degree gap) in one pass. Hyperparameters come from the tunedGNN preset for the
dataset automatically -- do not pass them by hand unless you are ablating.

Small/medium commands use `--target-ratio 0.5`; large-scale commands use
`--target-ratio 0.2` and a minibatch mode. FB100 defaults to the fairness
framing (`Y = class year`, `S = gender`).

The short catalog below is useful for ad-hoc runs. For controlled comparisons
use `scripts/run_experiment.py`, which generates the whole
method x fair-terms x ratio matrix, and `scripts/compile_results.py`, which
aggregates every run into one table with the degradation instruments applied.

Run this setup once in each new shell:

```bash
module load python/miniconda25.5.1
source /share/apps/python/miniconda25.5.1/etc/profile.d/conda.sh
conda activate py312
cd "/people/dass304/dass304/Support Graph/SparFair"
PY="/people/dass304/.conda/envs/py312/bin/python"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
```

## The four methods

Swap `--method` on any command in this file; everything else stays the same.

| `--method` | Graph | Loss | Role |
|---|---|---|---|
| `full` | original | cross-entropy | tunedGNN baseline, the accuracy contract |
| `fair` | original | CE + fairness terms | isolates the fairness objective |
| `sparse` | learned subgraph | cross-entropy | isolates the sparsifier |
| `sparse-fair` | learned subgraph | CE + fairness terms | the proposed method |

`--fair-terms` takes `none`, `all`, or a comma-separated subset of
`dp,eo,eodds,if,degree`. Single-term runs use `--fair-weighting fixed`;
the all-terms run should use `--fair-weighting lagrangian`.

`--method full` and `--method sparse` must not be given `--fair-terms`;
`--method fair` and `--method sparse-fair` require it. The CLI rejects the
invalid combinations rather than silently ignoring a flag.

## Step 0: the accuracy contract

Run this before anything else. Target is **85.10 +/- 0.57** (`GCN*`, Table 2 of
*Classic GNNs are Strong Baselines*). Measured here: SparFair 84.64 +/- 0.56 vs
the original tunedGNN code's `Final Test` 84.36 +/- 1.04. Do **not** target
81.60 -- that is the un-tuned `GCN` row in the same table, and it is also the
figure `EDSparse/results_3seed/accuracy.csv` records.

contract: `"$PY" -u -E -s main.py run --dataset cora --model gcn --method full --epochs 500 --runs 5`

linkx-parity: `"$PY" -u -E -s main.py run --dataset fb100-penn94 --model gcn --method full --fb100-task linkx --epochs 500 --runs 5`

The LINKX check should land near GCN ~82 on Penn94. A GCN near 50% means the
`y >= 0` mask was lost -- about a fifth of Penn94 has no gender recorded.

## Proposed method: small/medium homophilic datasets

cora: `"$PY" -u -E -s main.py run --dataset cora --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
citeseer: `"$PY" -u -E -s main.py run --dataset citeseer --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
pubmed: `"$PY" -u -E -s main.py run --dataset pubmed --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
amazon-computer: `"$PY" -u -E -s main.py run --dataset amazon-computer --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
amazon-photo: `"$PY" -u -E -s main.py run --dataset amazon-photo --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
coauthor-cs: `"$PY" -u -E -s main.py run --dataset coauthor-cs --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
coauthor-physics: `"$PY" -u -E -s main.py run --dataset coauthor-physics --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
wikics: `"$PY" -u -E -s main.py run --dataset wikics --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`

## Proposed method: small/medium heterophilic datasets

squirrel: `"$PY" -u -E -s main.py run --dataset squirrel --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
chameleon: `"$PY" -u -E -s main.py run --dataset chameleon --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
roman-empire: `"$PY" -u -E -s main.py run --dataset roman-empire --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
amazon-ratings: `"$PY" -u -E -s main.py run --dataset amazon-ratings --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
minesweeper: `"$PY" -u -E -s main.py run --dataset minesweeper --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`
questions: `"$PY" -u -E -s main.py run --dataset questions --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5`

## Proposed method: FB100 social networks

These are the only datasets with a real protected attribute, so the demographic
fairness block is populated here and reported as `-` everywhere else.

fb100-penn94: `"$PY" -u -E -s main.py run --dataset fb100-penn94 --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5 --leakage-diagnostic`
fb100-cornell5: `"$PY" -u -E -s main.py run --dataset fb100-cornell5 --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5 --leakage-diagnostic`
fb100-johnshopkins55: `"$PY" -u -E -s main.py run --dataset fb100-johnshopkins55 --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5 --leakage-diagnostic`
fb100-amherst41: `"$PY" -u -E -s main.py run --dataset fb100-amherst41 --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5 --leakage-diagnostic`
fb100-reed98: `"$PY" -u -E -s main.py run --dataset fb100-reed98 --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --target-ratio 0.5 --leakage-diagnostic`

All 101 schools are available; list them with
`"$PY" -u -E -s main.py datasets | grep fb100-`.

Task framing is selected with `--fb100-task`:
`fair-year` (default, Y = binned class year, S = gender), `fair-status`
(Y = student/faculty, S = gender), or `linkx` (Y = gender, S = status, for
benchmark parity only). In all three the label and sensitive columns are dropped
from the features.

## Proposed method: large-scale datasets

Partition minibatching for the big homophilic graphs; the sparsifier scores each
partition's own edges, so no step materializes the full edge list.

ogbn-arxiv: `"$PY" -u -E -s main.py run --dataset ogbn-arxiv --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --train-mode partition --partition-parts 10 --target-ratio 0.2`
reddit: `"$PY" -u -E -s main.py run --dataset reddit --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --train-mode partition --partition-parts 10 --target-ratio 0.2`
ogbn-products: `"$PY" -u -E -s main.py run --dataset ogbn-products --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --train-mode partition --partition-parts 10 --target-ratio 0.2`
pokec: `"$PY" -u -E -s main.py run --dataset pokec --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --train-mode partition --batch-size 550000 --target-ratio 0.2`
ogbn-proteins: `"$PY" -u -E -s main.py run --dataset ogbn-proteins --method sparse-fair --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 --train-mode neighbor --neighbor-fanouts 32,32,32 --batch-size 8662 --metric rocauc --target-ratio 0.2`

`ogbn-proteins` is multi-label: the loss switches to masked per-task BCE, the
headline metric becomes per-task macro ROC-AUC, and every fairness term switches
to its per-task binary form automatically. The OGB datasets need `pip install ogb`.

## Baselines for the same datasets

Swap `--method` and drop the sparsifier flags. Cora shown; the same pattern
applies to every dataset above.

full: `"$PY" -u -E -s main.py run --dataset cora --method full`
fair (dp only): `"$PY" -u -E -s main.py run --dataset cora --method fair --fair-terms dp`
fair (eo only): `"$PY" -u -E -s main.py run --dataset cora --method fair --fair-terms eo`
fair (eodds only): `"$PY" -u -E -s main.py run --dataset cora --method fair --fair-terms eodds`
fair (if only): `"$PY" -u -E -s main.py run --dataset cora --method fair --fair-terms if`
fair (degree only): `"$PY" -u -E -s main.py run --dataset cora --method fair --fair-terms degree`
fair (all): `"$PY" -u -E -s main.py run --dataset cora --method fair --fair-terms all --fair-weighting lagrangian`
sparse: `"$PY" -u -E -s main.py run --dataset cora --method sparse --target-ratio 0.5`

## Sparsity sweep for one dataset

**Do not drop the 1.0 point.** At ratio 1.0 no edge is removed and only the
learned edge weights act, which is the ablation separating "sparsification
helped" from "the learned weights helped".

```bash
for r in 0.1 0.3 0.5 0.7 0.9 1.0; do
  "$PY" -u -E -s main.py run --dataset fb100-penn94 --method sparse-fair \
      --fair-terms all --fair-weighting lagrangian --balance-coef 0.5 \
      --target-ratio "$r"
done
```

## Full experiment matrix

`run_experiment.py` prints the commands by default so you can inspect or hand
them to a scheduler; add `--execute` to run them in sequence.

```bash
"$PY" scripts/run_experiment.py --datasets cora                       # print 49 runs
"$PY" scripts/run_experiment.py --datasets fb100 --execute --leakage  # the 5 LINKX schools
"$PY" scripts/run_experiment.py --datasets benchmark --execute --continue-on-error
```

`--datasets benchmark` expands to the nineteen EDSparse datasets;
`--datasets fb100` expands to the five LINKX benchmark schools.

## Compile results

```bash
"$PY" scripts/compile_results.py
```

Writes to `/rcfs/scratch/dass304/SparFair/results/_compiled/`:

| file | contents |
|---|---|
| `all_results.csv` | every run, every metric, plus the degradation instruments |
| `results.md` | the scannable table |
| `matched_accuracy.csv` | fairness interpolated to the baseline's accuracy |

Read `degenerate_any` and `dominates_full` before quoting any fairness number: a
gap can shrink simply because the model got worse, and `dominates_full`
(accuracy >= baseline **and** gap <= baseline) is the only claim immune to that.

## Data setup (once)

```bash
"$PY" scripts/download_fb100.py     # 101 universities, ~197 MB, idempotent
```

The nineteen benchmark datasets are read from EDSparse's existing cache at
`/rcfs/scratch/dass304/EDSparse/data`; SparFair never writes there except to the
new `fb100/` subdirectory. All SparFair outputs go to
`/rcfs/scratch/dass304/SparFair`.

## Inspect without training

```bash
"$PY" -u -E -s main.py info --dataset fb100-penn94   # splits + protected attribute
"$PY" -u -E -s main.py datasets                      # all accepted dataset names
"$PY" -m pytest tests/ -q                            # 139 tests, ~90 s
```

## Reference implementation check

A runnable copy of tunedGNN's `medium_graph` lives in scratch for reproducing the
reference number directly:

```bash
cd /rcfs/scratch/dass304/SparFair/tunedgnn_reference
"$PY" main.py --gnn gcn --dataset cora --lr 0.001 --local_layers 3 \
    --hidden_channels 512 --weight_decay 5e-4 --dropout 0.7 --rand_split_class \
    --valid_num 500 --test_num 1000 --seed 123 --runs 5 \
    --data_dir /rcfs/scratch/dass304/EDSparse/data
```

Compare against its `Final Test` line (test accuracy at the best-validation
epoch), not `Highest Test` -- the latter is max-over-epochs and peeks at the
test set.

# job ran command

