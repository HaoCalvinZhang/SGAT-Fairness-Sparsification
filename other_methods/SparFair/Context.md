# SparFair — Context and Design

Fairness-aware supervised graph sparsification for GNN node classification.

This document is the standing design record for the project. It is written to be readable
without any prior conversation.

---

## 1. Why this project exists

No published work studies how **graph sparsification** affects GNN **fairness** while also
being **scalable**. The literature splits cleanly into two non-overlapping lines:

**Fairness-aware edge dropping** — none of these target large graphs.

| Work | What it does | Gap |
|---|---|---|
| [Drop Edges and Adapt](https://arxiv.org/pdf/2302.11479) | MLP over concatenated node embeddings scores edges; Gumbel-sigmoid + straight-through sampling; fine-tunes for fairness | Fine-tuning only, full-graph |
| [FairDgcl](https://arxiv.org/pdf/2410.17555) | Per-layer edge fairness weight + binary sampling probability, Gumbel-Max relaxation | Recommendation, not node classification |
| [FS-GNN](https://www.sciencedirect.com/science/article/pii/S092523122501313X) (KBS 2025) | Joint sparsification of graph **and** weights under fairness-aware objectives; SP 7.94 → 0.6 | Iterative, compute-intensive; explicitly lists "scaling to very large graphs" as future work |

**Scalable learned sparsifiers** — none consider sensitive attributes.

| Work | What it does | Gap |
|---|---|---|
| [SGS-GNN](https://arxiv.org/pdf/2502.10208) (**our own prior work**) | Learns an edge sampling distribution via EdgeMLP; homophily regularizers; 20% of edges, +4% F1 homophilic / +30% heterophilic | No fairness |
| [Kedge](https://www.researchgate.net/publication/353071592_Learnt_Sparsification_for_Interpretable_Graph_Neural_Networks) | Hard Kumaraswamy edge masks, modular, end-to-end | No fairness |
| [Gumbel-MPNN](https://arxiv.org/pdf/2508.17531) | End-to-end differentiable rewiring, Gumbel-Softmax, τ=0.1 | No fairness |

**SparFair sits in that gap.** A scalable supervised sparsifier whose edge-selection
distribution is trained against *both* the task loss and differentiable fairness objectives.

### Novelty claims

1. **Fairness objectives are pushed into the sparsifier**, not just the classifier — the
   learned edge distribution itself is the fairness lever.
2. **`L_balance`**, a new differentiable group-balanced neighborhood regularizer operating
   directly on learned edge probabilities (see §5).
3. **Scalability** via a batched CSR fanout encoder that computes GraphSAGE-style neighbor
   context for *all* nodes in one pass, with no `pyg-lib` dependency.
4. **The first systematic accuracy-vs-fairness study across sparsity ratios** on 19+FB100
   datasets, with explicit instrumentation against the degradation artifact (§7 R1).

### The warning that shapes the whole evaluation

FS-GNN reports that apparent fairness gains at high sparsity are partly an artifact of
**degraded predictions** — a model that predicts worse also predicts more uniformly, which
mechanically shrinks group gaps. Every table must therefore report the accuracy–fairness
*pair* across ratios, never a fairness number at a single ratio. §7 R1 describes the four
instruments built to make this rigorous rather than merely disclosed.

---

## 2. Hard constraints

- **`EDSparse/` and `ICML_SPARSIFICATION/` source is read-only.** SparFair vendors what it
  needs (with provenance recorded) rather than importing across projects.
- The only write outside `SparFair/` is the FB100 **data** download, which goes to a fresh
  `fb100/` subdirectory so it cannot collide with the existing `data/facebook100/`.
- All results, artifacts, and checkpoints live under `/rcfs/scratch/dass304/SparFair`.

---

## 3. Grounding in the existing code

| What | Source | Use in SparFair |
|---|---|---|
| tunedGNN medium `MPNNs` (GCN/SAGE/GAT) | `RelatedMethods/tunedGNN-org/medium_graph/model.py` | vendored verbatim into `sparfair/models/tunedgnn/` |
| Cora GCN command + Table 8 hyperparameters | `tunedGNN-org/medium_graph/run_gnn.sh:23`, `Papers/2025 2480_Classic_GNNs_are_Strong_B.pdf` | the accuracy contract |
| 19 dataset presets, already transcribed | `EDSparse/edsparse/config/tunedgnn_presets.py` | vendored as `sparfair/config/presets.py` |
| 19-dataset loader + tunedGNN split protocol | `EDSparse/edsparse/data/datasets.py` | vendored, extended with `fb100-*` |
| Scratch path layout | `EDSparse/edsparse/config/paths.py` | mirrored |
| Training/summary contract | `EDSparse/edsparse/core/training.py` | structure mirrored |
| `EdgeProbMLP`/`EdgeProbSAGE` (`x*y ‖ x−y`), straight-through sampler, alternating optimizers, homophily + consistency regularizers | `RelatedMethods/sgs-gnn-batch/{model,sampling,training,utils}.py` | direct ancestor of the Stage B/C sparsifier |
| 19-dataset experiment list | `EDSparse/scripts/run_batch_experiments.sh:31-50` | experiment matrix |

### The accuracy contract

**tunedGNN GCN on Cora = 85.10 +/- 0.57.**

This is `GCN*` in Table 2 of *Classic GNNs are Strong Baselines* (`Papers/2025
2480_Classic_GNNs_are_Strong_B.pdf`), where `*` marks the authors' own
implementation. Do **not** anchor to the `GCN` row in that same table
(81.60 +/- 0.40) -- that is the previously-published, un-tuned baseline the paper
improves on by +3.50. `EDSparse/results_3seed/accuracy.csv` records 81.60 +/- 0.94
for "TunedGNN", i.e. the un-tuned figure, so it is the wrong target for this
project.

Table 8 of the paper gives the Cora `GCN*` hyperparameters, and they match
`run_gnn.sh:23` and SparFair's preset exactly:

| ResNet | Norm | Dropout | Layers | Hidden | LR | Epochs |
|---|---|---|---|---|---|---|
| False | False | 0.7 | 3 | 512 | 0.001 | 500 |

Protocol (Appendix A.2): test accuracy at the epoch with the best validation
score, mean +/- std over 5 independent initializations, 20 labels per class /
500 validation / 1000 test.

`sparfair run --dataset cora --model gcn --method full --epochs 500 --runs 5`
must reproduce it. It is the gate on the whole baseline pipeline: if it does not
match, nothing downstream is trustworthy.

### Environment facts

The login node is **CPU-only**: `torch 2.5.1+cpu`, `torch-geometric 2.6.1`, and **no
`pyg-lib` / `torch-sparse`**, so `NeighborLoader` raises `ImportError` there. The neighbor
sampler is therefore implemented natively in torch — it works on the login node *and* is
faster on GPU (no Python-side batching). PyG's loader remains available behind
`--neighbor-backend pyg`.

---

## 4. Fairness measurement

### Sensitive attributes

| Kind | Applies to | Definition |
|---|---|---|
| `demographic` | FB100 (and any dataset with registered metadata) | a metadata column; `0`/missing → `-1`, excluded from every fairness computation |
| `structural` | **all** datasets, default for the 19 | `S = 1[deg(v) ≤ quantile_p(deg)]`, `p = 0.2`, computed **once on the full original graph** and frozen so it does not drift as edges are removed |
| `feature:<col>` | override | binarized at the median |

Structural `S` is not a demographic proxy and is never presented as one. It is the fairness
axis that sparsification most directly attacks: removing edges starves low-degree nodes
first. Demographic and structural results are emitted as **separate column blocks**
(`dp_max_dem` vs `dp_max_str`); a block that does not apply is written `-`, never `0`.

### Metrics (test split, skipping `y < 0` and `S < 0`)

| Column | Definition |
|---|---|
| `acc`, `macro_f1` | standard |
| `auc_roc` | binary: positive-class score; multiclass: macro one-vs-rest |
| `dp_max` / `dp_mean` | over classes `c`: `max_a P(Ŷ=c\|S=a) − min_a P(Ŷ=c\|S=a)`; max and mean over `c` |
| `eo_max` / `eo_mean` | same, conditioned on `Y=c` (per-class TPR gap) |
| `eodds_max` / `eodds_mean` | per class, `TPR-gap + FPR-gap` |
| `if_consistency` | mean over `v` of mean over its top-`k` structurally similar `u` of `½‖p_v − p_u‖₁` |
| `acc_gap_degree` | `\|acc(low-deg) − acc(high-deg)\|` |
| `acc_g<i>`, `f1_g<i>`, `n_g<i>` | per-group breakdown |
| `train_time_s`, `edges_kept`, `e_usage_pct` | runtime / sparsity |

For binary problems the max/mean reductions coincide with the textbook ΔSP and ΔEO.

**`if_consistency`** (individual fairness / local consistency): candidate set is
1-hop ∪ 2-hop capped at 50 per node, ranked by cosine similarity of row-normalized adjacency
rows on the **original** graph, top-`k = 10`. The pair list is computed once and cached to
`artifacts/<dataset>/ifpairs_k<k>.pt`.

---

## 5. Method

### Differentiable fairness losses

Every term takes `logits`, `y`, `S` and an index set, uses `p = softmax(logits)`, is smooth,
and is `O(N)` via scatter-based group means — so all of them work unchanged under
minibatching.

| Term | Surrogate |
|---|---|
| `dp` | `Σ_c Σ_{a<b} (mean_{S=a} p_c − mean_{S=b} p_c)²` |
| `eo` | same, restricted to `y = c` |
| `eodds` | `eo` + the same over `y ≠ c` (soft FPR gap) |
| `if` | `Σ_(v,u)∈pairs w_vu ‖p_v − p_u‖²`, pairs sub-sampled per step |
| `degree` | `dp` + `eo` on `S_struct`, plus `\|CE_lowdeg − CE_highdeg\|` |

`--fair-terms {none|dp|eo|eodds|if|degree|all}` selects them; `none` reproduces the baseline
exactly and is the ablation control. A unit test asserts each surrogate converges to its
hard metric as predictions sharpen, so the surrogates demonstrably measure what is reported.

### Supervised sparsifier

**A. Batch.** `--train-mode partition` splits the graph into random induced node
partitions (`--partition-parts`, or a node cap via `--batch-size`), exactly the
minibatching tunedGNN applies to Pokec and OGBN-Products. **Each partition is scored
and sampled on its own**, so no step ever materializes the full edge list — this is
what makes the sparsifier scalable. `--train-mode full` (the default, and what the
preset selects for cora and FB100) treats the whole graph as one unit.

`--train-mode neighbor` is the third option: each minibatch is the multi-hop
neighborhood of a batch of seed nodes (seeds placed first, as `NeighborLoader`
does), built on the native CSR sampler so no `pyg-lib` install is needed. This is
what tunedGNN uses for OGBN-Proteins, and it bounds memory by the neighborhood
rather than by a node partition.

**Multi-label targets** (OGBN-Proteins) are supported throughout: the task loss
switches to masked per-task BCE, `acc` becomes element-wise accuracy at a 0.5
threshold, `auc_roc` becomes the per-task macro ROC-AUC OGB reports, and every
fairness term switches to its per-task binary formulation
(`multilabel_parity_loss`, `multilabel_opportunity_loss`, `multilabel_degree_loss`).
`NaN`/negative entries mark unobserved `(node, task)` pairs and are dropped from
both the loss and the metrics.

**B. Edge scoring, batched.** `csr_fanout_sample` sorts by destination once, caches the
permutation and `rowptr`, then per step draws random keys and argsorts within segments to
take ≤ `k` neighbors per node. Pure torch, vectorized, GPU-friendly, no `pyg-lib`.

`NeighborEncoder` runs 1–2 `SAGEConv` layers over that fanout-sampled edge set →
`h ∈ R^{N×d}`. This computes `F(NeighborSample(u))` for **all** `u` in one pass rather than
per edge — the key scalability move.

`EdgeScorer`: per undirected edge, `[h_u ⊙ h_v ‖ |h_u − h_v|]` (SGS-GNN's `x*y ‖ x−y`),
optionally with a `1[S_u = S_v]` embedding, through a 2-layer MLP →
`e(u,v) = sigmoid(·) ∈ (0,1)`. Scored **once per undirected edge** on the canonical `u<v`
orientation and broadcast to both directions, so the sampled subgraph stays symmetric.

**C. Differentiable selection.** `gumbel-topk` (default): Gumbel noise on the logits, top-`k`
with `k = round(r · E_undirected)`, straight-through
`w = (hard − soft).detach() + soft`, `soft = sigmoid((logit + g)/τ)`, τ annealed
`t_init → t_min`. `multinomial-st` reproduces SGS-GNN's without-replacement path for parity.
Prior mixing `p = (1−α)p_learned + α·p_degree` (SGS-GNN's `degree_bias_coef`), default `α=0`.

**At `--target-ratio 1.0` the mask is all-ones but `w_e ∈ (0,1)` still scales every
message** — the learned weights degrade gracefully into learned edge reweighting. This is
the required behavior: even at 100% retention the sparsifier is doing useful work.

**D. Downstream GNN.** `MPNNsWeighted` — same layer stack and flags as tunedGNN's `MPNNs`,
same preset hyperparameters, with `edge_weight` threaded through. See §7 R3 for how
SAGE/GAT edge weights are handled without deviating from the reference architecture.

**Objective.**

```
L = CE + Σ λ_i L_fair_i + λ_r|mean(e) − r| + λ_hom L_hom + λ_cons L_cons + λ_bal L_balance
```

`L_hom` and `L_cons` are ported from `sgs-gnn-batch`. **`L_balance` is new and
fairness-specific**: for each node, penalize the squared deviation of its retained
cross-group edge mass

```
Σ_{u∈N(v)} e(u,v)·1[S_u ≠ S_v]  /  Σ_{u∈N(v)} e(u,v)
```

from a target (the graph prior, or `0.5`). A differentiable per-node group-balancing term
driven entirely by the learned probabilities. This is the main methodological contribution
over SGS-GNN.

Two optimizers (scorer, GNN) with SGS-GNN's optional conditional update.

---

## 6. FB100

`local_info` columns are `[status, gender, major, major2, dorm, year, highschool]` with
`0 = missing` throughout (verified against `reed98.mat`: 962 nodes, 37,624 nnz, 97 nodes
with missing gender).

| `--fb100-task` | Y | S |
|---|---|---|
| `fair-year` (default) | class year, binned | gender |
| `fair-status` | student/faculty status | gender |
| `linkx` | gender (`meta[:,1] − 1`) | status |

In all three, **both the Y column and the S column are dropped from `x`** — leaving gender
in the features leaks the protected attribute. Nodes with missing Y are excluded from the
loss *and* the metrics; nodes with missing S are excluded from fairness metrics only.

`linkx` exists purely to check GCN ≈ 82% on Penn94 against the published reference
(MLP ≈ 73, GCN ≈ 82, GAT ≈ 81, LINKX ≈ 85). A GCN near 50% means the `y >= 0` mask was
forgotten — roughly a fifth of Penn94 is unlabeled.

Data lives in `/rcfs/scratch/dass304/EDSparse/data/fb100/raw/*.mat` (102 graphs from the
Internet Archive `oxford-2005-facebook-matrix` item). SparFair names them `fb100-<school>`,
so there is no collision with EDSparse's existing `penn94` / `reed98` / etc.

---

## 7. Risk mitigations (implemented, not disclaimed)

### R1 — Fairness-from-degradation

Reporting accuracy next to fairness is necessary but too weak; a reviewer can still ask
"is ΔDP = 0.01 real, or did you stop predicting?". Four instruments:

1. **Trivial-classifier fairness floor.** Every eval also scores the constant-majority and
   label-prior-random predictors on the same split → `dp_floor`, `eo_floor`, `if_floor`.
   A run whose fairness is within tolerance of the floor *and* whose accuracy is below
   baseline is flagged `degenerate=True` in the results CSV.
2. **Matched-accuracy fairness.** Interpolate each method's fairness at the accuracy the
   `full` baseline achieved, across the ratio sweep → `dp@baseline_acc`. This is the honest
   headline number: fairness at no accuracy cost.
3. **Pareto front + dominance.** Per dataset, compute the accuracy–fairness Pareto front
   over the sweep and report whether `sparse-fair` **dominates** each baseline
   (≥ accuracy *and* ≤ gap). Dominance is immune to the degradation critique.
4. **Fairness efficiency ratio** `ΔFairness / max(ΔAcc, ε)`, with rows exceeding
   `--max-acc-drop` (default 1.0 pt) flagged.

### R2 — Weighting five fairness terms

Fixed λ plus a grid sweep does not scale to five terms. `--fair-weighting` offers:

- `fixed` — default; reproducible; used for the single-term rows.
- `uncertainty` — Kendall et al. homoscedastic weighting, learnable `log σ_i`,
  `L = Σ (1/2σ_i²)L_i + log σ_i`. No sweep, one scalar per term.
- `lagrangian` — **recommended for the all-terms run**. Treat fairness as *constraints*
  `L_i ≤ ε_i` with multipliers updated by projected gradient ascent
  `λ_i ← [λ_i + η(L_i − ε_i)]_+`. This states the actual goal — maximize accuracy subject to
  holding fairness — instead of guessing a trade-off scalar, and `ε_i` is directly
  interpretable as "the fairness gap I will accept".

### R3 — SAGE/GAT edge weights

Rather than accept a structural deviation from tunedGNN, both are implemented as **exact
generalizations**, each with a unit test asserting equality with the PyG layer at `w ≡ 1`:

- `WeightedSAGEConv` — weighted mean `Σ w·x_u / Σ w`; reduces to `SAGEConv` mean at `w ≡ 1`.
- `WeightedGATConv` — multiplies normalized attention coefficients by `w` and renormalizes;
  reduces to `GATConv` at `w ≡ 1`.

### R4 — LINKX feature-construction parity

`--fb100-task linkx` must match PyG's `LINKXDataset` one-hot construction or the ≈82%
reference is meaningless. `tests/test_fb100_parity.py` asserts identical `x` shape, `y`, and
edge count for `penn94`; skipped when `LINKXDataset` cannot download.

### R5 — S is inferable from structure even when dropped from features

Dropping gender from `x` does not stop the graph from encoding it — and that is precisely
the mechanism sparsification acts on. Not removable, so it is **measured**: the
`sensitive_leakage` diagnostic trains a small GCN to predict `S` from `(x, edge_index)` and
reports AUC on the original graph *and* on each sparsified graph. Falling leakage AUC under
sparsification is direct mechanistic evidence for the paper's claim, rather than an
end-metric correlation.

### R6 — Selecting on the splits we report

Penn94 ships five fixed 50/25/25 splits; tuning and reporting on them is a real hazard.
Hyperparameter selection uses a **disjoint seed set** (`--tune-seeds`); final numbers are
reported on the official splits, with the tuning configuration recorded in `summary.json`.

---

## 8. Experiment matrix

`--method ∈ {full, fair, sparse, sparse-fair}` × `--fair-terms` × `--target-ratio`.

- `full` — tunedGNN baseline, no sparsification, no fairness loss. The accuracy contract.
- `fair` — full graph, fairness terms in the loss.
- `sparse` — supervised sparsifier, task loss only.
- `sparse-fair` — supervised sparsifier, task + fairness loss. The proposed method.

`scripts/compile_results.py` walks `RESULTS_ROOT/**/summary.json` and emits one wide CSV
plus a markdown table with rows `(dataset, model, method, fair_terms, target_ratio)` and the
§4 columns as `mean ± std` over runs, together with the R1 instruments. The `fair_terms`
axis produces both the one-metric-at-a-time rows and the all-at-once row in a single table.

---

## 9. Layout

```
SparFair/
├── Context.md                  ← this file
├── setup/{pyproject.toml,requirements.txt,setup_env.sh}
├── sparfair/
│   ├── config/{paths,presets,configs,parse}.py
│   ├── data/{datasets,fb100,sensitive}.py
│   ├── models/{tunedgnn/,weighted,sparsifier}.py
│   ├── fairness/{metrics,losses,diagnostics}.py
│   ├── core/{sampling,training,results}.py
│   ├── cli/cli.py
│   └── utils/
├── scripts/{download_fb100,run_experiment,compile_results}.py
├── tests/
└── docs/
```

Paths:

- `DATA_ROOT = /rcfs/scratch/dass304/EDSparse/data` — shared, read-mostly
- `FB100_ROOT = DATA_ROOT/fb100` — new, no collision with `facebook100/`
- `SCRATCH_ROOT = /rcfs/scratch/dass304/SparFair` → `results/ artifacts/ checkpoints/ logs/ tmp/`
