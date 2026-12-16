# FairSparsePart

FairSparsePart asks who keeps their neighbors when a graph is made cheaper to use. It learns two transformations of the same undirected graph. **Sparsification** keeps exactly a requested number of original edges and trains a node classifier. **Partitioning** assigns every vertex to one of K parts of prescribed size and keeps every edge internal to its part.

[Open the interactive demo](visual/FairSparsePart.html) · [Run in JupyterLab](visual/Run_in_Jupyter.ipynb) · [Read the two-page method note](icml27/fairsparsepart.pdf)

## Run the demos

From the repository root in the allocated terminal:

```bash
conda activate py312
./sparsify.sh --device cuda --budget 0.30
./partition.sh --device cuda --parts 4 --teacher-steps 8
./visual.sh --device cuda --port 8765
```

Using VS Code Remote SSH? Follow the [live lab start, stop, and port-forwarding guide](visual/README.md) for the OnDemand GPU and Deception login terminals.

For commands in the original guide, use `python -m src` in place of `python fairgnn.py`. The first two commands fit small Karate Club graphs and print each run directory. The third starts the live graph lab on loopback. Open **http://127.0.0.1:8765/** on the server host, or forward that port over SSH from your workstation. In the existing OnDemand session the easiest option is to open [the notebook](visual/Run_in_Jupyter.ipynb), choose the **py312** kernel, and run its cells. It uses the kernel's allocated GPU and displays the interactive results inline.

The live lab can run either method, compare baselines, show the original and retained edges, and replay training decisions. Select a graph, set the edge budget or number of parts, then run. Pause and seek control playback. **Open record**, **Save JSON** and **Save replay** work with small full traces. The [standalone HTML](visual/FairSparsePart.html) also opens directly from disk. Its two recording buttons play actual A100 runs. Starting a fresh experiment in the standalone file runs the smaller JavaScript simulation. The server and notebook run the Python models.

Open **Graph Visualizer → Compute** in the graph panel to save a community-based 2D drawing for the selected graph. Runs and replays reuse its positions. Removed edges appear as rust-colored dashes. **Reset** restores the original layout. [Graph Visualizer instructions](visual/README.md#graph-visualizer)

## Method

```mermaid
flowchart TD
    G["Original graph, features, fixed groups"] --> S["Graph encoder and symmetric edge scorer"]
    S --> B["Sparsify: global top B edges"]
    S --> P["Partition: affinity-weighted messages and part preferences"]
    P --> K["Round to exact capacities; keep internal edges"]
    B --> C["Classify on the sparse graph"]
    C --> U["Train on classification loss and predictive group gaps"]
    K --> T["Measure cut and changes in group mix, degree and clustering"]
    B --> R["Fraction of original neighbors kept per vertex"]
    K --> R
    R --> F["Compare group means; penalize their range"]
    U --> S
    T --> S
    F --> S
```

For vertex *v*, retention is its surviving degree divided by its original degree. Average these ratios **over vertices within each observed group**, then subtract the smallest group mean from the largest. An originally nonisolated vertex that loses every edge contributes zero. Original isolates are counted separately. Read the retention gap alongside the absolute group retention rates, utility and cut: every group can lose almost everything and still have a small gap.

* **Sparse branch.** Both learned policies use a symmetric edge scorer, two Gumbel draws per edge and a global straight-through top-B gate. The default `task_guided` policy starts with neighbor preferences computed from clamped training-label diffusion and feature/class compatibility. It adjusts scores using a moving average of the downstream loss gradient for each edge and reduces exploration as training proceeds. The `gumbel` control uses the shared scorer and constant sampling noise. Both export exactly B original edges. Supervised edge learning is motivated by [NeuralSparse](https://proceedings.mlr.press/v119/zheng20d.html) and [SGS-GNN](https://arxiv.org/abs/2502.10208).
* **Common classifier.** Full, learned and baseline topologies use the same selected classifier. Cora defaults to a tuned GCN with normalized graph convolutions, ReLU, dropout and a linear readout. It optimizes the requested prediction and fairness losses directly. Small fixtures default to the two-layer GCN, which initializes its readout by ridge regression on training labels and adds confidence-weighted diffusion targets when classification is enabled. Validation and test labels never seed diffusion. Checkpoints are selected on validation using the configured accuracy and fairness objectives. Frozen inference takes the original features and selected edges. [tunedGNN architecture and Cora settings](https://github.com/LUOyk1999/tunedGNN/blob/main/medium_graph/run_gnn.sh)
* **Partition branch.** Learned affinities weight messages into a part-assignment head. Sinkhorn normalization gives soft preferences, and capacity rounding assigns each vertex to one of K near-equal parts. The objective includes cut, retention, node-group and edge-type composition, and Wasserstein distances for normalized degree and local clustering. Optional teacher targets indicate which endpoints share a part. The default partitioner uses only structural inputs and features. Controls include direct and recursive native METIS, group-constrained METIS, LDG, FENNEL, balanced random, teacher-only and cut-based models. METIS results include the native and exact-size-repaired audits. Use `--max-cut` and `--min-group-retention` to set a cut ceiling and retention floor.
* **Interpretation.** Both tasks use the same scorer implementation with independently fitted weights. The two outputs have different feasibility rules. Karate and Cora groups are original-degree strata, and the synthetic groups are simulated. These runs demonstrate structural disparity and executable algorithms. Demographic claims require an appropriate group-labeled dataset.

## Choose homophily or heterophily in each part

In **Partition → Structural fairness partitioning**, you can favor **homophily** (neighbors share an attribute) or **heterophily** (neighbors have different values). The preference is off by default. Select **group** to use the graph's observed group IDs, or **training label** to use class labels of training vertices only. On Karate, group means degree stratum and training label means club membership.

| Measure | How each induced subgraph is scored |
|---|---|
| Edge | Fraction of internal edges with the desired endpoint relationship. Each edge with two known attributes counts once. |
| Node | For each vertex with an eligible internal neighbor, compute its fraction of such neighbors with the desired relationship. Average these fractions over the supported vertices. |

For example, a triangle of three A vertices with one B leaf attached has **75% edge homophily** (3 of 4 edges). Its **node homophily is 66.7%**, the average of ⅔, 1, 1 and 0. On the same edges, heterophily is the complement of the selected homophily measure. [Background on graph homophily measures](https://arxiv.org/abs/2209.06177)

```bash
./partition.sh --device cuda --mixing-target homophily --mixing-metric edge \
  --mixing-attribute group --w-mixing 4

./partition.sh --device cuda --mixing-target heterophily --mixing-metric node \
  --mixing-attribute train_label --w-mixing 4 --min-part-mixing 0.60
```

`--w-mixing` controls the trade-off with cut and the existing fairness objectives. For target rate *r* in each part, the mixing penalty combines the mean and worst value of *1 − r* using `--gamma`. Set `--min-part-mixing` to prioritize candidates that reach a minimum in **every** part. If the search misses the floor, the result reports the observed violation. Read each part's rate with its eligible edge and node counts. A part with no eligible internal edge has an undefined rate and receives the full shortfall. Archived runs can be checked with `python -m src evaluate RUN_DIRECTORY`.

In a matched A100 run on Karate (three parts of 12, 11 and 11 vertices, seed 7, 40 epochs, mixing weight 4), the worst-part **edge homophily** was 70.0% with the homophily target. The three parts had 1, 20 and 2 eligible internal edges. Switching to heterophily gave a worst-part **edge heterophily** of 64.3%, with 14, 6 and 5 eligible internal edges. The node-weighted experiments reached worst-part target rates of 50.0% homophily and 58.1% heterophily. Each is a separate fit using the same degree-group attribute. The Cora training-label example had 21 eligible original edges and missed its requested 60% minimum. [Per-part results and scratch run directories](/rcfs/scratch/dass304/Fair/partition-mixing-sh0ve49g/comparison.json)

A two-epoch multilevel run with node-weighted heterophily partitioned 65,536 vertices and 393,793 edges into 64 parts of exactly 1,024 vertices. Peak PyTorch tensor allocation on one A100 was 97.73 MiB. A separate CPU calculation on original edges reproduced all 64 rates within `1e-15`. The worst part reached 5.8% heterophily in this short run. [Scale configuration and independent per-part verification](/rcfs/scratch/dass304/Fair/partition-node-mixing-64k-9mribre7/independent_verification.json)

## Matched sparsification results

### Full-graph Cora accuracy

The archived 77.5% run kept all 5,278 undirected edges and used only the classification objective. At seed 7 its two-layer, 64-channel GCN selected epoch 1 of 40 on validation. The full graph determines which messages can pass. The classifier, training recipe and labeled split determine how accurately those messages predict classes. [Original configuration](/rcfs/scratch/dass304/Fair/runs/c9f311ee8a5c4c268bff60e1896e0e55/config.json) · [Original result](/rcfs/scratch/dass304/Fair/runs/c9f311ee8a5c4c268bff60e1896e0e55/result.json)

| Full graph, classification loss only | Seed 7 test | Five-seed mean test ± sample SD |
|---|---:|---:|
| Public Planetoid split, legacy GCN | 77.5% | 76.80% ± 2.70 |
| Public Planetoid split, tuned GCN | 78.6% | 80.44% ± 1.59 |
| tunedGNN seed-123 split, tuned GCN with upstream settings | 85.1% | 84.94% ± 1.16 |

All three rows use optimizer seeds 7, 13, 23, 37 and 53 on one A100. On the public split, the tuned model improved test accuracy at every seed, averaging a gain of 3.64 percentage points. Its 3-layer, 256-channel preset (Adam, learning rate 0.003, dropout 0.5, weight decay 0.0005, 500 epochs) was selected among six candidates using three seeds and validation accuracy. Checkpoints were locked before scoring test predictions. Repeated seeds within a row share the same test vertices. With the default fairness weights, the public full-graph model reached 79.2% at seed 7. [Selection protocol](/rcfs/scratch/dass304/Fair/cora-tunedgnn-Unh3TZ25/protocol.json) · [Per-seed measurements, metrics and checkpoint paths](/rcfs/scratch/dass304/Fair/cora-tunedgnn-Unh3TZ25/held_out.json)

tunedGNN reports **85.10% ± 0.67** using a class-balanced random split with 20 training vertices per class, 500 validation vertices and 1,000 test vertices. The public split has the same counts, but only 9 training and 357 test vertices coincide. As an independent check, running the original PyG model at the upstream settings on each split gave **81.12%** mean test accuracy on public Cora and **84.34%** on its seed-123 split across five initializations. Our runner matches the upstream architecture and uses its own initialization sequence and validation tie-break. [Published Cora results](https://github.com/LUOyk1999/tunedGNN/blob/main/medium_graph/README.md) · [Upstream run commands](https://github.com/LUOyk1999/tunedGNN/blob/main/medium_graph/run_gnn.sh) · [Reference experiment](/rcfs/scratch/dass304/Fair/cora-tunedgnn-Unh3TZ25/reference.py)

To reproduce either seed-7 comparison, run the command below with `--graph cora` or `--graph cora-tunedgnn`. In Jupyter, select the corresponding Cora split, **Sparsify → Full graph → Set accuracy-only weights → Run experiment**. Keeping the default fairness weights runs a different objective. Long Cora lab runs save every epoch's scalar metrics in scratch and send up to 50 training frames plus the selected checkpoint to the visualization.

```bash
./sparsify.sh --graph cora --method full --device cuda --seed 7 --trace summary \
  --w-acc 1 --w-dp 0 --w-eo 0 --w-eod 0 --w-cegap 0 --w-retention 0
```

The seed-7 GPU examples are also in the run catalog. Open either saved HTML replay to inspect the selected checkpoint and its graph. [Public split replay](/rcfs/scratch/dass304/Fair/cora-tunedgnn-Unh3TZ25/example_public/replay.html) · [tunedGNN split replay](/rcfs/scratch/dass304/Fair/cora-tunedgnn-Unh3TZ25/example_tunedgnn/replay.html)

### Cora sparsification and partitioning with tunedGNN

On 16 December 2026, all runs used the same `cora-tunedgnn` split (seed 123), optimization seeds 7, 13, 23, 37 and 53, and one A100 at `a100-08`. Each classifier used three 512-channel layers, dropout 0.7, Adam at 0.001, weight decay 0.0005 and 500 epochs. We locked validation-selected checkpoints before scoring 1,000 test vertices. Accuracy is the mean ± sample standard deviation across seeds. The retention gap is the average absolute difference, in percentage points, between the fractions of neighbors retained by vertices of original degree below four and those of degree four or higher.

| Transformation | Edges kept | Test accuracy | Retention gap | New isolates |
|---|---:|---:|---:|---:|
| Full graph, classification only | 100% | 84.94% ± 1.16 | 0.00 | 0 |
| Plain Gumbel, classification only | 50% | 82.40% ± 0.99 | 1.73 | 454.4 |
| Task-guided Gumbel, classification only | 50% | 81.80% ± 0.93 | 46.40 | 140.4 |
| Plain Gumbel, notebook fairness weights | 50% | 82.08% ± 1.04 | 1.73 | 453.2 |
| Task-guided Gumbel, notebook fairness weights | 50% | 79.94% ± 0.86 | 2.18 | 306.2 |
| Structural partition, default | 71.05% | 80.24% ± 1.40 | 0.46 | 298.8 |
| Structural partition, wide | 83.84% | 82.10% ± 1.44 | 0.22 | 115.8 |
| METIS with exact size repair | 94.76% | 84.34% ± 0.52 | 2.20 | 6.8 |

Each partition has 903, 903 and 902 vertices. The structural model uses 64 hidden channels, learning rate 0.01 and 40 epochs by default. The wide experiment uses 512 channels, learning rate 0.001 and 500 epochs. Both use the structural objective without class labels. We measured downstream accuracy by fitting one fresh classification-only GCN across the three parts using only internal edges.

When the task-guided sparsifier used the same edge count as the default partition for each seed, fresh classifiers scored **82.26%** on the sparsified graph and **80.24%** on the partitioned graph. Their retention gaps were 1.74 and 0.46 percentage points. The sparsifier uses training labels to select edges. The complete comparison includes random, k-NN, MST, LDG, matched fairness controls, and per-group metrics. [Results and protocol](/rcfs/scratch/dass304/Fair/cora-tunedgnn-both-20261216-UkygAss6/results.md) · [Comparison figure](/rcfs/scratch/dass304/Fair/cora-tunedgnn-both-20261216-UkygAss6/cora_benchmark.pdf) · [Per-seed CSV and paths](/rcfs/scratch/dass304/Fair/cora-tunedgnn-both-20261216-UkygAss6/per_seed.csv)

### Legacy classifier at 50% edge retention

Mean held-out node accuracy at 50% edge retention, using the legacy two-layer GCN (`--backbone gcn`) and 40 epochs per method on one A100. The three small fixtures use training seeds 7, 13, 23, 37 and 53 on their bundled splits. Cora uses the first three seeds and the public Planetoid split. All four columns use the same classifier training, fairness weights and validation checkpoint rule. Model development used the small fixtures' training and validation splits. Checkpoint hashes were locked before test scoring.

| Graph | Task-guided Gumbel | Plain Gumbel | Random | k-NN |
|---|---:|---:|---:|---:|
| Karate Club | 85.7% | 94.3% | 88.6% | 88.6% |
| Blocks | 75.6% | 73.3% | 62.2% | 66.7% |
| Hubs | 77.8% | 75.6% | 60.0% | 71.1% |
| Cora | 72.4% | 75.4% | 74.7% | 74.5% |

Karate has 20 training, seven validation and seven test vertices. One test vertex changes a single run's accuracy by 14.3 percentage points. At 40 epochs the previous learned pipeline (`decf1df`) averaged 68.6%; at the earlier 12-epoch notebook setting it averaged 57.1%, compared with 80.0% for the revised task-guided model. All Karate sparse runs kept 39 of 78 edges. The 40-epoch **retention gaps** were 0.198 for task-guided Gumbel, 0.190 for plain Gumbel, 0.066 for random and 0.221 for k-NN. After refitting a fresh common classifier on the locked task-guided Karate masks, mean accuracy was 80.0%. These repeated seeds share the same test vertices.

```bash
./sparsify.sh --device cuda --sparse-policy task_guided
./sparsify.sh --device cuda --sparse-policy gumbel
```

Per-seed predictions are preserved in the frozen checkpoints. The scratch experiment directory contains the validation locks, comparison scripts and [held-out metrics by seed](/rcfs/scratch/dass304/Fair/supervised-sparse-Ie52nMSN/held_out.csv).

### Karate with fairness weights set to zero

The saved seed-7 runs used the same 20/7/7 split and 40 epochs, with classification weight 1 and all fairness weights 0. Task-guided sparsification classified 6/7 test vertices correctly. k-NN classified 7/7 at the same 39-edge budget, as did the 78-edge full graph. The only task-guided error was vertex 28, a class-1 vertex in the low-degree group. Its class-1 probability was .256. This single false negative gave the task-guided model equal-opportunity gap .333 (2/3 versus 1/1 positive vertices classified correctly). The k-NN gap was zero. Both models had demographic-parity gap .10. Both kept neighbors 2 and 31 at vertex 28 and dropped its only training neighbor, 33. Their different predictions therefore require looking beyond the incident edge set. [Archived predictions, margins and neighbor IDs](/rcfs/scratch/dass304/Fair/karate-coverage-validation-765s8jvy/historical_diagnosis.json)

With the task-guided and k-NN masks, respectively, the frozen task-guided classifier gave vertex 28 class-1 probabilities of .256 and .359, and the frozen k-NN classifier gave .534 and .559. Swapping classifiers flipped the prediction on either mask. Both original pairings reproduced the archived logits exactly. [Frozen classifier–mask comparison](/rcfs/scratch/dass304/Fair/karate-coverage-validation-765s8jvy/vertex28_classifier_mask_cross.json)

A separate validation-only ablation tested a penalty on each vertex's retained degree fraction deviating from the global budget fraction of 0.5. All 25 fits kept 39 edges and used the same seven validation vertices, with test targets removed before fitting. The table averages optimization seeds 7, 13, 19, 29 and 41. Coverage MSE averages squared deviations across vertices with positive original degree. The structural gap compares mean retained degree fractions between the two original-degree groups.

| Method | Validation balanced accuracy | Validation cross-entropy | Coverage MSE | Structural gap | New isolates |
|---|---:|---:|---:|---:|---:|
| Task-guided, λ = 0 | 100.0% | 0.221 | 0.111 | 0.388 | 1.4 |
| Task-guided, λ = 0.25 | 100.0% | 0.231 | 0.098 | 0.354 | 1.4 |
| Task-guided, λ = 1 | 97.5% | 0.298 | 0.085 | 0.261 | 1.4 |
| Plain Gumbel | 94.2% | 0.339 | 0.107 | 0.307 | 1.8 |
| k-NN | 100.0% | 0.360 | 0.112 | 0.221 | 8.0 |

The unregularized task-guided model reached 7/7 on validation at every seed. A weight of 0.25 reduced coverage MSE in four seeds and tied baseline validation accuracy. A weight of 1 reduced coverage MSE in all five seeds and lost one validation prediction at seed 19. Both raised mean validation cross-entropy. Neither met the predefined criterion for a predictive improvement, so the penalty remains experimental and the method keeps its original default. [Validation protocol](/rcfs/scratch/dass304/Fair/karate-coverage-validation-765s8jvy/protocol.json) · [Per-seed measurements and checkpoint paths](/rcfs/scratch/dass304/Fair/karate-coverage-validation-765s8jvy/validation_rows.csv) · [Paired differences and means](/rcfs/scratch/dass304/Fair/karate-coverage-validation-765s8jvy/validation_summary.json)

With optimizer seed 7 fixed, all three penalty weights reached 7/7 validation accuracy on each of five alternative class- and degree-group-stratified splits of the 27 non-test vertices. These validation sets overlap. Mean coverage MSE was 0.115, 0.108 and 0.088 for λ = 0, 0.25 and 1, respectively. [Split memberships](/rcfs/scratch/dass304/Fair/karate-coverage-validation-765s8jvy/split_sensitivity/memberships.json) · [Validation results by split](/rcfs/scratch/dass304/Fair/karate-coverage-validation-765s8jvy/split_sensitivity/validation_rows.csv)

## One GPU and larger graphs

The runner uses the first device **visible to the job**, records its UUID, and caps PyTorch CPU threads at the allocation or 32, whichever is smaller. Use `--device cuda` to require CUDA, `--device cpu` for CPU, or the default `auto`. Large runs should use `--trace summary` or `off`. Start with `--dry-run` to see dimensions, budget or capacities, and an approximate working set.

```bash
python -m src run --task sparse --graph blocks --nodes 1000000 --degree 12 \
  --budget .5 --epochs 2 --hidden 32 --chunk-size 16384 --device cuda --threads 32

python -m src run --task partition --graph blocks --nodes 65536 --parts 64 \
  --method multilevel --coarse-nodes 1024 --candidate-parts 8 --epochs 2 \
  --cluster-mode off --w-cluster 0 --device cuda --threads 32
```

Message passing streams edge blocks and recomputes their backward contributions. The edge scorer checkpoints blocks during fitting, but the sparse budget and threshold are global. Normal training still visits every candidate edge. The standard partitioner holds an n-by-K assignment table. The experimental multilevel path coarsens on CPU, fits on the quotient graph, lifts to exact fine capacities and recomputes the audit on original edges. Its coarse objective is an approximation. Exact triangle enumeration is optional and capped; turning it off removes the clustering objective and reports it as unavailable. Host graph storage, global edge arrays and model state must fit memory. Tune chunk size, width and K to your data.

Observed execution checks on one A100-SXM4-80GB with `py312` (Python 3.12.9, PyTorch 2.6.0+cu124). The two sparse rows measure the earlier scorer, before the training-label diffusion prior and annealed Gumbel noise. Times include fitting and the method's audit on that host. Peak memory is allocated PyTorch tensor memory, not total device usage. These single-run measurements test execution and invariants, not convergence or comparative speed.

| Graph | Nodes / edges | Configuration | Fit + audit | Peak GPU |
|---|---:|---|---:|---:|
| Cora | 2,708 / 5,278 | Sparse, 8 epochs, B = 2,639 | 0.97 s | 41 MiB |
| Cora | 2,708 / 5,278 | Partition, 8 epochs, K = 4, exact clustering | 0.74 s | 58 MiB |
| Synthetic blocks | 1,000,000 / 5,999,451 | Sparse, 2 epochs, B = 2,999,725 | 6.58 s | 1.60 GiB |
| Synthetic blocks | 1,000,000 / 5,999,451 | Partition, 2 epochs, 4 × 250,000 vertices, clustering off | 12.61 s | 2.20 GiB |
| Synthetic blocks | 65,536 / 393,793 | Multilevel, 2 epochs, 64 × 1,024 vertices, clustering off | 7.19 s | 106 MiB |

An independent CPU reduction checked the A100 masks, capacities and group retention for the first four rows. The last row was repeated from a fresh process and reproduced the full owner vector after checkpoint reload. It cut 84.56% of the edges despite a retention gap of 0.00153. Which trade-off is acceptable depends on the application.

The revised task-guided sparsifier also completed two epochs with width 32 on 1,000,000 vertices and 5,999,451 candidate edges. It exported 2,999,725 edges using 32 CPU threads and one A100, with 1.73 GiB of peak allocated CUDA tensor memory. The [run manifest](/rcfs/scratch/dass304/Fair/supervised-sparse-Ie52nMSN/scale1m/manifest.json) records the allocation and timings.

## Data, records and research runs

The five small fixtures (blocks, hubs, ring, star and Karate) are bundled in [the supplied lab](Resource/FairGNN_Lab.html), including their fixed splits. `--graph blocks --nodes N` generates a larger graph using a fixed graph seed and independent split seed. `cora` uses public Planetoid masks, `cora-tunedgnn` reproduces tunedGNN's seed-123 class-balanced masks, and `cora-custom` uses a fixed group-by-class split. Cora in this workspace uses the verified PyG cache. `FAIRSPARSEPART_CORA` can point to the same checksummed cache elsewhere. For other Cora distributions or your own graph, use the adapters below.

* **NPZ or NPY directory.** Supply numeric arrays `x[n,f]`, `u[m]`, `v[m]` (row indices), or CSR `indptr` and `indices`. Optional arrays are `ids` (unique external IDs in row order), `group` or `s` (-1 for unknown), `y`, and disjoint `train`, `val`, `test` masks or indices. Classification requires labels and splits. Partitioning can run without them. Disable group-dependent objectives if group information is unavailable.
* **CSV directory.** `nodes.csv` has `id,x_0,x_1,...` and optional `group,y,split`; `edges.csv` has `source,target` with external IDs. Use `--graph PATH`. Inputs use the simple undirected union; loops are dropped, duplicates coalesced, and isolates preserved. Arbitrary input weights are rejected. `--drop-features` accepts zero-based column indices for proxy ablations. Report known proxy features and group definitions.
* **Storage.** New runs, including tiny browser experiments, default to `/rcfs/scratch/dass304/Fair/runs/<run_id>/` for checkpoints, decisions, detailed metrics and event logs. Large and imported datasets are cached by content in the sibling `datasets/` directory. Set `FAIRSPARSEPART_SCRATCH` to change this root. An explicit external `--out` selects a destination. Large runs directed inside the checkout are redirected to scratch. The [run catalog](visual/catalog.jsonl) stores a compact summary and a pointer to each run. The live lab reads eligible small public replays from the recorded path. The two [bundled GPU recordings](visual/records) also power the standalone offline demo.
* **Artifacts.** Each completed run writes a resolved config, manifest, scalar CSV, NDJSON trace, per-group or per-part audit and binary decision arrays. The canonical edge table and node-ID map recover original endpoints. Learned checkpoints support resumption; full traces also support offline HTML replay. Use a fresh output directory per run.

```bash
python -m src compare --task partition --graph karate --parts 4 --methods learned metis ldg
python -m src sweep --suite controls --graphs blocks karate --seeds 7 13 \
  --budgets .1 .3 .5 .7 --parts 2 4 8 --out /rcfs/scratch/dass304/Fair/runs/pilot01 --device cuda
python -m src catalog --limit 10
python -m src evaluate visual/records/partition
python -m src replay visual/records/sparse --out /tmp/sparse-replay.html
python -m pytest -q test
```

The sweep records validation selections before opening held-out predictions. It can refit a common classifier on frozen topologies. Use paired seeds and replicated comparisons at matched budget or cut for a paper. The supplied [pilot CSV](Resource/FairGNN_Pilot.csv) contains measurements from the guide's earlier reference, separate from the measurements above.

## Repository layout

| Path | Purpose |
|---|---|
| [src](src) | CLI and runner, graph adapters, shared scorer and retention, sparse and partition solvers, audit, storage and lab server |
| [test](test) | Hand-calculated fairness examples, gate gradients, exact capacities, transfer, frozen inference, replay integrity and storage checks |
| [visual](visual) | Offline demo, Jupyter notebook, recordings and run catalog |
| [Resource](Resource) | Original implementation guide, browser reference and pilot data |
| [icml27](icml27) | Two-page LaTeX note, two pseudocodes, supplied ICML template and [editable TikZ figures and PDFs](icml27/figures) |

The core uses NumPy, SciPy and PyTorch. NetworkX supports larger generated graph families, PyG supports the supplied Cora cache, Numba accelerates exact motif enumeration when available, and METIS comparisons use the system `gpmetis` executable. To rebuild the method note with TeX Live, run `make -C icml27 paper`.
