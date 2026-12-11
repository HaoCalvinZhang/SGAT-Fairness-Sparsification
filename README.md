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

* **Sparse branch.** A symmetric scorer ranks original edges. Training uses two Gumbel draws per edge, a hard global top-B mask and a differentiable shared threshold for the backward pass. A separate two-layer GCN recomputes its normalization for that mask. The objective combines training cross-entropy with optional statistical parity, equal opportunity, equalized odds, group cross-entropy deviation and retention. Validation selects the deterministic checkpoint. Test scoring uses the physically sliced graph. Comparison methods include random edges, adjusted k-NN, a spanning forest with budget adjustment and the full graph.
* **Partition branch.** Learned affinities weight messages into a part-assignment head. Sinkhorn normalization gives soft preferences; capacity rounding assigns exactly one owner per vertex. Each part has either floor(n/K) or ceil(n/K) vertices. The objective includes cut, retention, node-group and edge-type composition, and Wasserstein distances for normalized degree and local clustering. Optional teacher targets indicate which endpoints share a part. Training uses no class labels. Controls include direct and recursive native METIS, group-constrained METIS, LDG, FENNEL, balanced random, teacher-only and cut-based models. METIS results include the native and exact-size-repaired audits. Use `--max-cut` and `--min-group-retention` to require a cut ceiling and retention floor. If no candidate meets them, the result records the smallest observed violation.
* **Interpretation.** Both tasks use the same scorer implementation with independently fitted weights. The two outputs have different feasibility rules. Karate and Cora groups are original-degree strata, and the synthetic groups are simulated. These runs demonstrate structural disparity and executable algorithms. Demographic claims require an appropriate group-labeled dataset.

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

Observed execution checks on one A100-SXM4-80GB with `py312` (Python 3.12.9, PyTorch 2.6.0+cu124). Times include fitting and the method's audit on that host. Peak memory is allocated PyTorch tensor memory, not total device usage. These single-run measurements test execution and invariants, not convergence or comparative speed.

| Graph | Nodes / edges | Configuration | Fit + audit | Peak GPU |
|---|---:|---|---:|---:|
| Cora | 2,708 / 5,278 | Sparse, 8 epochs, B = 2,639 | 0.97 s | 41 MiB |
| Cora | 2,708 / 5,278 | Partition, 8 epochs, K = 4, exact clustering | 0.74 s | 58 MiB |
| Synthetic blocks | 1,000,000 / 5,999,451 | Sparse, 2 epochs, B = 2,999,725 | 6.58 s | 1.60 GiB |
| Synthetic blocks | 1,000,000 / 5,999,451 | Partition, 2 epochs, 4 × 250,000 vertices, clustering off | 12.61 s | 2.20 GiB |
| Synthetic blocks | 65,536 / 393,793 | Multilevel, 2 epochs, 64 × 1,024 vertices, clustering off | 7.19 s | 106 MiB |

An independent CPU reduction checked the A100 masks, capacities and group retention for the first four rows. The last row was repeated from a fresh process and reproduced the full owner vector after checkpoint reload. It cut 84.56% of the edges despite a retention gap of 0.00153. Which trade-off is acceptable depends on the application.

## Data, records and research runs

The five small fixtures (blocks, hubs, ring, star and Karate) are bundled in [the supplied lab](Resource/FairGNN_Lab.html), including their fixed splits. `--graph blocks --nodes N` generates a larger graph using a fixed graph seed and independent split seed. `cora` uses public Planetoid masks; `cora-custom` uses a fixed group-by-class split. Cora in this workspace uses the verified PyG cache. `FAIRSPARSEPART_CORA` can point to the same checksummed cache elsewhere. For other Cora distributions or your own graph, use the adapters below.

* **NPZ or NPY directory.** Supply numeric arrays `x[n,f]`, `u[m]`, `v[m]` (row indices), or CSR `indptr` and `indices`. Optional arrays are `ids` (unique external IDs in row order), `group` or `s` (-1 for unknown), `y`, and disjoint `train`, `val`, `test` masks or indices. Classification requires labels and splits. Partitioning can run without them. Disable group-dependent objectives if group information is unavailable.
* **CSV directory.** `nodes.csv` has `id,x_0,x_1,...` and optional `group,y,split`; `edges.csv` has `source,target` with external IDs. Use `--graph PATH`. Inputs use the simple undirected union; loops are dropped, duplicates coalesced, and isolates preserved. Arbitrary input weights are rejected. `--drop-features` accepts zero-based column indices for proxy ablations. Report known proxy features and group definitions.
* **Storage.** [visual/records](visual/records) contains the two curated tiny GPU runs; their recordings power the offline demo. Small educational runs default to `visual/runs/`. Large and imported datasets are cached by content under `/rcfs/scratch/dass304/Fair/datasets/`, with run outputs under `/rcfs/scratch/dass304/Fair/runs/`. The live lab’s **Run catalog** lets you load a small recording or look up a larger experiment. The [local run catalog](visual/catalog.jsonl) records dataset references, metrics, status and run paths for the visual lab. Override the scratch root with `FAIRSPARSEPART_SCRATCH`. External inputs remain available at their source paths.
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
