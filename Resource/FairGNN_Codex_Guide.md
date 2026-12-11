# FairGNN | Codex implementation guide

**Build two graph transformations with a common measure of neighborhood retention.** This is a standalone engineering specification for extending an existing SGS-GNN or FairGNN codebase. A companion directory contains a runnable small-graph reference, a browser lab, fixtures, tests and CPU measurements. All definitions below are usable without the companion. Names refer to this project. Avoid confusing the implementation with other papers named FairGNN.

## Assignment for Codex

Work inside the existing checkout. Read its local instructions and inspect the actual code before editing. Implement the complete workflow, run it, test it and update the repository README. Preserve working legacy modes, data splits and experiment files. No repository-specific paths or APIs have been verified for this specification. Treat the suggested module names as roles to map onto the existing tree.

1. Inspect the tree, dependency manager, lockfiles, training entry points, current CLI, data loaders, model builders, sampler, evaluation, experiment tracking, checkpoint formats, accelerator support and tests. Run current smoke tests first. Record pre-existing failures separately. Identify code already solving each requirement. Write a short mapping from each module below to the real file and use it to guide edits.
2. Start with the two executable vertical slices below. Reuse existing components with adapters. Add targeted tests before replacing any graph normalization, mask or fairness logic. Keep the existing SGS-GNN baseline reproducible. Avoid a parallel clone of the repository, a second training loop owned by the UI or an unverified replacement for a named solver.
3. Treat **reference** as runnable small-graph behavior in the accompanying package, **production** as the work to finish in the target repository, and **extension** as a research branch behind a flag. Implement production features in milestones. Run all feasible GPU checks in the user's session and surface exact blockers for missing optional solvers.
4. Deliver working CLI and local browser entry points. Both must consume the same resolved configuration and call the same Python runner. Every supported method must emit valid outputs, metrics and replayable traces for small graphs. Keep large runs headless with bounded logging. Support CPU fallback when CUDA is unavailable. Never silently substitute a CPU neural run after a CUDA out-of-memory error.
5. Report changed files, commands actually run, tests and failures, supported backends, numerical checks, a short benchmark table and outstanding constraints. Avoid claiming speedups, novel fairness results or cross-task generalization without evidence.

### Read in this order

1. [Reference runbook](#reference-runbook) and [shared architecture](#shared-architecture)
2. [Data and fairness contract](#data-and-fairness-contract)
3. [Sparsification algorithm, gradients and baselines](#supervised-sparsification-with-fairness)
4. [Partitioning algorithm and supervision](#supervised-graph-partitioning)
5. [Complexity](#cost-of-the-learned-partitioner) and [METIS comparison protocol](#partitioning-baselines-and-timing-protocol)
6. [Production interfaces and replay](#production-interfaces-and-replay)
7. [Scale, experiments and acceptance tests](#scale-experiments-and-acceptance-tests)
8. [Pilot measurements](#cpu-pilot) and [sources](#sources-and-scope)

## Reference runbook

The prototype is a numerical reference with working commands. It fits one graph per run, supports small built-in inputs, and records outputs. The target repository must add scalable loading, production checkpoints, extensible metrics and the remaining controls. A separate repository was not edited in preparing this guide.

| File in the companion | Responsibility |
|---|---|
| `fairgnn.py` | Validated run config, automatic device, local server, CLI, event stream and output files |
| `graphs.py` | Fixed synthetic graphs, Karate, Cora download and validation, stable layouts |
| `sparse_model.py` | Gumbel gate, edge scorer, graph classifier, metrics and fixed masks |
| `partition_model.py` | Weighted partition GNN, capacity rounding, pseudo-labels, exact metrics, real METIS and heuristics |
| `FairGNN_Lab.html` | Double-click for local small-graph experiments. Via the Python server it uses the CLI backend. |
| `test_reference.py`, `pilot.py`, `pilot/` | Checks, reproducible comparison driver, observed results and sample recordings |

### Launch in a GPU session

Use the existing CUDA-enabled PyTorch environment if possible. The reference requires Python 3.10 or newer. Install a compatible PyTorch build using the [official selector](https://pytorch.org/get-started/locally/) if necessary. The companion dependency list intentionally leaves the torch wheel to the environment. Run in the extracted FairGNN directory.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
python -m pip install -r requirements.txt
python -m unittest -v test_reference
python fairgnn.py serve --port 8765
```

Open http://127.0.0.1:8765/ in a browser on the same machine. For a remote GPU session, use the platform's port forwarding or open an SSH tunnel from the local machine with `ssh -N -L 8765:127.0.0.1:8765 user@gpu-host` after replacing the destination. Keep the server on loopback. Select a task, dataset and method. Set weights and the budget or K, then choose **Run experiment** or **Compare methods**. Scrub, replay, click a comparison row, and save its record. Open any sample JSON in `pilot/` or a completed `events.ndjson` file with **Open record**. Use **Save JSON** for portable data or **Save replay** to keep an HTML animation that works offline. The server writes to `runs/<run_id>/` by default. The browser's Pause button pauses playback. The server may continue computing. Stop closes the live stream and processing stops at a later write.

### Commands that run now

```bash
# Both learned tasks use CUDA automatically when available.
python fairgnn.py run --task sparse --graph karate --budget 0.30 \
  --epochs 40 --lr 0.01 --temperature 1 --seed 7 \
  --w-acc 1 --w-dp 0.25 --w-eo 0.25 --w-eod 0 --w-cegap 0.25 --w-retention 0.25

# Exact retained edge count, strong fairness and equalized odds.
python fairgnn.py run --task sparse --graph blocks --edges 64 \
  --method learned --w-dp 0.5 --w-eo 0 --w-eod 0.4 --w-fs-ce 0.5

# Explicit edge supervision. No node classification labels enter this partitioner.
python fairgnn.py run --task partition --method learned --graph cora --parts 3 \
  --teacher-steps 8 --gamma 0.5 --epochs 40 --w-node 1 --w-edge 1 \
  --w-degree 1 --w-cluster 0.5 --w-retention 0.5 --w-cut 0.5

# Same graph, same capacity rule, graph objective alone.
python fairgnn.py run --task partition --graph cora --parts 3 --teacher-steps 0

# Structural preservation only. Size remains a hard constraint.
python fairgnn.py run --task partition --graph blocks --parts 4 \
  --w-node 0 --w-edge 0 --w-retention 0 --w-degree 1 --w-cluster 1 --w-cut 0

# Compare classical methods. Reference runs save the original and repaired METIS reports.
for M in metis metis_rb random stratified cut ldg fennel; do
  python fairgnn.py run --task partition --method "$M" --graph karate --parts 4
done
for M in random knn mst full; do
  python fairgnn.py run --task sparse --method "$M" --graph karate --knn-k 3 --budget .5
done

# Small pilot and CLI replay of settings. Use a fresh destination for each pilot.
python pilot.py --graphs blocks karate --seeds 7 13 --epochs 10 --out quick_pilot
# Replace RUN_ID with a completed run directory name.
python fairgnn.py run --config runs/RUN_ID/config.json --seed 19
```

| Control | Reference CLI behavior |
|---|---|
| `--device auto` | CUDA if available, else CPU. `--device cuda` fails explicitly without CUDA. `--device cpu` forces CPU. Use CUDA_VISIBLE_DEVICES to choose the visible GPU. |
| `--graph` | `blocks` (default), `hubs`, `ring`, `star`, `karate`, `cora`. The graph and split are fixed across solver seeds. |
| `--budget` or `--edges` | Fraction retained (default 0.5), or exact integer count. Mutually exclusive. `full` always keeps all. |
| `--epochs`, `--lr`, `--temperature`, `--seed` | Reference defaults 40, 0.01, 1.0, 7. Single-shot baselines have no training epochs. |
| `--w-acc / dp / eo / eod / cegap / retention` | Use one `--w-` prefix per weight. Defaults 1, .25, .25, 0, .25, .25. Aliases `--w-sp`, `--w-eopp`, `--w-eodds`, `--w-fs-ce`. Zero disables a term. |
| `--parts`, `--teacher-steps`, `--gamma` | Default K=3, 0 teacher attempts on the CLI, γ=.5. The live learned partition preset sets 8 teacher attempts. Set 8 on the CLI to reproduce it. γ=0 averages the part discrepancies and γ=1 focuses on the worst part for each metric. |
| `--w-node / edge / degree / cluster / cut / retention` | Partition defaults 1, 1, 1, .5, .5, .5. Non-learned baselines use the weights only to score their result. |
| `--config`, `--out` | JSON followed by CLI overrides. Outputs include resolved `config.json`, `events.ndjson`, scalar `metrics.csv` and the selected mask or partition in `result.json`. |

### Three execution contexts

- **Python CLI and served HTML** use the same PyTorch algorithms. Node classification uses two GCN layers. A symmetric edge MLP and a separate weighted message-passing network implement the partitioner. The two models currently have their own encoder implementations, with a common objective design and mask convention. The reference saves decisions and events. Saving resumable trained weights and implementing a genuinely shared scorer module are production requirements.
- **Standalone HTML** runs a smaller CPU JavaScript implementation. It uses a trainable one-hop classifier, fixed neighborhood features, an eight-unit edge MLP, the budgeted Gumbel estimator, and a partition optimizer that learns to rank balanced swaps from sampled fairness changes. It accepts only strict improvements. The offline learner uses its own teacher, no validation-based checkpointing, and a fixed temperature. The last sparse mask is deterministic. Its results are separate from the PyTorch results. Five graphs are embedded. Direct K-way METIS assignments were computed with PyMetis 2025.2.2 at seed 7, one cut trial, ten refinement iterations and ufactor 30. The viewer scores those cached assignments and discloses repairs. The live Python version calls METIS for each request and adds recursive METIS, LDG, FENNEL and Cora.
- **Production repository** should use the Python runner as the single source of experiment results. Keep a separate offline viewer for recorded traces. The browser never needs direct GPU credentials. Large-graph out-of-core execution is a separate engineering milestone. The included demonstration has dense node features and full per-frame serialization, making it unsuitable for large graphs.

## Shared architecture

The scientific question is whether learning which edges survive can improve the allocation of neighborhood information at a controlled cost. Study prediction and graph decomposition separately and link them with the same measurable retention gap. Predictive parity and representative topology are distinct outcomes. Test both.

```mermaid
flowchart TD
  A["Original graph and fixed groups"] --> B["Graph encoder and symmetric edge scorer"]
  B --> C["Binary Gumbel gates and exact budget"]
  B --> D["Weighted messages and balanced assignment"]
  C --> E["Sparse graph classifier"]
  D --> F["Induced partition statistics"]
  C --> G["Retained neighbors by group"]
  D --> G
  E --> H["CE and predictive gaps"]
  F --> I["Node, edge, degree and clustering gaps"]
  H --> J["Task loss plus retention gap"]
  I --> J
  G --> J
  J -. "training signal" .-> B
```

| Property | Sparsification | Partitioning |
|---|---|---|
| Output | Same n vertices and B original edges | One part ID per vertex, K disjoint induced subgraphs and a separate cut list |
| Feasibility | Select B distinct edge IDs | Each vertex has one owner and every target part has the prescribed size |
| Retained edge e=(u,v) | Binary mask z_e | z_e = 1 if owners agree, otherwise 0 |
| Supervision | Train labels, prediction gaps, retention | Optional teacher co-membership labels and direct graph objectives |
| Quality | Accuracy and fairness at a common budget | Representativeness at comparable size balance and cut |
| Test protocol | One frozen evaluation after validation | Deterministic hard evaluation on the original graph. Hold out whole graphs to evaluate transfer. |

A triangle illustrates why separate decoders matter. An unrestricted two-edge mask may keep edges (a,b) and (b,c) and drop (a,c). A vertex partition placing a with b and b with c must place all three together. All three edges survive. The graph constraint determines which masks are feasible. Independent edge decisions cannot guarantee a valid vertex decomposition.

## Data and fairness contract

### Inputs, preprocessing and splits

1. Use immutable node IDs, original-to-contiguous and reverse maps, and a unique canonical table of endpoints u < v sorted lexicographically. Drop loops and coalesce repeated pairs once. If input is directed, require a declared projection (reference uses the undirected union). Log raw arcs, merged duplicates, dropped loops and weights. Use an explicit weight aggregation policy or reject unsupported signed/multigraph data. Maintain all original vertices including isolates. Keep loops used for neural propagation outside budgets and metrics.
2. Store endpoint arrays [m] int64 for PyTorch, sparse CSR or COO, node features X[n,f], optional labels, separate group IDs and validity mask, class metadata, split masks, layout coordinates and metric reference data. Store original graph, feature, split and group hashes and the exact ID map. Keep the assignment, cut and retained edges indexed by original IDs. Validate x and y row alignment. Never densify an n by n adjacency or form a dense assignment Gram matrix.
3. For classification validate disjoint train, validation and test masks. Fit statistical preprocessing on the training population when required by the chosen protocol. For transductive learning, document that the full unlabeled topology and node inputs are visible. Keep protected attributes separate from X by default. Audit proxies and record any explicit use in training. Train-label regularizers may only use eligible training labels. Partitioning ignores all class labels and split masks, including during teacher construction. Drawing a view or exporting data must never affect training.
4. Keep a fixed split when sweeping method seeds. For production include Planetoid public Cora splits and a clearly named custom stratified variant. In the reference, `graphs.py` obtains the plain-text Cora content and citations from [pygcn](https://github.com/tkipf/pygcn/tree/master/data/cora) on first use, checks both SHA-256 digests and caches only verified files. To run offline, stage the matching files under `data/cora/`. This yields 2,708 nodes, 5,278 distinct non-loop undirected edges, 1,433 features and seven classes. The viewer shows a fixed 175-node BFS sample. All measures use the entire graph.
5. The reference fixes synthetic graphs, features and an approximately 60/20/20 stratified train/validation/test split within group × class. Karate uses actual club labels. Its group indicator is original degree ≥5. Cora uses original degree ≥4. These proxies quantify structural disparity. Synthetic groups and labels are simulated. None establishes demographic fairness. Degree and clustering are legitimate structural inputs but must not be obfuscated as sensitive-attribute-free features when the audited group is defined by degree. Include a feature ablation for those cases. Use appropriately documented and authorized demographic attributes for demographic claims.
6. Register synthetic block, preferential-attachment, small-world and star families. In production expose vertex count, block sizes or mixing matrix, attachment count, rewiring rate, seed, class/group dependence and feature noise. Use independent topology, feature, split, initialization, proposal and dropout random streams. Add local edge-list + node-table and NPZ/CSR adapters with schemas, checksum and explicit row mapping. Do not accept untrusted pickle objects.

### Reusable retention term

For either output use the binary mask z. Compute original d_v and retained d'_v by summing the incident mask at both endpoints. For each observed group g define

$$
R_g=\frac{1}{|I_g|}\sum_{v\in I_g}\frac{d'_v}{d_v},
\quad I_g=\{v:s_v=g,\ d_v>0\},\quad
F_R=\max_g R_g-\min_g R_g.
$$

Every eligible vertex receives equal weight within its group. Report R_g, its support and F_R. Also report the global retained-edge rate, isolates created and group-specific rates of losing every neighbor. Zero disparity can coexist with severe damage to all groups. Keep a minimum quality requirement or a cut penalty, and include initial isolates in the separate isolate report. This statistic counts surviving neighbors. It says nothing by itself about feature or label information content.

### Predictive fairness, including the attached FS-GNN paper

Use Zhao et al., *FS-GNN: Improving Fairness in Graph Neural Networks via Joint Sparsification*, Neurocomputing 648 (2025) 130641, [DOI](https://doi.org/10.1016/j.neucom.2025.130641). Section 4.3 on pp. 5–6, especially p. 6, reports **ΔSP** and **ΔEO**. Equation (3) on p. 4 supplies a separate fairness training penalty. Preserve these distinctions in code and plots.

Let gap be maximum minus minimum over eligible group means. In binary classification use the positive-class probability during optimization, then the fixed decision threshold of 0.5 when reporting hard metrics. Keep one identifier for each unique objective.

| ID | Computation | Interpretation |
|---|---|---|
| `dp`, alias `sp` | gap of the fraction predicted positive | Statistical parity ΔSP is the demographic parity gap for these definitions. Include it once. |
| `eo`, alias `eopp` | gap of the fraction predicted positive among examples with true class Y=1 | Equal opportunity ΔEO, the TPR gap |
| `eod`, alias `eodds` | max(TPR gap, FPR gap), with FPR conditional on Y=0 | Equalized odds, a separate objective |
| `cegap`, alias `fs_ce` | mean over groups of absolute difference between group mean CE and overall example-weighted mean CE | FS-GNN Eq. (3) training penalty. Units of loss, independent of the classification threshold. |
| `worst_acc`, `acc_gap` | minimum and range of group accuracies | Report with overall accuracy, macro-F1 and ROC-AUC. Use smooth loss surrogates for training if requested. |
| `retention` | F_R above | Defined identically in both tasks |

For example, TPRs .8 and .6 imply ΔEO=.2. FPRs .1 and .4 imply equalized odds=.3. Store raw fractions in [0,1] for rates and gaps. A gap of .2 is 20 percentage points. Store CE losses without percentage conversion. In multiclass problems use per-class one-vs-rest gaps and macro-average supported classes. For equalized odds compute the larger gap per class before averaging. Publish per-class values, number supported and the aggregation rule. Treat the extension beyond binary outcomes as a project convention.

Use group masks on a single full-graph forward pass. For a designated missing group, unknown attribute or zero denominator, return null plus a reason and the support, never a spurious zero. Use an explicit minimum support and fail early for a configured required training constraint without support. For partial macro averages freeze the eligible cells and expose them. If group IDs are unavailable, enable purely structural measures and disable predictive group penalties or request an explicitly defined structural grouping. Deduplicate aliases at parse time and reject inconsistent double settings. The small CLI maps aliases to one field. Production should reject duplicate declarations as well.

### Evaluation discipline

Use a separate schema for soft training losses, hard training dashboards, deterministic validation scores and held-out test results. A classifier predicting only one class can attain parity while being useless. Record positive rates, confusion counts and group counts. Report an accuracy floor or Pareto front alongside gaps. No test labels in optimizer updates, early stopping, threshold tuning, teacher labels, graph construction or hyperparameter search. For exploratory viewers make prior exposure to test labels clear and use a fresh locked evaluation for scientific conclusions.

## Supervised sparsification with fairness

**Contract.** Given the original nodes, features, optional group IDs and a fixed train/validation/test split, return exactly $B$ unique original, non-loop, undirected edges, the selected classifier checkpoint and per-split metrics. $B$ is a *retained* edge count. For a fractional budget $\delta$, compute $B=\lfloor\delta m\rfloor$ once from the $m$ canonical edges, preferably using decimal arithmetic for CLI strings. Preserve isolated vertices. Store both the requested and realized retention, along with $m$, $B$ and the graph fingerprint. Keep the distinction between the output graph and the edges traversed during training visible in the UI.

### What carries over from the existing implementation

Start by locating the existing encoder, EdgeMLP, sampling, downstream classifier, metric and checkpoint paths. Reuse compatible parts behind adapters. Protect legacy commands with a regression test. In [SGS-GNN, §§4.1–4.3](https://arxiv.org/pdf/2502.10208), the encoder can use a degree-dependent prior support, the sampler can perturb scores with Gumbel noise, and the downstream GNN can use selected edge weights. In this implementation, symmetric scoring, an explicit exact-budget decoder with a full-candidate gradient approximation, and configurable fairness objectives are design choices. Distinguish a faithful legacy run from an accuracy-only ablation of the new method.

| Component | Recommended first implementation | Invariant |
|---|---|---|
| Encoder | Two lightweight graph convolution layers, width 64, on the original graph. For an SGS-style ablation, sample a fixed support without replacement with weights proportional to $1/d_u+1/d_v$. Save the support. | Score all candidate edges, even when encoding uses fewer edges. |
| EdgeMLP | Feed $[\lvert h_u-h_v\rvert\,\Vert\,h_u\odot h_v\,\Vert\,s_{uv}]$ through Linear → ReLU → Linear to one logit. Optional symmetric features include cosine similarity and absolute difference of log-degrees. | Swapping endpoints gives the same score. Edge ID is the index in the lexicographically sorted canonical pair list. |
| Decoder | Reparameterize a binary keep/drop choice and enforce the global budget as specified below. | Every forward mask has exactly $B$ ones, even under ties. |
| Classifier | Separate two-layer, edge-weight-aware GCN on original input features and the selected topology. | The classifier receives no full-graph encoder embeddings, hidden labels or sensitive attribute columns by default. |
| Group input | Keep sensitive group IDs in a separate, masked tensor for losses and evaluation. Support explicit opt-in to feeding attributes with a recorded flag. | For comparison across ablations the same input policy, split, topology and declared group definitions apply. |

For a run with fixed objective weights, train one model per configuration. Sharing a scorer *implementation* between tasks does not imply that a single checkpoint supports arbitrary control changes. To investigate conditioning, sample a training grid of budgets and loss weights and concatenate their normalized values and task ID to the scorer. Test held-out configurations before claiming transfer.

### Exact budget with Gumbel-Softmax and reparameterization

Use the following default, which combines a two-class softmax with a shared threshold and a straight-through (ST) mask. It keeps the forward graph discrete and lets the backward pass reach unselected edge scores. The derivatives approximate the discrete choice. They are biased and do not guarantee convergence or nonzero gradients for every edge.

1. Let the two logits for an edge be $[0,\ell_e]$. At training time draw two independent Gumbels $g_{e,j}=-\log[-\log(U_{e,j})]$, with independent clamped uniforms, and set $r_e=\ell_e+g_{e,1}-g_{e,0}$. At validation, test and export set $r=\ell$. An optional, separate sampling temperature rescales logits **before** adding noise.
2. The hard decision is the global top $B$ entries of $r$, ties broken by ascending canonical edge ID. Two independently sampled hard classes alone would give a variable edge count. Ranking by a positive-temperature softmax of the same binary margins would give the same ordering in exact arithmetic. Use the margins to avoid saturation and spurious ties.
3. For the surrogate, define $s_e=\sigma((r_e-b)/\tau)$. This equals the keep probability of the binary softmax with a shared keep-logit offset $-b$. Solve the scalar equation $\sum_e s_e=B$ by bisection. This is a budget-adjusted relaxation. The soft values are **not** calibrated inclusion probabilities. This step is unnecessary during evaluation.
4. With $a_e=s_e(1-s_e)$, the derivative of the implicit threshold is $\partial b/\partial r_j=a_j/\sum_e a_e$. For an incoming gradient $v$, the resulting vector–Jacobian product is $a\odot(v-\langle a,v\rangle/\sum a)/\tau$. Account for the shared threshold. Differentiating through the branching of bisection or holding the threshold fixed gives a different derivative.
5. Use the hard mask in the forward pass and this derivative in the backward pass. In PyTorch the following reference kernel is sufficient for first-order training. Wrap it in the project's model API, validate finite logits, pass a generator on the same device, and run the decoder with autocast disabled. This is reference code for Codex to test in the target environment.

```python
import torch


def budget_gate(logits, B, tau, *, training, generator=None, n_steps=40):
    if logits.ndim != 1 or not (0 <= B <= logits.numel()) or tau <= 0:
        raise ValueError("invalid edge logits, budget, or temperature")
    r = logits if logits.dtype == torch.float64 else logits.float()
    m = r.numel()
    if B == 0 or B == m:
        return r * 0.0 + float(B > 0)  # no learnable edge choices

    if training:
        u = torch.rand((2, m), device=r.device, dtype=r.dtype,
                       generator=generator)
        eps = torch.finfo(r.dtype).eps
        g = -torch.log(-torch.log(u.clamp(eps, 1.0 - eps)))
        r = r + g[1] - g[0]

    with torch.no_grad():
        # Input order is ascending canonical ID. Stable sort is the reference.
        order = torch.argsort(r, descending=True, stable=True)
        hard = torch.zeros_like(r).scatter_(0, order[:B], 1.0)
        if not training:
            return hard
        lo, hi = r.min() - 40.0 * tau, r.max() + 40.0 * tau
        for _ in range(n_steps):
            b = (lo + hi) * 0.5
            mass = torch.sigmoid((r - b) / tau).sum(dtype=torch.float64)
            # Raising the threshold decreases the mass.
            lo, hi = torch.where(mass > B, b, lo), torch.where(mass > B, hi, b)
        s = torch.sigmoid((r - (lo + hi) * 0.5) / tau)
        a = s * (1.0 - s)
        p = a / a.sum().clamp_min(torch.finfo(a.dtype).tiny)
    # Reinsert the implicit threshold derivative, with zero forward correction.
    center = (p * r).sum()
    diff = (r - r.detach()) - (center - center.detach())
    soft = s + (a / tau) * diff
    return hard + (soft - soft.detach())
```

- Keep the stable full sort as the deterministic reference. For large graphs use a global boundary score from a selection kernel, accept every score above the boundary and resolve any remaining ties in canonical ID order. Do not call independent top-$B$ operations per minibatch. For chunked scoring use global reductions for mass, threshold, hard selection and backward centering. Include their cost.
- Track the soft mass residual, the count of unsaturated gates, the mean and maximum scorer gradient, and selected-set Jaccard overlap between epochs. Very low $\tau$ can saturate the sigmoid. Start with $\tau=1.0$, decay geometrically toward 0.3 and allow a fixed-temperature override. Scaling all perturbed scores after adding noise changes surrogate sharpness only. Disable noise explicitly at evaluation.
- For $B=0$, use a self-loop-only classifier and report zero retained edges. For $B=m$, use the full graph. Skip edge learning in either case. If $m=0$, present the retention fraction as undefined. A requested structural term with no support needs an explicit unavailable status.
- Optional comparator for SGS-style global sampling without replacement uses **one** Gumbel per candidate, $r_e=\log w_e+g_e$ with positive weights, then top $B$. The two-Gumbel binary version above uses logistic perturbations and has a different subset distribution. Record the decoder choice. Do not repeatedly sample a single categorical softmax with replacement and deduplicate. That can undershoot the budget.

Relevant derivations include [Gumbel-Softmax](https://arxiv.org/abs/1611.01144), [Gumbel-Top-k](https://proceedings.mlr.press/v97/kool19a.html) and [reparameterizable subset sampling](https://ijcai.org/proceedings/2019/544). The combined decoder above is the proposed implementation.

### Keep a differentiable path through every candidate

During training, keep the sparse COO list of **all original edges**. For canonical endpoint arrays $u,v$ expand to directed arrays $[u,v]$, $[v,u]$, with weights $[z,z]$. Add exactly one unit self-loop per node for message passing only. With positive input edge weights $w_e$, use $z_e w_e$ for propagation only if the same policy is applied to all methods. Compute unweighted structural statistics from $z$ unless weighted metrics were explicitly selected.

Recompute normalization after every draw. For unit base edge weights use

$$
\hat d_i=1+\sum_{e\ni i} z_e,\qquad
H'_i=\frac{H_i W}{\hat d_i}+\sum_{j\in N(i)}
      \frac{z_{ij}H_jW}{\sqrt{\hat d_i\hat d_j}} .
$$

Use COO scatter/index-add or [GCNConv](https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.nn.conv.GCNConv.html) with `edge_weight`, `cached=False` and one consistent owner for self-loops and normalization. Keep gradients through the degree calculation. A cached normalized adjacency can silently reuse a previous mask. Boolean slicing, rebuilding an unweighted graph, or invoking a sparse kernel that prunes zeros before propagation can sever gradients. Standard attention and mean-aggregation layers may include zero-weight candidates in their denominators. Support another backbone only after verifying its zero-weight behavior against a physically sliced graph. Evaluate and export using only the selected edges and identical loop and normalization rules.

### Training, selection and export

1. Save the graph, split, group and canonical edge fingerprints. Use separate RNG streams for data generation, splits, initialization, decoder sampling and dropout. Bind group bins from the original graph before optimization. A training split with missing required groups or outcomes cannot support some group losses. Refuse unsupported active losses or require a documented alternative aggregation. Avoid silently adding zero.
2. For an initial preset try Adam with learning rate 0.003, weight decay $5\times10^{-4}$, dropout 0.3 on hidden nodes, width 64, 200 epochs and 30 validation checks of patience. Treat these as tunable starting points. Expose the budget and each loss weight independently. Include a pure CE control.
3. Run encoder → edge logits → gate → weighted classifier. Use cross-entropy on training labels plus enabled *soft* prediction gaps, group CE deviation and structural retention. For example, with a subset of weights enabled,

   $$
   L=w_{\rm CE}L_{\rm CE}+w_{\rm DP}\widetilde\Delta_{\rm DP}
     +w_{\rm EOpp}\widetilde\Delta_{\rm EOpp}
     +w_{\rm FS}L_{\rm FS\_CE}+w_{\rm ret}L_{\rm retention}.
   $$

   Compute a group CE term by reducing per-node CE from one shared graph forward pass. Evaluate group performance on the original split masks. Removing other groups' nodes would change their neighborhoods. Use group support counts and the canonical metric registry. The group CE term in [FS-GNN §3.2.2, Eq. 3](https://doi.org/10.1016/j.neucom.2025.130641) is separate from the paper's ΔSP and ΔEO evaluation gaps. Statistical parity and demographic parity identify the same gap. Never sum their aliases twice.
4. Take one joint backward and optimizer step for scorer and classifier. Record loss components, mask size, gradients and timings. In debug mode fail on nonfinite active losses and report which term and group caused the failure. A purely structural run with zero predictive loss needs a separately trained classifier if accuracy is to be interpreted.
5. In evaluation mode, recompute deterministic top-$B$ and run the physical sparse graph. Select on **validation** utility and hard fairness only. If a validation accuracy floor is requested, first restrict to feasible checkpoints, then minimize weighted fairness discrepancy, then prefer higher accuracy, then earlier epoch. Return `infeasible` and the best attainable validation accuracy when none qualify. Never relax the constraint silently. The floor certifies validation performance only. For sweeps retain nondominated validation points at each budget, then lock all selections before evaluating the test split.
6. Persist selected edge IDs, endpoint table, original node IDs and features or a fingerprinted feature reference, graph policy, model parameters, epoch and deterministic logits. Re-load the artifact and reproduce decisions without sampling. A fixed graph can subsequently serve the classifier without recomputing the encoder. Measure the cost of constructing this graph separately from repeated classifier inference. Report validation during training and test only after model selection.
7. Run two comparisons. First compare each deployed end-to-end model. Then freeze each method's graph and fit the same fresh classifier under matched seeds, splits, training objectives, search budgets and stopping rules. This second comparison isolates topology from classifier co-adaptation. Include a full-graph classifier trained with the same fairness loss.

### Required sparsification comparators in both interfaces

All filters below act on existing edges. Keep the feature transform independent of validation/test labels, remove the designated sensitive columns by default, and log ties, clipping, fill counts, achieved budget and connected component counts. A zero feature norm gives similarity zero. Fallback to an explicitly selected common structural feature vector when attributes are absent.

| Method ID | Construction | Complexity before classifier training |
|---|---|---|
| `full` | Keep all original edges. Display achieved budget 100% and mark this as an unconstrained reference. | $O(n+m)$ for materialization. |
| `random` | Uniform sample without replacement of $B$ canonical IDs using an independently seeded permutation. Hold the mask fixed for classifier training. | $O(m)$ with a linear shuffle implementation. Report any sort-based implementation separately. |
| `knn` | Rank existing neighbors by increasing Euclidean distance, ties by canonical ID, for a user-controlled $k$. Take the union of endpoint top-$k$ proposals. If too many, rank proposed edges by smaller distance, then ID. If too few, fill remaining edges in the same order. Expose strict native k-NN as a separate unbudgeted mode if desired. | $O((n+m)f+\sum_v d_v\log(d_v+1)+m\log m)$ with $f$ input features and reference sorting. No all-pairs similarity matrix. |
| `mst` | Kruskal minimum spanning forest using Euclidean feature distance or declared edge costs. For $c$ input components the forest has $n-c$ edges. For $B\ge n-c$ fill with the lowest-cost remaining edges. For $B<n-c$, report infeasible connectivity. The reference demo returns the first $B$ forest edges under a truncated-Kruskal label with no connectivity claim. A strict MST mode must reject this request. | $O((n+m)f+m\log m+m\alpha(n))$ including sorting and union–find. State CPU work when the chosen backend is CPU. |
| `learned` | The exact-budget model above. Compare CE only, CE + predictive fairness, CE + retention, and the combined loss. | See below. |

A budget-adjusted k-NN output can violate a per-node $k$ target. Render the result as **k-NN + budget adjustment**. Likewise show **MST + fill** when applicable. For synthetic demonstrations show an original-edge ranking trace and the actual classifier training epochs for fixed methods. Fixed construction has no learned selection epochs. Reserve the FS-GNN name for a validated reproduction that also handles parameter masks, iterative pruning and retraining. An edge-only model with its CE loss is an ablation.

### Sparse path cost and verification

Let $L$ count dense-width graph layers across encoder and classifier, $h$ be their width, $h_e$ the hidden width of the edge MLP, $f$ input feature width and $J$ bisection iterations. A reference full-batch epoch with bounded classes and group counts costs

$$
O\big(nfh+L(nh^2+mh)+mhh_e+m\log m+Jm\big)
$$

plus requested structural losses, validation, recording and preprocessing. The global sort gives the $m\log m$ term. This estimate assumes a single hidden edge layer, a sparse input graph and no dense all-pairs operations. Count $T$ training epochs separately. Inference on a saved graph with $L_c$ classifier layers costs $O(nfh+L_c(nh^2+Bh))$. The reference training procedure still touches all $m$ candidates. It provides **no automatic training-time saving** from a small $B$.

A naïve implementation can allocate $O(m(h+h_e))$ edge features and $O(Lmh)$ stored messages. Prefer supported fused sparse operations with edge-weight backward or checkpointed edge blocks that recompute messages and scores. Chunking forward computations while autograd retains all intermediate blocks may leave peak memory unchanged. Count raw features, indices, optimizer states, and temporary sorting buffers in the memory report. Benchmark optimized variants for forward and gradient agreement against the full reference.

Required unit checks include the following.

- Test budgets $0,1,m-1,m$, ties, duplicate input arcs, reversed endpoints, isolated vertices and disconnected inputs. Validate deterministic top-$B$ replay and no invented edges. For Karate with 78 undirected non-loop edges, $\delta=0.3$ yields 23 edges, fewer than the 33 needed by a connected spanning tree.
- On a tiny asymmetric graph and nonsaturated soft scores, use a nonconstant incoming vector and fixed noise. Compare the analytic surrogate gradient to central differences of the *soft*, re-solved threshold gate in float64. Check that the gradient sums to approximately zero under a common logit shift. Expect some unselected edges to receive a nonzero derivative. The discrete top-$B$ mask has zero finite differences away from boundaries and is the wrong reference.
- With dropout off, compare logits from full COO plus zero weights and physically filtered COO on the same hard mask. Verify that changing the mask changes normalization. Confirm real loss gradients reach the scorer. A test of the sum of gates alone is invalid because its value is constrained to $B$.
- Flip held-out test labels and verify that the selected graph and checkpoint do not change. For an end-to-end test, train to completion at two budgets using one synthetic dataset, replay the recorded final masks and verify every reported structural and predictive statistic independently.

## Supervised graph partitioning

### What is supervised here?

The objective is to return **K balanced, vertex-disjoint, induced subgraphs**. No node classification labels enter the partition objective. A partitioner can be trained directly from structural discrepancies, or it can also imitate a teacher. Only the latter contains explicit supervised targets. The default paper experiment should run both and include the teacher itself as a baseline.

| Mode | Signal | Required comparison |
|---|---|---|
| `direct` | Differentiate the structural objective using a continuous surrogate | Same model, pseudo-label loss off |
| `teacher` | Learn edge co-membership from an improved feasible assignment, plus the structural objective | Teacher alone, learned model without teacher, matched refinement |
| `teacher_only` | Learn edge co-membership and train the assignment decoder with a compatible imitation loss | Checks what direct fairness optimization adds |
| `frozen_transfer` | Train on separate graphs, freeze all parameters, run once on unseen graphs | Compare one-shot quality and runtime without fitting the target |

The reference supports the first two. An LDG seed with a few sampled swaps is a weak teacher. It can encode poor fairness. Measure its score before treating it as supervision. In production, first run several seeds and measure their hard objectives, keep the best feasible candidate, and store its provenance. For each canonical edge e=(u,v) generate a binary target t_e indicating whether the teacher put its endpoints together. This target is invariant to permutations of partition identifiers. Never apply raw node-ID cross-entropy to inconsistent part labels. To use several good teachers, average their co-membership indicators after weighting by solution quality. Keep generator time, group definitions, graph ID, seed, K, capacities and weights in the cache key.

### Step 1. Fix the question and the feasible set

Use n original vertices, m undirected edges and K nonempty parts, 2 ≤ K ≤ n. Use sizes q_j equal to floor(n/K) plus one in the first n mod K slots. For custom targets require feasible integer capacities summing to n. Use separate unweighted counts for node size, group composition, edge count and edge composition. The reference enforces only vertex capacities exactly. All other objectives are soft. If a graph has fewer edges than K, at least one block has no edge. If it has fewer than K vertices from a group, every block cannot contain that group. Detect these cases before tuning. Record feasibility flags and evaluate the best feasible compromise.

Let P be an n by K binary matrix with one 1 per row and column sums q. The internal edge indicator for part j and the total retained mask are

$$
b_{ej}=P_{uj}P_{vj},\quad z_e=\sum_j b_{ej},
\quad m_j=\sum_e b_{ej},\quad
\mathrm{cut}=1-\frac{\sum_j m_j}{m}.
$$

Compute only on the m original pairs, in blocks if needed. Retain every internal edge. A low learned score does not delete an internal edge. Store the cut edge IDs too. Verify `kept + cut_count == m` and `sum(d_internal) == 2*kept`. No objective implies that a part is connected. Count components and new isolates explicitly. If strict connectivity is requested, add a constrained solver or mark infeasible. A cut penalty is insufficient for a connectivity guarantee.

### Step 2. Build optional supervision once per graph and configuration

1. Construct an exact-capacity LDG seed using an independent seed stream. For production also consider stratified and repaired METIS seeds. Keep the best feasible solution under the configured graph objective.
2. Draw pairs of vertices from different parts, or use quota-preserving swaps when quotas are hard. In the reference a fixed number of uniformly sampled distinct-node pairs includes occasional same-part no-ops. Score each feasible swap by the change in the exact loss, accept strict improvements and save the best assignment. Only teacher generation uses this discrete local search. Store accepted and attempted counts independently.
3. Generate t from the best teacher. Use a binary cross-entropy with logits on the **unperturbed symmetric edge scores**. Start with λ_teacher=.2 and report positive/negative rates. An imbalanced edge target may need explicitly recorded class weighting. Avoid overlap between graph-level training and transfer test graphs.
4. Measure teacher objective before and after refinement. If the learned model merely reconstructs an equally good partition more slowly on a single graph, claim no improvement. Include teacher time in one-shot comparisons. Only report amortized costs when a frozen checkpoint works on new graphs.

### Step 3. Score edges and predict a soft assignment

- Compute features from fixed X plus log(1+degree), local clustering, optionally coreness or supervised-free positional features. The reference uses eight seeded, fixed random coordinates per node to break symmetry. Such coordinates can enable memorization. Remove or replace them for transfer and test sensitivity to node permutation and random relabeling.
- Obtain hidden states H with a shallow neighborhood encoder. Use an endpoint-symmetric MLP, with absolute difference and elementwise product, producing a scalar logit ℓ_e and positive affinity w_e = sigmoid(ℓ_e). In the shared implementation expose a common scorer with optional structural feature projection. Learn new weights per task unless a joint checkpoint is explicitly trained.
- Construct weighted messages per node. For example, take the node embedding plus the sum of w_uv times neighbor embeddings, divided by one plus the sum of incident w_uv. Concatenate the original and aggregated embeddings and apply a small MLP to obtain n by K assignment logits. This route makes the task loss depend on the edge scorer. Merely logging an edge probability or supplying it to a nondifferentiable external solver cannot train the edge scorer by backpropagation.
- A fixed K-way output layer requires a checkpoint per K. An extension for variable K can score each node against K learned or graph-derived part prototypes, sharing the scoring function. Benchmark on unseen K. Do not claim that changing a slider reuses a model trained at a different K.
- Run log-space Sinkhorn updates on assignment logits divided by temperature. Alternate row normalization to mass 1 and column normalization to mass q_j. Start with 15 iterations in FP32 plus a final row normalization. Monitor maximum row and column errors. Use finite clamps, positive q_j and temperature. Sinkhorn encourages soft balance, with hard capacity handled below. The reference adds small Gaussian logit jitter during optimization and evaluates a deterministic final candidate.

### Step 4. Round to a valid assignment on the GPU

Use the following parallel preference-round decoder for the first correct implementation. Run it outside autograd. Stable sorting provides deterministic tie rules with canonical indexing.

```text
prefs = stable_descending_argsort(Q, axis=part)
free = integer_capacities.clone()
owner = vector(n, fill=-1)
for rank in 0..K-1:
    j[v] = prefs[v, rank] for each unassigned v
    sort active proposals by (j[v], -Q[v,j[v]], v)
    compute zero-based ranks within each destination from segment offsets
    accept proposals with rank_in_segment < free[j[v]]
    write owner for winners and subtract destination counts from free
assert all assigned and free == 0
hard = one_hot(owner, K)
P_st = hard + (Q - Q.detach())
```

Every rejected proposal targeted a part that filled at that round or was already full. Unassigned vertices try all parts. A vertex left unassigned after K rounds would imply all capacities were already consumed, contradicting total capacity n. This establishes feasibility for unrestricted membership and exact positive capacities. It gives no optimality guarantee. With forbidden assignments, group quotas or joint resource constraints, use a feasible matching or flow solver and a failure status. The proof no longer applies.

Using a soft-only assignment admits a degenerate solution. If every vertex has the same fractional membership, every part appears perfectly representative. Score the actual rounded graph each epoch and choose a hard assignment. Use the straight-through derivative only for optimization. For inference use labels directly.

### Step 5. Recompute the four local discrepancies

For each j compute the following on the original topology restricted to owner j. Use graph-global reference distributions computed once. All distances are smaller-is-better.

| Term | Definition | Implementation detail |
|---|---|---|
| Node composition N_j | TV between original group proportions and group proportions in j | Scatter node weights into group × part buckets. Optionally concatenate structural strata or community IDs defined before the cut. |
| Edge composition E_j | TV between original unordered group-pair frequencies and internal group-pair frequencies in j | Each edge counted once. For two groups the types are 00, 01, 11. A part with zero internal edges gets penalty 1 and a separate undefined flag. |
| Degree D_j | W₁ between normalized internal degree d'_v / max(q_j−1,1) in j and original d_v / max(n−1,1) | Include zero degrees. Use identical support [0,1]. This compares fractions of possible neighbors. |
| Clustering C_j | W₁ between distributions of local clustering coefficients in j and the original graph | For fewer than two neighbors assign zero and report the fraction of such vertices separately. Use each vertex once. |

TV(p,q) is half the sum of absolute cell differences. W₁ on the real line is the integral of the absolute difference between cumulative distributions. For an exact empirical implementation, sort the union of the values, attach positive mass 1/q_j to each node in part j and negative mass 1/n to every original reference value, compute cumulative signed mass, and sum its absolute value times the next support interval. Repeated coordinates create zero-width intervals. Sorting is piecewise differentiable, with subgradient conventions at ties. Use independent CPU evaluation to verify the hard results.

Degree scaling is a research choice. For uniform balanced random assignment the conditional expectation of internal degree is d_v(q_j−1)/(n−1). This preserves expected normalized degree, not the full distribution. Degree-normalization penalizes retaining dense communities at high edge-retention levels. Its numerical range can become tiny on large sparse graphs. Also report raw mean degree, the full distribution of d'_v/d_v, and an alternative such as a clipped log-degree histogram at a matched retention target. Calibrate scales using a fixed training-graph or baseline reference, then freeze them. Avoid rescaling each candidate by its own quality. Compare objectives at matched cuts to reveal any conflict with density preservation.

Compute clustering exactly on small graphs. Enumerate each original triangle (a,b,c) once via sorted neighbor intersections. It survives when all three memberships agree. Under the straight-through estimator use sum_j P_aj P_bj P_cj, then scatter one triangle to each of a,b,c. The local coefficient is 2t'_v divided by d'_v(d'_v−1) for d'_v≥2. Account for the hard zero branch at low degree. A stable auxiliary wedge loss may help if this branch yields too little signal. If approximating via wedge samples, distinguish the pooled closed-wedge ratio (transitivity) from the mean or distribution of local clustering. Specify the sampling population, probability correction, zero-support rule, independent verification sample and confidence interval.

### Step 6. Combine objectives and select a solution

For any part-wise metric x define Aγ(x) = (1−γ) mean_j x_j + γ max_j x_j. In the reference, each property has its own worst partition. Different properties may attain their maximum at different parts. A separate extension aggregates a weighted per-part score first, then takes the maximum. Record the aggregation convention because these are different objectives.

$$
J(P)=w_N A_\gamma(N)+w_E A_\gamma(E)+w_D A_\gamma(D)+w_C A_\gamma(C)
+w_R F_R + w_{\mathrm{cut}}\,\mathrm{cut}.
$$

$$
L_{\rm fit}=J(P_{\rm st})+\lambda_{\rm teacher}
\,\mathrm{BCEWithLogits}(\ell,t).
$$

Rank hard assignments by J, excluding the teacher imitation term. Size is exact, so a size penalty on the hard output is unnecessary. If the training probabilities need additional stabilization, add a residual penalty before rounding. Keep model selection independent of visualization frequency. Report all unweighted terms, per-part values, raw native counts and applied weights.

**Production controls.** Keep these distinct from the six reference weights. Allow an independent edge-count balance term, e.g. TV between shares m_j/sum m_j and target shares q_j/n. This differs from edge-type composition. Also offer fixed quotas for node group counts, degree strata, allowed imbalance, maximum cut, minimum retention, min/max per-group retention, initial-isolate policy, optional motif frequencies and component penalties. Save exact definitions. For cap-constrained objectives, only rank solutions satisfying all hard constraints. If none qualify, report the smallest observed violation and mark the run infeasible. Classify an unproven search failure as `no_feasible_candidate_found` to distinguish it from a proven impossibility.

```python
# Pseudocode for production. All tensor reductions use the selected device.
stats = prepare_reference(graph, group_spec, metric_spec)
capacity = make_integer_targets(graph.n, K, ratios)
teacher = build_teacher_once(graph, stats, config) if use_teacher else None
for epoch in range(epochs):
    optimizer.zero_grad(set_to_none=True)
    H, edge_logits = scorer(graph, X, config)
    U = assignment_head(H, graph.endpoints, edge_logits.sigmoid(), K)
    Q = sinkhorn(U + training_noise(epoch), capacity, tau, rounds)
    owner = preference_round(Q.detach(), capacity)
    P = one_hot(owner, K).float() + (Q - Q.detach())
    J, audit = induced_objective(graph, P, stats, config)
    loss = J + (teacher_weight * bce(edge_logits, teacher) if use_teacher else 0)
    validate_finite(loss)
    loss.backward()
    report_gradient_norms_and_clip()
    save_candidate_if_better(owner, J, model_state_before_update=True)
    optimizer.step()
    publish_event(epoch, audit, owner)
evaluate_noise_free_candidate()
verify_best_with_independent_hard_evaluator()
export_assignments_edges_and_diagnostics()
```

Record both the best observed assignment, which can depend on training noise, and the deterministic output of the saved weights. If claiming model inference quality, select only deterministic validation candidates evaluated on the frozen model. A fitted assignment alone is a transductive solution. Replaying recorded assignments is different from rerunning a trained model.

## Cost of the learned partitioner

Let n,m be vertices and unique undirected edges, f input width, h hidden width, h_e edge hidden width, L graph layers, K parts, I normalization iterations, T optimizer epochs, t enumerated triangles, s teacher swap attempts and G observed groups. Assume a constant number of group dimensions unless stated. Times describe work, not parallel span. Include device conversions, memory traffic and synchronizations in measurements.

| Component | Work | Peak intermediate storage, ignoring constants |
|---|---|---|
| CSR and reference features | O(n+m) after canonicalization. Sorting unsorted inputs adds O(m log m). | O(n+m) plus X |
| Triangle list, one time | With hash neighbor sets, expected O(Σ_(u,v) min(d_u,d_v)) for intersections, plus sorting of the chosen lists and output | O(n+m+t). Dense inputs can have Θ(n³) triangles. |
| GNN encoder, edge scorer, weighted decoder | O(nfh + L(nh²+mh) + m h h_e + nhK) | O(nh + m(h+h_e) + nK) before layer retention. Materializing per-edge messages can dominate. |
| Log-Sinkhorn | O(I n K) | O(nK) forward working space, up to O(I nK) if autograd stores every iteration |
| Exact preference rounding | O(nK log K + K n log n) using stable comparison sorts, K rounds | O(nK) |
| Membership, edge types, degree and retained triangles | O((m+t)K + nK + G²K) in the reference | O((n+m+t)K + G²K) if fully materialized |
| Exact W₁ for two properties | O(n log n + nK) using common sorts across parts | O(nK) |
| Hard audit from integer owners | O(n+m+t) for counts, plus O(n log n) for per-part distribution comparisons with suitable cached reference CDFs or binned approximations | O(n+m+t) plus histograms |
| LDG teacher and swaps | O(m+nK + (s+1) C_eval) with full rescoring | One candidate at a time plus evaluation buffers |

The reference's C_eval includes the K-wide membership and exact distribution reductions. For an auditable independent evaluator, a simple repeated merge against n original values costs O(nK) in addition to sorting. A precomputed reference quantile integral permits one binary search or constant-time prefix query per local quantile interval. For equal empirical reference masses and uniform node weights, integrate the absolute reference quantile difference over each local order-statistic interval by splitting at the local value's rank.

Let C_net, C_round and C_eval denote the matching rows. A one-graph fit costs

$$
C_{\rm prep}+C_{\rm teacher}
+O\big(T[C_{\rm net}+InK+C_{\rm round}+C_{\rm eval}]\big)
+C_{\rm final}.
$$

Backward propagation through the differentiable parts adds a constant factor for these fixed operators. A frozen forward solve omits T and the teacher and still pays for features, scoring, normalization, rounding and any requested audit. Reading an existing assignment is O(n), and rebuilding its edge mask costs O(m). Those three timings answer different questions. For fixed widths, full-sorting costs, triangle work and K-wide buffers remain. The present implementation has no general linear-time guarantee.

**Decision rule.** Use METIS as the default speed and cut control. Use stratified baselines to see the benefit of original-group balancing. Compare the learned method on the quality–cut frontier at identical capacities and graph definitions. Account for extra computation with a matched-time local search and an explicit no-teacher ablation. The reason to invest in learning is a measurable additional reduction in induced structural disparities or transfer to new graphs at an acceptable cost.

## Partitioning baselines and timing protocol

A fair comparison asks how representative the **worst induced part** can be at a given edge cut and size tolerance. Standard METIS coarsens the graph, computes an initial partition, then projects and refines the assignment at finer levels. It can minimize cuts while balancing several **fixed** vertex weights. A vertex of original degree 30 contributes the same input weight whether it keeps 3 neighbors or 25. The proposed method can measure the internal degree after the cut and optimize the distribution of those degrees. That extra computation is the point of the comparison. There is no reason to assume the neural method wins on runtime or cuts.

### Adapter contract

Expose methods through one backend registry used by the CLI and the visual app. Support these identifiers or documented aliases. All adapters accept the same canonical simple undirected graph, original node order, split-independent attributes, seed, K, integer target capacities, allowed imbalance and timeout. Return one integer label per original vertex and a record of actual parameters, device, native objective, timings, violations, backend version and status. Support isolates. Recompute metrics on the original edges. The hard assignment determines whether an edge survives.

| Method | Purpose | Time for the indicated implementation, before common evaluation |
|---|---|---|
| `random_balanced` | Size-only control | O(n) Fisher–Yates shuffle and assignment, O(n log n) if implemented by sorting random keys |
| `stratified_random` | Balance original structural classes | O(n + BK) with bucketed strata and predetermined quotas, plus O(n log n) if computing rank-based strata |
| `ldg`, `stratified_ldg` | Greedily retain neighbors subject to capacity | O(R(m + nK + BK)) for R streams, scanning K choices per vertex. B = 1 for plain LDG |
| `fennel` | Trade off internal edges against convex load penalties | O(m + nK) for one all-block scan per vertex |
| `metis` | Multilevel direct K-way cut baseline | Classic model O(n + m + K log K) for geometric coarsening and bounded refinement. Often summarized as near-linear for moderate K |
| `metis_rb` | Multilevel recursive bisection | O((n + m) log K) in the classic balanced-recursion model |
| `metis_multi` | Balance multiple fixed vertex weights during cut minimization | Reading a dense B-column weight table costs O(nB). Measure solver cost for each B, tolerance and refinement profile |
| `fair_swap` | Test if classical local search on the same fairness objective suffices | O(J · C_eval) for J full-rescore swap proposals plus initialization. C_eval includes every enabled metric |
| `gap_style` | Learned cut and size control | Per epoch, encoder cost + O(nhK + mK + nK) for width h, K-way head and normalized-cut surrogate. Add decoding separately |
| `kahip` (optional) | Additional multilevel cut baseline | Profile the named KaFFPa preset, seed, thread count and time limit. Presets have different search costs |

Here n counts vertices, m counts undirected edges once and B counts active strata or constraints for the corresponding row. The METIS estimates follow the [Karypis–Kumar analysis, §4](https://www.cs.albany.edu/~petko/classes/FALL14.CSI660/papers/3_metis.pdf) with vertex work included for isolates. They depend on implementation choices and library options. Record the number of initializations and refinement passes. A direct K-way implementation and a binary recursion have different scaling. Ordinary label-based cut, count and internal-degree evaluation takes O(n + m) after assignment. Sorting distributions, computing exact motifs, multiple trials, conversion, model fitting and rendering have separate costs.

### Implement the controls

1. **Capacity and stratum generation.** For equal sizes, give part j capacity `n // K + int(j < n % K)` for zero-based j. For an arbitrary positive share vector summing to one, use floor quotas and distribute residuals to the largest fractional remainders, with stable ID ties. Reject zero capacity. For equal targets and disjoint strata, sort stratum IDs, shuffle the vertices within each stratum, and continue a single cyclic assignment counter across all strata. This produces exactly the requested capacities and per-stratum counts differing by at most one. The resulting block-by-stratum counts are also feasible hard quotas for stratified LDG. For nonuniform targets use a transportation table. Start from floor(count[stratum] × capacity[part] / n), then route each residual unit across a bipartite network with residual row/column demands and capacity 1 on positive fractional cells. Charge the flow computation separately. Choose strata from fixed original-degree bins, original structural roles, observed groups or their intersections. Disclose empty and rare cells. Never derive strata from test labels.
2. **LDG and stratified LDG.** Use a seeded fixed vertex order. Maintain the latest neighbor assignments and separate counters for this pass. For vertex v in stratum b, let a_j count neighbors currently assigned to j, x[j,b] count assignments made in this pass, and C[j,b] be the quota. Mask all full or zero-quota choices before division. Maximize `a_j * (1 - x[j,b] / C[j,b])` among eligible parts. Break ties by lower fractional load then a seeded, persistent part order. Use one stratum for plain LDG. On subsequent passes reuse previous assignments for unseen neighbors and reset pass counters. Include 1 and 5 passes as distinct runs. Exact integer quotas are a documented adaptation of [Nishimura and Ugander, §4, Eq. 8](https://jugander.github.io/papers/kdd13-restream.pdf). This sequential reference needs O(n + BK) state beyond the graph. Avoid one CPU–GPU synchronization per vertex.
3. **FENNEL.** For uniform targets use the [derivative score in the original paper, §4](https://tsourakakis.com/wp-content/uploads/2024/01/fennel-wsdm.pdf). Maximize `a_j - alpha * gamma * load[j] ** (gamma - 1)`, with `gamma = 1.5` and `alpha = m * K ** (gamma - 1) / n ** gamma` as a starting point. Exclude full parts in the capacity-constrained variant and label it explicitly. The unmodified soft penalty alone does not enforce exact sizes. Log ordering and tie policy.
4. **Classical fairness control.** Start `fair_swap` from stratified random or a feasible size-repaired METIS output. Propose seeded cross-part pairs, swap their assignments, and accept strict improvements in the same configured **hard** objective used to rank the learned outputs. For mandatory stratum quotas, swap vertices from the same stratum. Verify other hard constraints. Fix J or wall time and log proposals, accepted swaps and objective trace. Start with a full rescore on tiny graphs. For speed cache the internal degree of each endpoint and neighbor, edge-type counts and per-part histograms. Check incremental deltas against full recomputation after every accepted move in tests. Triangle-sensitive deltas require incident-triangle updates. Include a matched refinement budget for learned and classical assignments.
5. **Learned control.** A [GAP-style loss, Eqs. 7–9](https://arxiv.org/pdf/1903.00614) uses soft node memberships Q. With both directions of each edge, sum over j the ratio `sum_(u,v) Q[u,j]*(1-Q[v,j]) / (sum_u degree[u]*Q[u,j] + eps)`, plus a size penalty `sum_j (sum_v Q[v,j] - capacity[j])**2`. Balance on the pre-projection probabilities if the final decoder already fixes each column sum. Match the proposed encoder, training budget and hard decoder. Report this as a matched architectural control unless reproducing the full published setup. Also run the full fairness objective with the learned edge weights fixed at one. This separates the effect of edge scoring from the effect of the loss.
6. **Optional KaHIP.** Use a real [KaFFPa backend](https://github.com/KaHIP/KaHIP), pin the executable or binding and record the actual preset. Convert the imbalance unit according to the installed interface. Register it as unavailable with setup instructions when absent.

### Real METIS integration

Use a tested [PyMetis](https://documen.tician.de/pymetis/functionality.html) build with the `CSRAdjacency` API, introduced in 2025.2. Pin the resolved dependency in the repository lockfile. Standard [METIS](https://github.com/KarypisLab/METIS) runs on the CPU even in CUDA-enabled runs. Convert once to zero-based, symmetric, duplicate-free, loop-free CSR with sorted rows and n + 1 offsets. Include both directions, exactly 2m indices. Check index and cumulative weight ranges **before** casting. For a graph beyond 32-bit indexing require a compatible 64-bit backend. Skip unsupported input with an explicit reason.

```python
# Illustrative adapter for unweighted graphs. indptr and indices are validated host arrays.
import numpy as np
import pymetis

def metis_labels(indptr, indices, k, seed, recursive=False, ufactor=30):
    dtype = pymetis.zero_copy_dtype()
    if max(len(indptr) - 1, len(indices)) > np.iinfo(dtype).max:
        raise OverflowError("METIS index width too small")
    csr = pymetis.CSRAdjacency(
        np.ascontiguousarray(indptr, dtype=dtype),
        np.ascontiguousarray(indices, dtype=dtype),
    )
    opts = pymetis.Options(seed=int(seed), ncuts=1, niter=10, ufactor=ufactor)
    cut, membership = pymetis.part_graph(
        k, adjacency=csr, recursive=recursive, options=opts,
    )
    return int(cut), np.asarray(membership, dtype=np.int64)
```

Set `recursive=False` explicitly for direct K-way and `True` for recursive bisection. For nonuniform shares pass normalized `tpwgts` to a supported wrapper. An example direct K-way `ufactor=30` requests approximately 3% imbalance. Record the actual integer loads, particularly on tiny graphs. Validate label count and range, nonempty parts and native unweighted cut against the independent evaluator. A native label vector can miss exact integer capacities. Retain the raw result with violations. For a second clearly named `+repair` variant, move vertices from overloaded to deficient parts. Among feasible moves prioritize the smallest increase in cut, `neighbors_in_source - neighbors_in_destination`, then stable IDs. Recompute affected counts. Cap repair runtime and charge it separately. On equal-sized targets assign the larger capacities to the largest raw parts first to avoid moves due solely to label permutation. A size-only repair may violate other constraints, so recheck all of them.

For a genuine multi-constraint control, use `METIS_PartGraphKway` with explicit `ncon` or the [official gpmetis format, §§4–5](https://raw.githubusercontent.com/KarypisLab/METIS/master/manual/manual.pdf). A portable reference is a temporary file starting with `n m 010 ncon`, followed by n rows of nonnegative integer vertex weights and **one-based** neighbor IDs. Include a constant-one column for size and selected one-hot columns for original degree bins or observed groups. Drop empty columns, record them, and check indivisible rare groups against integer tolerances. For example, invoke `gpmetis -ptype=kway -objtype=cut -seed=7 -ufactor=30 graph.metis 4` in a per-run temporary directory through an argument array. Parse `graph.metis.part.4` as n zero-based labels. Use per-constraint tolerances when needed. Do not pass a flattened multi-column array to a binding without verified `ncon` support, or pass a single scalar degree as a substitute for a distribution.

### Benchmark, trace and failure rules

- Use the same graph hash, K, capacity policy, target definitions, evaluation bins, available attributes, computation budget for postprocessing and seed list. Report strict-feasibility and native-tolerance comparisons separately. Surface infeasibility and empties alongside metrics. A zero-edge block must never receive a perfect edge-type score.
- Default to at least five seeds for research comparisons. Publish per-seed rows, median, dispersion and paired differences. Plot worst-part structural error against cut fraction across tolerances and fairness weights. Compare methods at matched feasibility and overlapping cut ranges. A lower discrepancy obtained by discarding most edges is a trade-off.
- Time dataset loading, preprocessing, host/device conversion, fitting, cold and warm inference, decoding, postprocessing, metrics and exports separately. Synchronize CUDA around measured intervals. Include host wall time, CPU peak resident memory, peak allocated and reserved GPU memory, hardware, CPU thread count and repeat count. Repeat short timings after warm-up. For fitting on each target graph include all optimization steps in the one-shot cost. Amortize training only across genuinely unseen graphs accepted by a frozen model.
- A single native METIS call normally exposes a final assignment only. Emit real start, conversion, solve, evaluation and final events. Use an indeterminate solve indicator. Animate actual streaming passes, accepted swaps and learned epochs. Never simulate solver iterations. Missing native dependencies must yield an unavailable status in the UI and an actionable error on explicit CLI selection. Do not substitute another partitioner.
- Regression cases include a 6-cycle with two contiguous groups of 3 (cut 2, retained 4), a 6-node star split 3+3 (cut 3, one edgeless block), K that does not divide n, isolates and a stratum smaller than K. Check invariance under relabeling of parts, identical evaluation from CLI and replay, and raw vs repaired assignments stored separately.

## Production interfaces and replay

These requirements apply to the target repository. The companion implements a subset listed in the runbook. Do not assume its toy backend has large-graph, transfer or checkpoint support.

### Module boundaries

| Responsibility | Required contract |
|---|---|
| Config and registry | One typed schema, versioned, strict about unknown fields. Resolve defaults → experiment file → explicit CLI overrides. A browser request serializes the same values. |
| Dataset | `GraphBundle` owns ID maps, edge ordering, node arrays, optional labels, group masks, immutable metric reference and reproducibility hashes. |
| Edge scorer | `score_edges(bundle, context, edge_block) -> logits[m_block]`. Shared module and tests, independent checkpoints initially. Avoid line-graph expansion on hubs. |
| Graph construction | `decode_sparse(logits, B, tau, rng)` and `decode_partition(bundle, H, logits, capacities)` return differentiable state during fitting and detached hard decisions for reporting. |
| Metric registry | Every metric declares task, scope, required attributes, support rule, reduction, unit, direction, training surrogate, exact evaluator, distributed merge state and display label. |
| Method adapters | Expose supported tasks, required optional packages, whether epochs exist, valid controls, CPU or GPU solver, exact budget or capacity support and capability limits. |
| Runner | `run(resolved_config, event_sink, cancellation_token) -> RunResult`. No HTML or plotting dependency in this path. Use a run ID and strictly increasing event sequence numbers. |
| Stored result | Verifiable, original-ID assignments or selected edges, model states if applicable, metric table, timing and environment, feasibility report, independent audit and replay reference. |

Implement loss plugins without changing either trainer. For a new part statistic, precompute its reference once, define the per-part score and a surrogate using graph tensors, and implement a detached exact hard evaluator. Register prerequisites and controls. Match units in legends, CSV and CLI. For a discrete non-differentiable objective with no surrogate, implement an explicit teacher or refinement solver, or mark it evaluation-only. A control must never affect only the displayed number when presented as a trainable objective.

### Extended settings schema

The following YAML describes the **target schema**. It is not passed directly to the reference JSON CLI. Keep mutually exclusive task sections disabled during validation of a run. Resolve each run into an immutable one-task configuration and write it beside the result.

```yaml
schema_version: 1
task: partition
method: learned
device: auto
seed: 7
data:
  name: cora
  split: custom_group_class
  direction: undirected_union
  groups: {source: degree_threshold, threshold: 4, missing: exclude}
  include_group_as_feature: false
  feature_normalization: row_l2
model:
  scorer: symmetric_mlp
  encoder: gcn
  hidden: 64
  stochastic_node_codes: false
  dropout: 0.3
train:
  epochs: 200
  lr: 0.003
  clip_norm: 2.0
  amp: false
  deterministic: true
  checkpoint_interval: 10
sparse:
  retained_fraction: 0.30
  edge_count: null
  sampler: binary_gumbel_st
  tau_start: 1.0
  tau_end: 0.3
  bisection_steps: 40
  weights: {acc: 1, dp: 0.25, eo: 0.25, eod: 0, cegap: 0.25, retention: 0.25}
  validation_accuracy_floor: null
  knn_k: 3
  mst_under_budget: truncate_and_label
partition:
  k: 4
  shares: null
  size_policy: exact
  solver: preference_rounds
  sinkhorn_iters: 15
  tau: 1.0
  aggregation: per_metric
  gamma: 0.5
  teacher: {source: ldg, swap_attempts: 32, weight: 0.2}
  weights: {node: 1, edge: 1, degree: 1, cluster: 0.5, cut: 0.5, retention: 0.5, edge_count: 0}
  constraints: {max_cut: null, min_group_retention: null, require_connected: false}
  degree_target: relative_to_possible_neighbors
  cluster_policy: exact_zero_below_two
  refinement: {method: balanced_swaps, attempts: 0}
runtime:
  headless: false
  edge_chunk_size: 65536
  candidate_parts: null
  memory_limit_gib: null
  allow_cpu_fallback: true
record:
  root: runs
  traces: true
  metrics_every: 1
  frame_every: 1
  frame_node_limit: 3000
  frame_edge_limit: 12000
  include_raw_attributes: false
  full_snapshot_every: 20
```

Validation should reject negative weights, nonpositive temperatures, invalid K, inconsistent shares, mutually exclusive budget settings and unsupported requested metrics. A positive weight means optimization only if a valid derivative or an explicit discrete solver is active. If a fixed sparsifier has no trainable topology, explain that retention disparity is an evaluation constant for that method. If only constants are active, require a valid trainable loss or operate in evaluation-only mode. Algorithms without a learned component expose only applicable controls.

### User-facing interface

**Both interfaces.** Use the same method list, availability checks, seed semantics, device resolution, data schemas and preprocessing. Expose a dry run that resolves all settings, reports the exact retained-edge count or integer capacity vector, displays expected memory and states what is computed on CPU. Provide `run`, `compare`, `serve`, `replay`, `evaluate`, `sweep` and `resume` subcommands in production. Support whole-run config export and re-import, fixed comparison seeds and per-method overrides. Generate a shell-escaped CLI preview from the resolved settings without executing arbitrary command strings from requests.

**Small graph application.**

1. Use a local server bound to loopback. Expose dataset and method metadata, an allow-listed job submission endpoint, event stream, cancel, status and export. Do not expose shell execution, unrestricted paths or arbitrary uploads. Queue one training job per GPU unless explicit resource isolation is implemented. Use a separate worker process for real pause/cancel/resume on epoch boundaries. Detect abandoned jobs.
2. Left panel selects graph family and parameters, replay or live mode, task, method, seed, GPU policy and epochs. Show the effective edge count or part targets before starting. Sparsification adds either a slider for the retained fraction or an exact count, k for k-NN, forest policy and independent prediction, CE and retention weights. Partitioning adds K, target capacities, group source, supervision source and strength, γ, node composition, edge composition, edge-count balance, degree, clustering, cut, retention and advanced constraints. Presets include accuracy only, balanced predictive, structure only, teacher + structure, cut only and matched-cost baselines.
3. Keep the original graph layout fixed across algorithms. Show a toggle for edge survival, cut edges, node colors by group or part, prediction errors on eligible evaluation nodes, and a per-node inspection panel with original and retained degrees. On larger inputs fix a deterministic view sample **before** training and keep the same node/edge IDs across methods. Display the fraction visualized. Never compute global statistics on the rendering sample. Use dashed lines and labels along with color, include a legend and keyboard-accessible tables.
4. Animate actual epoch outputs and accepted local moves. Keep validation, test and training series distinct. For a fixed sparse baseline, animate classifier training while the mask remains fixed. For a native solver exposing only a final state, display setup → solving → evaluation → final without invented intermediate states. The comparison view shows raw versus repaired feasibility, size deviation, gap curves, edge-retention/cut, per-part group mixes and a metric-by-epoch chart. Keep the same axes when comparing runs.
5. Mark changes as pending until the next run. Never mutate the configuration of a run already started. Pausing playback and pausing computation must have different labels. Scrub and replay without retraining. Provide **Save JSON**, **Save replay** and **Open record**, and a self-contained, shareable replay HTML or viewer plus portable recording. The replay must use saved data only and work offline. Add CSV for scalar analysis and optional SVG or PNG snapshots.
6. For Cora or larger interactive graphs, retain positions and use WebGL or canvas, fixed geometry buffers and sampled rendering. Bound the number of frames in memory and support loading saved frame ranges. Never upload graph inputs to a third-party visualization service.

### Trace and artifact contract

The reference emits an initial `kind=start` event containing graph metadata, view coordinates and configuration, followed by `kind=frame` events. The browser accepts these as NDJSON or a JSON object holding `meta` and `frames`. A small sparse frame might look as follows.

```json
{"kind":"frame","epoch":3,"phase":"train","done":false,"mask":[1,0,1,0,0,1],"part":null,"metrics":{"split":"train","kept":3,"acc":0.75,"dp":0.5,"eo":1.0,"eod":1.0,"cegap":0.12,"retention":0.25,"loss":0.84},"compute_s":0.037}
```

For production, use sequence numbers, schema version, run ID, graph ID and content hash on every event or a verified file-level header. Include device placement by phase, method, seed, step, wall and compute time, budgets, temperature, scheduler, scalar losses and weights, supports, feasibility flags, state type and checkpoint reference. Write a single terminal status of completed, failed, stopped or infeasible. Flush with atomic finalization. Serve a compact view to the UI with backpressure and optional progress throttling. Do not let rendering lag alter training or checkpoint selection.

Store the following for each production run.

- `manifest.json` with environment, repository revision and local change fingerprint, package versions, device name, dtype, determinism settings, dataset and split hashes, stable edge order, resolved config, timing boundaries and completion status.
- `metrics.csv` and `events.ndjson`. Keep graph-level and per-part or per-group values, support counts, eligibility, units and uncertainty. Use null for undefined values. Record raw native and post-repair results separately.
- `best.pt` and `last.pt` or equivalent trusted tensor formats, optimizer/scheduler states, RNG streams, step and sampler trajectory so training can resume. Inference uses the matching deterministic checkpoint. Only load trusted checkpoints. Enforce graph and feature fingerprints before applying a saved fixed topology.
- `edge_ids`, original endpoints on request, `owner`, cut-edge IDs, raw and repaired assignments, teacher targets, view metadata and audit report, as applicable. For tiny graphs store masks inline. Otherwise use packed bits, arrays, or compressed deltas and periodic complete snapshots. Include ordering, checksums and the final state explicitly.
- Optional shareable replay with no sensitive raw features, identifiers, labels or group attributes unless specifically authorized. The reference uses educational fixtures and does include group and label arrays. Enforce redaction before extending export to user datasets.

## Scale, experiments and acceptance tests

### GPU and headless execution

- Resolve `auto` with `torch.cuda.is_available()`. Log device and model placement, GPU name, CUDA and torch versions. A requested GPU must fail clearly if inaccessible. Default to CPU only for auto when CUDA is absent. Move neural weights, feature blocks, edge arrays, masks, normalization and training reductions to CUDA. Pin transfer buffers when beneficial. Reduce scalar synchronization and copy detached summaries only at the logging cadence.
- The reference's graph I/O, feature construction, triangle enumeration, layout, CPU solver and some k-NN or Kruskal work happen on the host. CUDA cannot make stock METIS a GPU algorithm. GPU alternatives require separately named implementations. Use CUDA events and synchronized boundaries for GPU timing plus wall time. Run FP32 first. Disable autocast in Gumbel thresholds, sparse normalization, log-sum-exp, count/statistics reductions and fragile divisions. For reproducibility test seeded CPU and GPU runs within declared tolerances. Scatter accumulation may differ by device or kernel.
- Estimate memory before allocation. A float32 n×K table with 100 million vertices and K=128 needs 51.2 GB. An m×K table with one billion edges needs 512 GB before gradients. A single [m,64] float32 hidden layer would be 256 GB. Account for optimizer states, features, COO/CSR, both directions, sort workspace, retained activations and copies. Refuse the full reference path above available headroom. Present the estimate and alternatives. Avoid silently reducing K, graph size or budget.
- On large graphs skip layout, HTML, unbounded event lists and dense per-frame decision dumps. Stream input, compact IDs, order canonical edges externally if required, keep CSR shards and aggregate metrics in chunks. For sparsification use global top-B selection and global threshold reductions, replayable per-edge noise keyed by seed, epoch and canonical edge ID, checkpointed edge blocks and a consistency check on the selected count. A minibatch-specific budget changes the problem.
- For large partition counts, develop a multilevel path. Coarsen conservatively with group quotas and capacity limits, retain additive histograms, and cap supernode size. Solve the coarse graph, uncoarsen, re-evaluate original induced properties and refine. With bounded r candidate parts per vertex, use sparse assignment lists plus segmented reductions. Build candidates from neighbors and underfilled parts. Track overflow and fallback expansion when a feasible assignment cannot be found. Cost depends on candidate generation, intersections, repair and number of rounds. Measure quality loss and peak memory before claiming scalability.
- For distributed metrics sum global numerators and denominators before computing gaps. Do not average minibatch SP, EO, W₁ or per-worker ratios. For sampled motifs use independent fixed verification samples and confidence intervals. For billion-edge data report a failed or partial run explicitly rather than comparing sampled measurements to exact baselines without a label.

### Required experiment matrix

| Question | Controlled comparison | Evidence to report |
|---|---|---|
| Can fairness improve at matched sparsity? | Full, random, adjusted k-NN, forest, legacy SGS-GNN, new CE-only, predictive-only, retention-only with CE, combined. Use δ=.1,.3,.5,.7. | Accuracy against each predictive gap, worst-group accuracy, retention curves, validation Pareto frontier and test results after selection |
| Does the edge scorer help? | Same assignment decoder and fairness terms with learned, fixed unit and shuffled affinities, plus node-only model | Paired hard-objective and runtime differences, edge-MLP gradients |
| Does supervision help? | Teacher alone, direct-only, imitation-only, teacher + direct and stronger non-neural fair swaps | Teacher cost, improvement over teacher, consistency across seeds, transfer to unseen graphs |
| Can partitions preserve local topology? | METIS direct/RB, multi-constraint METIS, random, stratified, LDG, FENNEL, matched GNN cut control, proposed model. K=2,4,8 and higher where feasible. | Mean and worst node/edge gaps, edge-count imbalance, degree and clustering W₁, retention, cut, isolates, component counts and exact-size violations |
| Can the two tasks share a component? | Independent scorers, shared code with independent weights, shared checkpoint, retention-disabled and parameter-matched controls | Changes at matched utility or cut, effect of transferring a sparse scorer, overhead versus separate fits |
| Is it practical? | Same graph and method with logging off, summary, full replay | Teacher and preprocessing cost, per-epoch wall time, memory, selection, inference, repair, metrics, render and artifact size |

Start with the bundled inputs. Include disconnected components, a star and a regular cycle. Then test on a documented group-labeled dataset and on a large graph supported by the checkout. Freeze comparison plans, label policies and thresholds before opening test results. For fair model selection compare fixed budgets, then sweeps at matching validation accuracy or cut tolerance. Report seed-level outcomes, median, spread and paired differences. Keep compute budgets and feature access transparent. Full-graph classifiers are an unbudgeted reference. A baseline optimizing only cuts may win decisively on cuts while losing on representation.

### Implementation sequence and definition of done

| Milestone | Deliverables | Gate before continuing |
|---|---|---|
| 0. Map the checkout | Current commands, environment and gaps, regression fixtures | Legacy behavior reproduced or failure documented |
| 1. Shared graph and audit | Canonical edge IDs, portable splits, group metadata, config, exact evaluator | Tiny hand-calculated examples and permutation tests pass |
| 2. Fixed baselines | Uniform, k-NN adjustment, forest, full, random balanced, stratified, direct and recursive METIS, LDG, FENNEL | All counts reconciled, true backend exposed, no false connectivity claims |
| 3. Learned sparse branch | Budget gate, GCN, fairness loss, validation selection and sparse inference | Hard counts and finite differences pass, masked/sliced predictions match, test-label independence |
| 4. Learned partition branch | Teacher, direct objective, weighted decoder, exact rounding, hard metric audits | Label-free execution, valid capacities, induced edge masks and independent metric agreement |
| 5. Browser and CLI | Shared registry, events, recording, replay, comparison and errors | Same seed and configuration produce identical CPU decisions, replay independent of model code |
| 6. GPU and scaling | Device tests, memory estimator, headless mode, chunking or multilevel mode | No unexpected CPU tensors in differentiable path, constrained memory and clear failure modes |
| 7. Paper experiments | Ablations, paired runs, tables, cut and fairness frontiers, timing | Raw records regenerate every table and all qualifications remain visible |

### Minimum automated test suite for the target repository

1. Canonicalize a graph with both arcs, repeats, loops, reordered vertices and isolates. Confirm a bijection to the external vertex IDs and consistent edge ordering. Validate finite inputs and immutable splits.
2. Test the exact Gumbel gate on budgets 0,1,m−1,m, ties and nonsaturated noisy scores. Check gradients including dropped edges by finite differences of the relaxed objective. Verify stable no-noise inference and normalization changes after every mask.
3. With y=[0,1,0,1], groups=[0,0,1,1] and decisions=[0,1,0,0], verify accuracy=.75, ΔSP=.5, ΔEO=1 and equalized odds=1. Delete the only positive in group 1 and confirm ΔEO unavailable. Check group CE against direct reductions. Reject duplicate aliases. Test multiclass and rare support separately.
4. For a triangle on 0,1,2 linked by 2–3 to a path 3–4–5, groups [0,0,1,0,1,1] and parts [0,0,0,1,1,1], γ=1, verify cut=1/6, worst node TV=1/6, worst edge TV=1/3, normalized-degree W₁=.6, clustering W₁=11/18, retention gap=1/18. For a 3+3 split of a six-node star, the hubless part has zero edges. Flag it and apply the declared penalty. Check a full triangle, no triangles and K=n.
5. For n not divisible by K and tied logits, verify exact membership, no empty parts, invariance of the hard score to owner-label renaming and complete induced masks. Compare GPU calculations to standalone CPU results. Test raw and corrected METIS results separately, including a native imbalance and one empty assignment. Mock a missing dependency and confirm the method never silently changes.
6. Flip all test labels. Training, checkpoint selection and selected masks must stay unchanged. Remove y entirely and run every partitioner. Check that a nonconstant task gradient reaches **edge scorer parameters**, and separately check that the direct partition loss reaches the scorer with the teacher disabled. In degenerate configurations detect zero gradients and report likely causes.
7. Round-trip a completed trace, final decision hash, layout and metric values, once via CLI and once via the browser. Check pause, seek, speed, repeat, cancel, interruption, resumption, export, restart with changed inputs, missing CUDA and absent native packages. Never draw a line connecting validation and test values as if they came from one split.
8. Add a CI matrix for CPU-only, one real CUDA installation, simulator-free browser tests and integration with PyMetis. On the actual GPU session record device assertions, finite gradients, budget/capacity invariants, scalar agreement with CPU on identical hard outputs, dtype and peak memory. For large data, fail the build on accidental n×n tensors or O(Tm) saved frame lists in headless mode.

## CPU pilot

These are measurements of the companion reference. **They establish that the pipeline runs and illustrate trade-offs.** This small pilot does not establish superiority, scalability, statistical significance or GPU performance.

The 225 runs cover three fixed graphs (blocks, Karate, Cora), five seeds (7, 13, 19, 29, 41), nine partition configurations and six sparsification configurations. Run `python pilot.py --device cpu --out second_pilot` to regenerate. The bundle includes the raw rows in `pilot/results.csv`, environment metadata and three example Karate replays. Each cell below is the median across seeds, calculated separately. Use per-seed rows for paired analysis. Wall times include the model generator, hard evaluation, tensor-to-host frame construction and any indicated teacher, native-size audit and repair. They exclude dataset loading, browser animation, writing traces and initial library warm-up. We used PyTorch 2.8.0 CPU with two torch threads, PyMetis 2025.2.2 and Python 3.12 on a shared Linux host. Do not interpret the timing ratio as pure solver complexity.

### Cora partitioning, K = 3

The audited attribute was original degree <4 versus ≥4. Each result contains 903, 903 and 902 vertices. The group-composition and structural discrepancies blend per-metric mean and worst case equally. The learned objective uses weights (node, edge, degree, clustering, cut, retention) = (1, 1, 1, .5, .5, .5). The supervised variant includes eight teacher swap attempts and edge BCE weight .2 while fitting. Both learned variants use 40 epochs. Lower is better in all columns, with competing objectives.

| Method | Cut | Node TV | Edge TV | Degree W₁ | Clustering W₁ | Retention gap | Time, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct METIS + size repair | 5.08% | .0499 | .0464 | .00284 | .0322 | .0200 | 26.9 |
| Recursive METIS, sizes checked | 5.93% | .0546 | .0687 | .00288 | .0314 | .0277 | 16.9 |
| LDG | 28.19% | .0195 | .0421 | .0018 | .0431 | .0643 | 13.4 |
| FENNEL | 28.25% | .0198 | .0416 | .0018 | .0434 | .0634 | 13.4 |
| Stratified random | 66.50% | .0005 | .0250 | .0005 | .1738 | .0056 | 9.5 |
| Learned, direct objective | 22.43% | .0046 | .0085 | .0021 | .0388 | .0026 | 1,051.3 |
| Learned, teacher + objective | 18.21% | .0046 | .0075 | .0023 | .0323 | .0037 | 1,072.1 |

The learned model with a teacher reduced the median node and edge discrepancies versus direct METIS but cut approximately 13.13 percentage points more edges. Clustering discrepancy was essentially tied. The ratio of median one-graph times was about 40. Stratification achieved a smaller node discrepancy and lost about two thirds of the edges. Direct METIS preserved connectivity as measured by edge count better than these alternatives. Edge count alone does not certify connected components. These measurements motivate a cut-constrained sweep before interpreting a fairness advantage.

### Cora sparsification, 50% edge budget

Except for the full graph, each method kept 2,639 of 5,278 edges. The fixed methods used the same fairness-weighted classifier objective as the joint model. The learned CE-only control removes all fairness weights. The fixture uses a custom split and macro one-vs-rest fairness gaps. All models train for 40 epochs and select with validation. All reported predictive metrics below are from the test split.

| Method | Accuracy | ΔSP | ΔEO | Equalized odds | Retention gap |
|---|---:|---:|---:|---:|---:|
| Full, unbudgeted | 87.64% | .0240 | .0489 | .0518 | .0000 |
| Random | 82.66% | .0279 | .0694 | .0694 | .0104 |
| k-NN + adjustment | 82.66% | .0261 | .1069 | .1099 | .0633 |
| Forest + fill | 85.79% | .0275 | .0596 | .0596 | .2879 |
| Learned CE only | 82.66% | .0327 | .1037 | .1037 | .1125 |
| Learned with fairness | 82.66% | .0319 | .0870 | .0870 | .0979 |

The learned fairness variant matched the CE-only median accuracy and improved its median equal-opportunity and retention gaps. Random selection achieved the same median accuracy with smaller gaps on this fixture. The forest achieved higher accuracy and a much larger retention disparity. Treat these as reasons to include all controls and separate predictive and structural conclusions. Do not optimize future settings on these exposed test outcomes.

## Sources and scope

- [Das et al., SGS-GNN](https://arxiv.org/abs/2502.10208) motivates learning an edge distribution under a user-selected budget. This implementation changes the objective, estimator and decoding options.
- [Zhao et al., FS-GNN](https://doi.org/10.1016/j.neucom.2025.130641), attached paper, pp. 4 and 6. The CE penalty and gap definitions are specified above. The reference leaves model weights dense.
- [Jang et al., Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144) and [Xie and Ermon, Reparameterizable Subset Sampling](https://ijcai.org/proceedings/2019/544) provide background on continuous relaxations. The hard-budget estimator is specified and tested here.
- [Karypis and Kumar, Multilevel k-way Partitioning Scheme for Irregular Graphs](https://www.cs.albany.edu/~petko/classes/FALL14.CSI660/papers/3_metis.pdf), [METIS source and manual](https://github.com/KarypisLab/METIS) and [PyMetis API](https://documen.tician.de/pymetis/functionality.html) ground the multilevel controls.
- [Nishimura and Ugander, Restreaming Graph Partitioning](https://jugander.github.io/papers/kdd13-restream.pdf) motivates stratification by existing attributes. [FENNEL](https://tsourakakis.com/wp-content/uploads/2024/01/fennel-wsdm.pdf) motivates the one-pass load penalty.
- [Liu et al., Dual Node and Edge Fairness-Aware Graph Partition](https://arxiv.org/abs/2306.10123) motivates examining group and relationship composition. The TV and W₁ metrics here are explicit project choices. [GAP](https://arxiv.org/abs/1903.00614) motivates the learned cut-based control.
- [NetworkX Karate Club](https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.karate_club_graph.html), [pygcn Cora text files](https://github.com/tkipf/pygcn/tree/master/data/cora) and [PyG Planetoid splits](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Planetoid.html) distinguish the input sources and split policies.

**Final research guardrail.** The thesis to test is whether a common retention objective improves the quality–cost frontier in both applications. Sharing terminology and code is insufficient evidence. Publish counterexamples, native and repaired results and any cases where a simple baseline dominates the learned method.
