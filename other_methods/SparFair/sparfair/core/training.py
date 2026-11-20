"""Training loops for all four methods.

``full``         tunedGNN baseline: verbatim reference model, cross-entropy only.
``fair``         same graph, fairness terms added to the loss.
``sparse``       supervised sparsifier, task loss only.
``sparse-fair``  supervised sparsifier, task + fairness loss (the proposal).

The ``full`` path is deliberately kept minimal and identical in structure to
tunedGNN's ``medium_graph/main.py`` -- remove self-loops then add exactly one per
node, one model constructed and ``reset_parameters()`` per run, best epoch chosen
by validation accuracy.  That is what makes the cora contract (GCN* = 85.10 +/-
0.57, Table 2 of the tunedGNN paper) meaningful.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config.configs import RunConfig
from ..config.paths import ARTIFACTS_ROOT
from ..data.datasets import DatasetBundle, split_fingerprint
from ..data.sensitive import SensitiveAttribute, optimization_target, resolve
from ..fairness.diagnostics import fairness_floor, is_degenerate, sensitive_leakage
from ..fairness.losses import FairnessObjective
from ..fairness.metrics import evaluate, similar_node_pairs
from ..models.factory import create_model
from ..models.sparsifier import (
    SupervisedSparsifier,
    consistency_penalty,
    group_balance_penalty,
    homophily_penalty,
    ratio_penalty,
)
from .results import EpochRecord, RunRecord, RunSummary
from ..graph import build_csr, canonical_undirected, csr_fanout_mask


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(preference: str) -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def with_tunedgnn_self_loops(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """tunedGNN's preprocessing: drop self-loops, then add exactly one per node."""

    edge_index = torch.as_tensor(edge_index, dtype=torch.long)
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    nodes = torch.arange(int(num_nodes), device=edge_index.device)
    return torch.cat((edge_index, torch.stack((nodes, nodes), dim=0)), dim=1).contiguous()


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _with_unit_self_loops(sample, num_nodes: int, device: torch.device):
    """Attach unit-weight self-loops to a sampled subgraph.

    A node must keep its own signal even when every incident edge is dropped,
    so the loops are always present and always carry weight 1.
    """

    loops = torch.arange(int(num_nodes), device=device)
    edges = torch.cat(
        (sample.edge_index, torch.stack((loops, loops), dim=0)), dim=1
    )
    weights = torch.cat(
        (sample.edge_weight, torch.ones(int(num_nodes), device=device))
    )
    return edges, weights


@torch.no_grad()
def _train_accuracy(
    logits: torch.Tensor, y: torch.Tensor, index: torch.Tensor
) -> float:
    selected = y[index]
    labeled = selected >= 0
    if not bool(labeled.any()):
        return 0.0
    predicted = logits[index].argmax(dim=-1)
    return float((predicted[labeled] == selected[labeled]).float().mean())


def _masked_cross_entropy(
    logits: torch.Tensor, y: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy over the split, dropping unlabeled (``y < 0``) nodes."""

    selected_logits = logits[index]
    selected_y = y[index]
    labeled = selected_y >= 0
    if not bool(labeled.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(selected_logits[labeled], selected_y[labeled].long())


def _masked_bce(
    logits: torch.Tensor, y: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """Per-task binary cross-entropy for multi-label targets.

    ``NaN`` or negative entries mark unobserved (node, task) pairs and are
    dropped, so a task with sparse annotation is not treated as all-negative.
    """

    selected_logits = logits[index]
    selected_y = y[index]
    observed = torch.isfinite(selected_y) & (selected_y >= 0)
    if not bool(observed.any()):
        return logits.sum() * 0.0
    losses = F.binary_cross_entropy_with_logits(
        selected_logits,
        torch.nan_to_num(selected_y, nan=0.0).clamp(min=0.0).float(),
        reduction="none",
    )
    return losses[observed].mean()


def _if_pairs_path(dataset: str, topk: int) -> Path:
    return ARTIFACTS_ROOT / dataset / f"ifpairs_k{int(topk)}.pt"


def load_or_build_if_pairs(
    bundle: DatasetBundle, topk: int, candidate_fanout: int
) -> torch.Tensor:
    """Similar-node pairs for individual fairness, cached per (dataset, k).

    Built once on the original graph so the pair set is identical across
    sparsity ratios; otherwise the metric would not be comparable between rows.
    """

    path = _if_pairs_path(bundle.name, topk)
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    pairs = similar_node_pairs(
        bundle.data.edge_index,
        int(bundle.data.num_nodes),
        topk=topk,
        candidate_fanout=candidate_fanout,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pairs, path)
    return pairs


def _anneal(config, epoch: int, total_epochs: int) -> float:
    """Linear Gumbel temperature annealing, as in SGS-GNN."""

    initial, minimum = config.temperature_init, config.temperature_min
    if total_epochs <= 1:
        return minimum
    step = (initial - minimum) / float(total_epochs)
    return max(minimum, initial - epoch * step)


def partition_size(num_nodes: int, config) -> int:
    """Nodes per random partition, following tunedGNN's own choices.

    OGBN-Products uses ten equal parts; Pokec caps a part at 550,000 nodes.
    Both are expressed here as ``partition_parts`` or ``batch_size``.
    """

    if config.partition_parts is not None:
        parts = max(1, int(config.partition_parts))
        return max(1, (int(num_nodes) + parts - 1) // parts)
    return max(1, min(int(num_nodes), int(config.batch_size)))


@dataclass(frozen=True)
class GraphUnit:
    """One training unit: the whole graph, or one random node partition.

    ``nodes`` are the original node ids the unit covers and ``edge_index`` is
    relabelled into ``[0, len(nodes))``.  Keeping the mapping lets the
    sparsifier score a partition's own edges while metrics stay in global ids.
    """

    nodes: torch.Tensor
    edge_index: torch.Tensor
    train_index: torch.Tensor  # local indices of this unit's training nodes
    num_nodes: int


def build_neighbor_units(
    edge_index: torch.Tensor,
    num_nodes: int,
    train_index: torch.Tensor,
    fanouts: tuple[int, ...],
    batch_size: int,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | None = None,
) -> list[GraphUnit]:
    """Neighbor-sampled minibatches, one :class:`GraphUnit` per seed batch.

    Each unit is the multi-hop neighborhood of ``batch_size`` seed nodes, with
    the seeds first so ``train_index`` is simply their positions -- the same
    convention ``NeighborLoader`` uses via ``batch.batch_size``.  Built on the
    native CSR sampler so no ``pyg-lib`` install is required.

    This is the mode tunedGNN uses for OGBN-Proteins.  It bounds memory by the
    neighborhood rather than by a node partition, which matters when the graph
    is too dense for partitions to be small enough.
    """

    from torch_geometric.utils import subgraph as pyg_subgraph

    num_nodes = int(num_nodes)
    csr = build_csr(edge_index.cpu(), num_nodes)
    seeds = train_index.detach().cpu()
    seeds = seeds[torch.randperm(seeds.numel(), generator=generator)]

    units: list[GraphUnit] = []
    for start in range(0, int(seeds.numel()), int(batch_size)):
        batch_seeds = seeds[start : start + int(batch_size)]
        frontier = batch_seeds
        covered = batch_seeds
        for fanout in fanouts:
            mask = csr_fanout_mask(csr, fanout, generator=generator)
            hop_edges = csr.edge_index[:, mask]
            # Incoming edges of the current frontier bring in the next hop.
            selected = torch.isin(hop_edges[1], frontier)
            frontier = torch.unique(hop_edges[0][selected])
            covered = torch.unique(torch.cat([covered, frontier]))

        # Seeds first, so their local indices are 0..len(batch_seeds)-1.
        others = covered[~torch.isin(covered, batch_seeds)]
        nodes = torch.cat([batch_seeds, others])
        part_edges, _ = pyg_subgraph(
            nodes, csr.edge_index, relabel_nodes=True, num_nodes=num_nodes
        )
        local_train = torch.arange(batch_seeds.numel())
        units.append(
            GraphUnit(
                nodes=nodes.to(device) if device else nodes,
                edge_index=part_edges.to(device) if device else part_edges,
                train_index=local_train.to(device) if device else local_train,
                num_nodes=int(nodes.numel()),
            )
        )
    return units


def build_partition_units(
    edge_index: torch.Tensor,
    num_nodes: int,
    train_index: torch.Tensor,
    size: int,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | None = None,
) -> list[GraphUnit]:
    """Split the graph into random induced node partitions.

    This is the minibatching tunedGNN applies to its large graphs, and it is
    what makes the supervised sparsifier scalable: each partition is scored and
    sampled on its own, so no step ever materializes the full edge list.
    """

    from torch_geometric.utils import subgraph as pyg_subgraph

    num_nodes = int(num_nodes)
    permutation = torch.randperm(num_nodes, generator=generator)
    is_train = torch.zeros(num_nodes, dtype=torch.bool)
    is_train[train_index.detach().cpu()] = True
    cpu_edges = edge_index.detach().cpu()

    units: list[GraphUnit] = []
    for start in range(0, num_nodes, int(size)):
        nodes = permutation[start : start + int(size)]
        local_train = torch.nonzero(is_train[nodes], as_tuple=False).view(-1)
        if local_train.numel() == 0:
            # A partition with no supervision contributes no gradient.
            continue
        part_edges, _ = pyg_subgraph(
            nodes, cpu_edges, relabel_nodes=True, num_nodes=num_nodes
        )
        units.append(
            GraphUnit(
                nodes=nodes.to(device) if device else nodes,
                edge_index=part_edges.to(device) if device else part_edges,
                train_index=local_train.to(device) if device else local_train,
                num_nodes=int(nodes.numel()),
            )
        )
    return units


class Trainer:
    """One dataset + one configuration, trained for ``runs`` restarts."""

    def __init__(self, bundle: DatasetBundle, config: RunConfig):
        self.bundle = bundle
        self.config = config
        self.device = resolve_device(config.training.device)
        self.uses_sparsifier = config.sparsifier.enabled

        # ogbn-proteins is multi-label + ROC-AUC: per-task BCE instead of
        # cross-entropy, and every fairness term switches to its per-task form.
        self.multilabel = bool(bundle.is_multilabel)

        demographic, structural = resolve(
            kind=config.sensitive.kind,
            data=bundle.data,
            demographic=bundle.sensitive,
            degree_quantile=config.sensitive.degree_quantile,
            feature_column=config.sensitive.feature_column,
        )
        self.demographic: SensitiveAttribute | None = demographic
        self.structural: SensitiveAttribute = structural
        self.target_attribute = optimization_target(
            config.fairness.apply_to, demographic, structural
        )

        # ``if_consistency`` is reported for every run, not only when the ``if``
        # term is enabled, so the pair set is always needed.
        self.if_pairs = load_or_build_if_pairs(
            bundle, config.fairness.if_topk, config.fairness.if_candidate_fanout
        )

        self.objective = FairnessObjective(
            config.fairness, bundle.num_classes, multilabel=self.multilabel
        )

    # -- graph preparation ------------------------------------------------

    def _prepare_graph(self):
        data = self.bundle.data
        num_nodes = int(data.num_nodes)
        eval_edges = with_tunedgnn_self_loops(data.edge_index, num_nodes).to(self.device)
        x = data.x.to(self.device)
        y = torch.as_tensor(data.y)
        y = y.float() if self.multilabel else y.reshape(-1).long()
        return x, y.to(self.device), eval_edges, num_nodes

    def _prepare_sparsifier_graph(self, num_nodes: int):
        """CSR plus the undirected edge list the scorer operates on."""

        data = self.bundle.data
        # Self-loops are added after sampling, so the sparsifier never spends
        # budget selecting them.
        edge_index = data.edge_index[:, data.edge_index[0] != data.edge_index[1]]
        csr = build_csr(edge_index, num_nodes).to(self.device)
        undirected, inverse = canonical_undirected(csr.edge_index)
        return csr, undirected.to(self.device), inverse.to(self.device)

    # -- evaluation -------------------------------------------------------

    @torch.no_grad()
    @torch.no_grad()
    def _forward_eval(self, model, x, edges, edge_weight):
        """One forward pass, reused for all three splits.

        Evaluating train/valid/test separately would repeat an identical forward
        three times per epoch, which on cora is most of the epoch cost.
        """

        model.eval()
        return (
            model(x, edges, edge_weight)
            if self.uses_sparsifier
            else model(x, edges)
        )

    def _metrics_for(self, logits, y, split, index_key):
        return evaluate(
            logits=logits,
            y=y,
            index=split[index_key].to(self.device),
            num_classes=self.bundle.num_classes,
            demographic=self.demographic,
            structural=self.structural,
            if_pairs=self.if_pairs.to(self.device) if self.if_pairs is not None else None,
            multilabel=self.multilabel,
        )

    def _evaluate(self, model, x, y, edges, edge_weight, split, index_key):
        model.eval()
        logits = (
            model(x, edges, edge_weight)
            if self.uses_sparsifier
            else model(x, edges)
        )
        return logits, evaluate(
            logits=logits,
            y=y,
            index=split[index_key].to(self.device),
            num_classes=self.bundle.num_classes,
            demographic=self.demographic,
            structural=self.structural,
            if_pairs=self.if_pairs.to(self.device) if self.if_pairs is not None else None,
            multilabel=self.multilabel,
        )

    # -- one run ----------------------------------------------------------

    def run(self) -> RunSummary:
        config = self.config
        training = config.training
        x, y, eval_edges, num_nodes = self._prepare_graph()

        csr = undirected = inverse = None
        if self.uses_sparsifier:
            csr, undirected, inverse = self._prepare_sparsifier_graph(num_nodes)

        target_groups = self.target_attribute.values.to(self.device)
        structural_groups = self.structural.values.to(self.device)
        if_pairs = self.if_pairs.to(self.device) if self.if_pairs is not None else None

        set_seed(training.seed)
        model = create_model(
            model=training.model,
            in_channels=int(x.size(1)),
            hidden_channels=training.hidden_channels,
            out_channels=self.bundle.num_classes,
            num_layers=training.num_layers,
            dropout=training.dropout,
            heads=training.heads,
            residual=training.residual_connections,
            pre_layer_norm=training.pre_layer_norm,
            pre_linear=training.pre_linear,
            layer_norm=training.layer_norm,
            batch_norm=training.batch_norm,
            jumping_knowledge=training.jumping_knowledge,
            weighted=self.uses_sparsifier,
        ).to(self.device)

        sparsifier = None
        if self.uses_sparsifier:
            sparsifier = SupervisedSparsifier(
                in_channels=int(x.size(1)),
                hidden_channels=config.sparsifier.hidden_channels,
                encoder_layers=config.sparsifier.encoder_layers,
                encoder_fanouts=config.sparsifier.encoder_fanouts,
                dropout=config.sparsifier.dropout,
                sampler=config.sparsifier.sampler,
                use_sensitive_feature=config.sparsifier.use_sensitive_feature,
                degree_prior_coef=config.sparsifier.degree_prior_coef,
                neighbor_backend=config.sparsifier.neighbor_backend,
            ).to(self.device)

        self.objective.to(self.device)
        runs: list[RunRecord] = []

        for run_index in range(training.runs):
            runs.append(
                self._train_one_run(
                    run_index=run_index,
                    model=model,
                    sparsifier=sparsifier,
                    x=x,
                    y=y,
                    eval_edges=eval_edges,
                    num_nodes=num_nodes,
                    csr=csr,
                    undirected=undirected,
                    inverse=inverse,
                    target_groups=target_groups,
                    structural_groups=structural_groups,
                    if_pairs=if_pairs,
                )
            )

        from ..data.datasets import dataset_summary

        return RunSummary(
            dataset=self.bundle.name,
            method=config.method,
            model=training.model,
            fair_terms=",".join(config.fairness.terms) or "none",
            target_ratio=config.sparsifier.target_ratio if self.uses_sparsifier else None,
            metric_name="accuracy" if training.metric == "acc" else training.metric,
            device=str(self.device),
            config={
                "training": asdict(training),
                "fairness": asdict(config.fairness),
                "sparsifier": asdict(config.sparsifier),
                "dataset": asdict(config.dataset),
                "sensitive": asdict(config.sensitive),
                "sensitive_resolved": {
                    "demographic": self.demographic.summary() if self.demographic else None,
                    "structural": self.structural.summary(),
                    "optimized": self.target_attribute.summary(),
                },
            },
            runs=runs,
            dataset_summary=dataset_summary(self.bundle),
            split_fingerprints=[
                split_fingerprint(self.bundle.split_for_run(index))
                for index in range(training.runs)
            ],
            tag=config.tag,
        )

    def _train_one_run(
        self,
        *,
        run_index,
        model,
        sparsifier,
        x,
        y,
        eval_edges,
        num_nodes,
        csr,
        undirected,
        inverse,
        target_groups,
        structural_groups,
        if_pairs,
    ) -> RunRecord:
        config = self.config
        training = config.training
        split = self.bundle.split_for_run(run_index)
        device_split = {key: value.to(self.device) for key, value in split.items()}
        train_index = device_split["train"]

        model.reset_parameters()
        if sparsifier is not None:
            sparsifier.reset_parameters()

        optimizer_class = (
            torch.optim.AdamW if training.optimizer == "adamw" else torch.optim.Adam
        )
        model_parameters = list(model.parameters())
        if self.objective.enabled and config.fairness.weighting == "uncertainty":
            model_parameters += list(self.objective.parameters())
        optimizer = optimizer_class(
            model_parameters,
            lr=training.learning_rate,
            weight_decay=training.weight_decay,
        )
        sparsifier_optimizer = (
            optimizer_class(
                sparsifier.parameters(),
                lr=config.sparsifier.learning_rate,
                weight_decay=config.sparsifier.weight_decay,
            )
            if sparsifier is not None
            else None
        )

        generator = torch.Generator(device=self.device)
        generator.manual_seed(training.seed + run_index)

        best_valid = float("-inf")
        best_epoch = -1
        best_metrics: dict = {}
        best_logits = None
        best_edges_kept = 0
        best_usage = 100.0
        best_state = None
        history: list[EpochRecord] = []
        run_time = 0.0

        for epoch in range(training.epochs):
            model.train()
            if sparsifier is not None:
                sparsifier.train()
            _synchronize(self.device)
            start = time.perf_counter()

            temperature = _anneal(config.sparsifier, epoch, training.epochs)
            if training.train_mode == "full":
                units = [
                    GraphUnit(
                        nodes=torch.arange(num_nodes, device=self.device),
                        edge_index=csr.edge_index if csr is not None else eval_edges,
                        train_index=train_index,
                        num_nodes=num_nodes,
                    )
                ]
            elif training.train_mode == "neighbor":
                units = build_neighbor_units(
                    self.bundle.data.edge_index,
                    num_nodes,
                    split["train"],
                    training.neighbor_fanouts,
                    training.batch_size,
                    generator=torch.Generator().manual_seed(
                        training.seed + run_index * 100003 + epoch
                    ),
                    device=self.device,
                )
            else:
                # Minibatch the graph the way tunedGNN does for its large
                # datasets, so neither the GNN nor the sparsifier ever sees the
                # whole edge list at once.
                units = build_partition_units(
                    self.bundle.data.edge_index,
                    num_nodes,
                    split["train"],
                    partition_size(num_nodes, training),
                    generator=torch.Generator().manual_seed(
                        training.seed + run_index * 100003 + epoch
                    ),
                    device=self.device,
                )

            epoch_loss = 0.0
            epoch_task_loss = 0.0
            fairness_value = 0.0
            term_values = None
            sample = None
            unit_weight_total = 0

            for unit in units:
                optimizer.zero_grad()
                if sparsifier_optimizer is not None:
                    sparsifier_optimizer.zero_grad()

                unit_x = x if unit.num_nodes == num_nodes else x[unit.nodes]
                unit_y = y if unit.num_nodes == num_nodes else y[unit.nodes]
                unit_groups = (
                    target_groups
                    if unit.num_nodes == num_nodes
                    else target_groups[unit.nodes]
                )
                unit_structural = (
                    structural_groups
                    if unit.num_nodes == num_nodes
                    else structural_groups[unit.nodes]
                )
                # Individual-fairness pairs are global; only the full-graph unit
                # can index them safely.
                unit_pairs = if_pairs if unit.num_nodes == num_nodes else None

                sample = None
                if sparsifier is not None:
                    unit_csr, unit_undirected, unit_inverse = (
                        (csr, undirected, inverse)
                        if unit.num_nodes == num_nodes
                        else self._sparsifier_views(unit.edge_index, unit.num_nodes)
                    )
                    sample = sparsifier(
                        unit_x, unit_csr, unit_undirected, unit_inverse, unit_groups,
                        target_ratio=config.sparsifier.target_ratio,
                        temperature=temperature,
                        generator=generator,
                    )
                    logits = model(
                        unit_x, *_with_unit_self_loops(sample, unit.num_nodes, self.device)
                    )
                else:
                    graph = (
                        eval_edges
                        if unit.num_nodes == num_nodes
                        else with_tunedgnn_self_loops(unit.edge_index, unit.num_nodes)
                    )
                    logits = model(unit_x, graph)

                task_loss = self._task_loss(logits, unit_y, unit.train_index)
                loss = task_loss

                if self.objective.enabled:
                    term_values = self.objective.term_values(
                        logits=logits,
                        y=unit_y,
                        index=unit.train_index,
                        groups=unit_groups,
                        num_groups=max(self.target_attribute.num_groups, 1),
                        structural_groups=unit_structural,
                        num_structural_groups=self.structural.num_groups,
                        if_pairs=unit_pairs,
                        generator=generator,
                    )
                    fairness_term = self.objective.combine(term_values)
                    loss = loss + fairness_term
                    fairness_value += float(fairness_term.detach())

                if sample is not None:
                    loss = loss + self._sparsifier_regularizers(
                        sample, unit_y, unit.train_index, logits,
                        unit_groups, unit.num_nodes,
                    )

                loss.backward()
                optimizer.step()
                if sparsifier_optimizer is not None and self._should_update_scorer(
                    model, sparsifier, unit, unit_x, unit_y, sample, generator
                ):
                    sparsifier_optimizer.step()
                if term_values is not None:
                    self.objective.update_multipliers(term_values)

                weight = int(unit.train_index.numel())
                epoch_loss += float(loss.detach()) * weight
                epoch_task_loss += float(task_loss.detach()) * weight
                unit_weight_total += weight

            divisor = max(1, unit_weight_total)
            loss = torch.tensor(epoch_loss / divisor)
            task_loss = torch.tensor(epoch_task_loss / divisor)
            fairness_value /= max(1, len(units))

            _synchronize(self.device)
            epoch_time = time.perf_counter() - start
            run_time += epoch_time

            human_epoch = epoch + 1
            should_evaluate = (
                human_epoch >= training.eval_start_epoch
                and human_epoch % training.eval_every == 0
            )
            train_acc = valid_acc = test_acc = float("nan")
            if should_evaluate:
                eval_weight = None
                if sparsifier is not None:
                    # Evaluate on the sparsified graph: that is the artifact the
                    # method actually delivers.
                    with torch.no_grad():
                        sparsifier.eval()
                        eval_sample = sparsifier(
                            x, csr, undirected, inverse, target_groups,
                            target_ratio=config.sparsifier.target_ratio,
                            temperature=config.sparsifier.temperature_min,
                            generator=generator,
                        )
                    loops = torch.arange(num_nodes, device=self.device)
                    graph = torch.cat(
                        (eval_sample.edge_index, torch.stack((loops, loops), dim=0)),
                        dim=1,
                    )
                    eval_weight = torch.cat(
                        (eval_sample.edge_weight,
                         torch.ones(num_nodes, device=self.device))
                    )
                else:
                    graph = eval_edges

                eval_logits = self._forward_eval(model, x, graph, eval_weight)
                # Only the cheap selection score runs every epoch; the full
                # fairness suite is far more expensive and is needed exactly
                # once, at the epoch validation actually picks.
                train_acc = self._cheap_score(eval_logits, y, device_split["train"])
                valid_acc = self._cheap_score(eval_logits, y, device_split["valid"])
                test_acc = self._cheap_score(eval_logits, y, device_split["test"])

                if valid_acc > best_valid:
                    best_valid = valid_acc
                    best_epoch = epoch
                    best_logits = eval_logits.detach()
                    best_edges_kept = (
                        int(sample.num_retained) if sample is not None
                        else int(self.bundle.data.edge_index.size(1) // 2)
                    )
                    best_usage = (
                        100.0 * sample.kept_fraction if sample is not None else 100.0
                    )
                    best_state = {
                        "graph": graph.detach().cpu(),
                        "weight": eval_weight.detach().cpu()
                        if eval_weight is not None
                        else None,
                    }

            history.append(
                EpochRecord(
                    epoch=epoch,
                    loss=float(loss.detach()),
                    task_loss=float(task_loss.detach()),
                    fairness_loss=fairness_value,
                    train_acc=train_acc,
                    valid_acc=valid_acc,
                    test_acc=test_acc,
                    edges_kept=int(sample.num_retained) if sample is not None else 0,
                    e_usage_pct=100.0 * sample.kept_fraction if sample is not None else 100.0,
                    training_time_seconds=epoch_time,
                    fairness_terms=term_values.detached() if term_values else {},
                )
            )

            if training.log_every > 0 and (
                epoch == 0
                or human_epoch % training.log_every == 0
                or epoch == training.epochs - 1
            ):
                extra = ""
                if sample is not None:
                    extra = f" e_usage={100.0 * sample.kept_fraction:.1f}%"
                if term_values is not None:
                    parts = " ".join(
                        f"{name}={value:.4f}"
                        for name, value in term_values.detached().items()
                    )
                    extra += f" [{parts}]"
                print(
                    f"run={run_index + 1} epoch={human_epoch:04d} "
                    f"loss={float(loss):.4f} train={train_acc:.4f} "
                    f"valid={valid_acc:.4f} test={test_acc:.4f}{extra}"
                )

        if best_logits is not None:
            best_metrics = self._metrics_for(
                best_logits, y, device_split, "test"
            ).to_dict()
            best_metrics["edges_kept"] = best_edges_kept
            best_metrics["e_usage_pct"] = best_usage

        record = RunRecord(
            run=run_index,
            best_epoch=best_epoch,
            best_valid=best_valid,
            training_time_seconds=run_time,
            test_metrics=best_metrics,
            weighting_state=self.objective.multiplier_state()
            if self.objective.enabled
            else {},
            epochs=[asdict(item) for item in history],
        )

        floor = None if self.multilabel else fairness_floor(
            y=y,
            index=device_split["test"],
            groups=self.target_attribute.values.to(self.device),
            num_classes=self.bundle.num_classes,
            seed=training.seed + run_index,
        )
        record.floor = floor.to_dict() if floor is not None else {}
        record.test_metrics["degenerate"] = False if floor is None else is_degenerate(
            accuracy=best_metrics.get("acc", float("nan")),
            dp_max=best_metrics.get(
                "dp_max_dem", best_metrics.get("dp_max_str", float("nan"))
            ),
            floor=floor,
            baseline_accuracy=None,  # filled in by compile_results across runs
        )

        if self.config.leakage_diagnostic and best_state is not None:
            record.leakage = self._leakage(best_state, x, device_split, run_index)
        return record

    def _task_loss(
        self, logits: torch.Tensor, y: torch.Tensor, index: torch.Tensor
    ) -> torch.Tensor:
        if self.multilabel:
            return _masked_bce(logits, y, index)
        return _masked_cross_entropy(logits, y, index)

    @torch.no_grad()
    def _cheap_score(self, logits, y, index) -> float:
        """Model-selection score only -- no fairness metrics.

        Runs every epoch, so it must stay cheap: accuracy is a comparison and a
        mean, and ROC-AUC is only computed when the protocol selects on it.
        """

        if self.multilabel:
            truth = y[index]
            observed = torch.isfinite(truth) & (truth >= 0)
            if not bool(observed.any()):
                return float("nan")
            if self.config.training.metric == "rocauc":
                return self._metrics_for(
                    logits, y, {"eval": index.cpu()}, "eval"
                ).auc_roc
            predicted = (torch.sigmoid(logits[index]) >= 0.5).float()
            return float((predicted[observed] == truth[observed]).float().mean())

        truth = y[index]
        labeled = truth >= 0
        if not bool(labeled.any()):
            return float("nan")
        if self.config.training.metric == "rocauc":
            return self._metrics_for(logits, y, {"eval": index.cpu()}, "eval").auc_roc
        predicted = logits[index].argmax(dim=-1)
        return float((predicted[labeled] == truth[labeled]).float().mean())

    def _selection_score(self, result) -> float:
        """The quantity used to pick the best epoch.

        tunedGNN selects on ROC-AUC for minesweeper / questions / proteins and
        on accuracy elsewhere; selecting on the wrong one silently reports a
        different model than the reference protocol would.
        """

        if self.config.training.metric == "rocauc":
            return result.auc_roc
        return result.accuracy

    def _sparsifier_views(self, edge_index, num_nodes):
        """CSR + undirected edge list for one partition."""

        edge_index = edge_index[:, edge_index[0] != edge_index[1]]
        unit_csr = build_csr(edge_index, num_nodes).to(self.device)
        unit_undirected, unit_inverse = canonical_undirected(unit_csr.edge_index)
        return unit_csr, unit_undirected.to(self.device), unit_inverse.to(self.device)

    def _should_update_scorer(
        self, model, sparsifier, unit, unit_x, unit_y, sample, generator
    ) -> bool:
        """SGS-GNN's conditional update.

        Skip the scorer step when the learned subgraph does worse on the
        training nodes than a prior-sampled one of the same size.  This keeps an
        under-trained scorer from dragging the GNN below what plain random
        sampling would achieve.
        """

        if not self.config.sparsifier.conditional_update or sample is None:
            return True

        with torch.no_grad():
            budget = max(1, sample.num_retained)
            choice = torch.randperm(
                sample.num_candidates, device=sample.probabilities.device,
                generator=generator,
            )[:budget]
            mask = torch.zeros_like(sample.retained_mask)
            mask[choice] = True
            # ``retained_mask`` is per undirected edge; expand it the same way
            # the sparsifier does so the comparison graph is symmetric too.
            random_edges = sample.undirected_edges[:, mask]
            random_edges = torch.cat(
                (random_edges, random_edges.flip(0)), dim=1
            )
            loops = torch.arange(unit.num_nodes, device=self.device)
            random_graph = torch.cat(
                (random_edges, torch.stack((loops, loops), dim=0)), dim=1
            )
            weights = torch.ones(random_graph.size(1), device=self.device)
            random_logits = model(unit_x, random_graph, weights)
            learned_logits = model(
                unit_x, *_with_unit_self_loops(sample, unit.num_nodes, self.device)
            )
            return _train_accuracy(
                learned_logits, unit_y, unit.train_index
            ) >= _train_accuracy(random_logits, unit_y, unit.train_index)

    def _sparsifier_regularizers(
        self, sample, y, train_index, logits, groups, num_nodes
    ) -> torch.Tensor:
        """Ratio, homophily, consistency, and the group-balance term."""

        config = self.config.sparsifier
        total = sample.probabilities.sum() * 0.0

        if config.ratio_coef > 0.0:
            total = total + config.ratio_coef * ratio_penalty(
                sample.probabilities, config.target_ratio
            )
        if config.homophily_coef > 0.0:
            train_mask = torch.zeros(num_nodes, dtype=torch.bool, device=logits.device)
            train_mask[train_index] = True
            total = total + config.homophily_coef * homophily_penalty(
                sample.probabilities, sample.undirected_edges, y, train_mask
            )
        if config.consistency_coef > 0.0:
            total = total + config.consistency_coef * consistency_penalty(
                sample.probabilities, sample.undirected_edges, logits.detach()
            )
        if config.balance_coef > 0.0:
            total = total + config.balance_coef * group_balance_penalty(
                sample.probabilities,
                sample.undirected_edges,
                groups,
                num_nodes,
                target=config.balance_target,
            )
        return total

    def _leakage(self, best_state, x, device_split, run_index) -> dict:
        """R5: how recoverable is S from the graph, before and after sparsifying."""

        original = with_tunedgnn_self_loops(
            self.bundle.data.edge_index, int(self.bundle.data.num_nodes)
        )
        groups = self.target_attribute.values.to(self.device)
        common = {
            "x": x,
            "groups": groups,
            "num_groups": max(self.target_attribute.num_groups, 0),
            "train_index": device_split["train"],
            "test_index": device_split["test"],
            "seed": self.config.training.seed + run_index,
            "device": self.device,
        }
        return {
            "original_auc": sensitive_leakage(
                edge_index=original.to(self.device), edge_weight=None, **common
            ),
            "sparse_auc": sensitive_leakage(
                edge_index=best_state["graph"].to(self.device),
                edge_weight=best_state["weight"].to(self.device)
                if best_state["weight"] is not None
                else None,
                **common,
            ),
        }


def train(bundle: DatasetBundle, config: RunConfig) -> RunSummary:
    """Entry point: build a :class:`Trainer` and run it."""

    trainer = Trainer(bundle, config)
    print(f"Training device: {trainer.device}")
    print(
        f"Method={config.method} model={config.training.model} "
        f"dataset={bundle.name} classes={bundle.num_classes}"
    )
    demographic = trainer.demographic
    print(
        "Sensitive attribute: "
        + (
            f"demographic '{demographic.name}' with {demographic.num_groups} groups"
            if demographic is not None
            else "none (demographic block reports '-')"
        )
        + f"; structural '{trainer.structural.name}' "
        f"with {trainer.structural.num_groups} groups"
    )
    if config.fairness.enabled:
        print(
            f"Fairness terms: {','.join(config.fairness.terms)} "
            f"(weighting={config.fairness.weighting}, "
            f"target={trainer.target_attribute.kind})"
        )
    return trainer.run()
