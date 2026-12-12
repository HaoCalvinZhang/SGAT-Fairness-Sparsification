from copy import deepcopy

import numpy as np
import pytest
import torch

from src.config import WEIGHTS, resolve
from src.data import bundle
from src.evaluate import evaluate
from src.partition import run
from src.partition_audit import Reference, hard_audit
from src.partition_model import InducedObjective
from src.runner import execute
from src.storage import catalog_records, public_record


def graph():
    # Each part has a three-leaf star. Part 0 matches two leaves, part 1 just one.
    # Three extra edges cross the proposed cut and must never enter the denominators.
    return bundle(
        np.eye(8),
        [0, 0, 0, 4, 4, 4, 0, 1, 2],
        [1, 2, 3, 5, 6, 7, 4, 5, 6],
        group=[0, 0, 0, 1, 1, 1, 0, 0],
        y=[3, 3, 3, 7, 7, 7, 3, 3],
        splits=([0, 1, 2], [3, 4], [5, 6, 7]),
    )


def settings(**args):
    return resolve(
        {
            "task": "partition",
            "method": "learned",
            "parts": 2,
            "cluster_mode": "off",
            "chunk_size": 2,
            "gamma": 0.5,
            "epochs": 2,
            "mixing_target": "homophily",
            **{"w_" + key: 0 for key in WEIGHTS["partition"] if key != "mixing"},
            **args,
        }
    )


OWNER = np.repeat([0, 1], 4)


@pytest.mark.parametrize(("metric", "first_rate"), [("edge", 0.75), ("node", 2 / 3)])
@pytest.mark.parametrize("target", ["homophily", "heterophily"])
def test_exact_objective_and_st_gradient(metric, first_rate, target):
    g = graph()
    # Add a same-attribute leaf-to-leaf edge in part 0. Its node and edge
    # homophily now differ: 3/4 of edges match, and mean(2/3,1,1,0)=2/3.
    g.edges = torch.cat([g.edges, torch.tensor([[1], [2]])], dim=1)
    cfg = settings(mixing_target=target, mixing_metric=metric)
    ref = Reference.build(g, cfg)
    audit = hard_audit(ref, OWNER, 2, cfg)
    same = np.array([first_rate, 1 / 3])
    desired = same if target == "homophily" else 1 - same
    gap = 1 - desired
    expected = (gap.mean() + gap.max()) / 2
    rows = audit["mixing_audit"]["per_part"]
    assert [p["target_rate"] for p in rows] == pytest.approx(desired)
    assert [p["eligible_edges"] for p in rows] == [4, 3]
    assert [p["supported_nodes"] for p in rows] == [4, 4]
    assert audit["loss"] == pytest.approx(expected)
    assert audit["mixing_worst_rate"] == pytest.approx(min(desired))
    assignments = (
        torch.nn.functional.one_hot(torch.tensor(OWNER), 2).float().requires_grad_()
    )
    obj = InducedObjective(ref, g.group, g.edges, torch.tensor([4, 4]), cfg)
    loss, terms = obj(assignments)
    assert terms["mixing"].item() == pytest.approx(expected)
    loss.backward()
    assert assignments.grad.isfinite().all() and assignments.grad.abs().sum() > 0
    assert hard_audit(ref, 1 - OWNER, 2, cfg)["loss"] == pytest.approx(expected)


def test_train_labels_support_and_minimum():
    g = graph()
    cfg = settings(
        mixing_attribute="train_label", mixing_metric="node", min_part_mixing=0.6
    )

    def audit():
        return hard_audit(Reference.build(g, cfg), OWNER, 2, cfg)

    result = audit()
    first, second = result["mixing_audit"]["per_part"]
    assert (
        first["eligible_edges"],
        first["supported_nodes"],
        first["target_rate"],
    ) == (2, 3, 1)
    assert second["eligible_edges"] == second["supported_nodes"] == 0
    assert second["target_rate"] is None and second["shortfall"] == 1
    assert result["constraints_satisfied"] is False
    assert result["constraint_violations"]["min_part_mixing"] == pytest.approx(0.6)
    g.y[~g.train] = 999
    assert audit() == result
    g.train[:] = False
    with pytest.raises(ValueError):
        audit()


@pytest.mark.parametrize("metric", ["edge", "node"])
def test_unsupported_part_keeps_exact_shortfall_and_relaxed_gradient(metric):
    g = graph()
    cfg = settings(mixing_attribute="train_label", mixing_metric=metric)
    obj = InducedObjective(
        Reference.build(g, cfg), g.group, g.edges, torch.tensor([4, 4]), cfg
    )
    hard = torch.nn.functional.one_hot(torch.tensor(OWNER), 2).float()
    # Part 1 has zero eligible edges after rounding but some relaxed membership.
    logits = (hard * 2).requires_grad_()
    costs = obj.mixing(hard, logits.softmax(dim=1))
    assert costs.tolist() == [0.0, 1.0]
    grad = torch.autograd.grad(costs[1], logits)[0]
    assert grad.isfinite().all() and grad.abs().sum() > 0


def test_mixing_training_uses_only_permitted_labels(tmp_path):
    cfg = settings(mixing_attribute="train_label", out=str(tmp_path / "first"))
    g = graph()
    first = run(g, cfg, "cpu", lambda *args: None)
    cfg.out = str(tmp_path / "second")
    other = deepcopy(g)
    other.y[~g.train] = 111
    second = run(other, cfg, "cpu", lambda *args: None)
    assert first["owners"] == second["owners"]
    assert first["metrics"] == second["metrics"]
    assert first["metrics"]["sizes"] == [4, 4]


@pytest.mark.parametrize("metric", ["edge", "node"])
def test_desired_direction_reverses_partition_preference(metric):
    g = bundle(np.eye(4), [0, 2, 0, 1], [1, 3, 2, 3], group=[0, 0, 1, 1])
    owners = ([0, 0, 1, 1], [0, 1, 0, 1])
    for target, expected_loss in [("homophily", [0, 1]), ("heterophily", [1, 0])]:
        cfg = settings(mixing_target=target, mixing_metric=metric)
        ref = Reference.build(g, cfg)
        assert [
            hard_audit(ref, owner, 2, cfg)["loss"] for owner in owners
        ] == expected_loss


def test_multilevel_selects_and_reports_original_graph_mixing(tmp_path):
    cfg = settings(
        method="multilevel",
        coarse_nodes=4,
        mixing_attribute="train_label",
        mixing_metric="node",
        mixing_target="heterophily",
        min_part_mixing=0.6,
        out=str(tmp_path),
    )
    g = graph()
    result = run(g, cfg, "cpu", lambda *args: None)
    original = hard_audit(Reference.build(g, cfg), result["owners"], cfg.parts, cfg)
    assert result["metrics"]["sizes"] == [4, 4]
    assert result["metrics"]["mixing_audit"] == original["mixing_audit"]
    # Both eligible edges have identical training labels, so 60% heterophily is impossible.
    assert result["status"] == "no_feasible_candidate_found"
    assert result["metrics"]["constraint_violation"] == pytest.approx(0.6)


def test_off_mode_and_partition_only_config():
    cfg = resolve({"task": "partition"})
    assert cfg.mixing_target == "off"
    with pytest.raises(ValueError, match="positive"):
        settings(mixing_target="off")
    with pytest.raises(ValueError, match="inapplicable"):
        resolve({"task": "sparse", "mixing_target": "heterophily"})
    for args in (
        {"mixing_metric": "triangle"},
        {"mixing_attribute": "test_label"},
        {"mixing_target": "off", "min_part_mixing": 0.8},
        {"min_part_mixing": 1.1},
    ):
        with pytest.raises(ValueError):
            settings(**args)


def test_multilevel_final_trace_uses_selected_epoch(tmp_path):
    cfg = settings(
        method="multilevel",
        graph="karate",
        device="cpu",
        coarse_nodes=16,
        out=str(tmp_path / "multilevel"),
    )
    events = []
    result = execute(cfg, events.append)
    assert 1 <= result["best_epoch"] == events[-1]["epoch"] <= cfg.epochs


def test_unmet_floor_can_be_evaluated_and_replayed(tmp_path):
    cfg = settings(
        method="random",
        parts=34,
        graph="karate",
        device="cpu",
        trace="full",
        min_part_mixing=0.5,
        out=str(tmp_path / "run"),
    )
    fit = execute(cfg)
    assert fit["status"] == "no_feasible_candidate_found"
    audit = evaluate(fit["run_dir"])["metrics"]
    assert audit["mixing_audit"]["unsupported_parts"] == list(range(34))
    assert audit["constraint_violations"]["min_part_mixing"] == pytest.approx(0.5)
    row = catalog_records()[0]
    assert row["replay"] and row["mixing"]["target"] == "homophily"
    assert (
        public_record(row["run_id"])["frames"][-1]["metrics"]["mixing_worst_rate"] == 0
    )
