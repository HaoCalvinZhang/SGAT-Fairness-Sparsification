"""Resolution of the protected attribute S.

Two attributes are always available (Context.md section 4):

``demographic``  a real metadata attribute, only where the dataset has one
                 (FB100 today).  ``-1`` marks missing membership.
``structural``   ``S = 1[deg(v) <= quantile_p(deg)]``, computed once on the
                 **full original graph** and frozen, so the groups do not drift
                 as edges are removed during sparsification.

The structural attribute is not a demographic proxy and is never reported as
one.  It exists because it is the fairness axis sparsification attacks most
directly: dropping edges starves low-degree nodes first.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

LOW_DEGREE, HIGH_DEGREE = 0, 1


@dataclass(frozen=True)
class SensitiveAttribute:
    """One protected attribute plus everything needed to report on it."""

    values: torch.Tensor  # int64 [num_nodes], -1 = unknown
    kind: str  # "demographic" | "structural"
    name: str
    group_names: tuple[str, ...]

    @property
    def num_groups(self) -> int:
        observed = self.values[self.values >= 0]
        return int(observed.max().item()) + 1 if observed.numel() else 0

    @property
    def num_known(self) -> int:
        return int((self.values >= 0).sum())

    def group_sizes(self) -> tuple[int, ...]:
        return tuple(
            int((self.values == group).sum()) for group in range(self.num_groups)
        )

    def summary(self) -> dict:
        return {
            "kind": self.kind,
            "name": self.name,
            "num_groups": self.num_groups,
            "num_known": self.num_known,
            "group_names": list(self.group_names),
            "group_sizes": list(self.group_sizes()),
        }


def node_degrees(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Undirected degree, counting each stored direction once.

    ``edge_index`` from these loaders is already symmetric, so counting source
    endpoints gives the undirected degree directly.
    """

    edge_index = torch.as_tensor(edge_index, dtype=torch.long)
    return torch.bincount(edge_index[0].reshape(-1), minlength=int(num_nodes))


def structural_attribute(
    edge_index: torch.Tensor,
    num_nodes: int,
    *,
    quantile: float = 0.2,
) -> SensitiveAttribute:
    """Low-degree vs. high-degree groups from the original graph."""

    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    degrees = node_degrees(edge_index, num_nodes).float()
    cutoff = torch.quantile(degrees, float(quantile))
    values = torch.where(
        degrees <= cutoff,
        torch.full_like(degrees, LOW_DEGREE, dtype=torch.float),
        torch.full_like(degrees, HIGH_DEGREE, dtype=torch.float),
    ).long()
    # A degenerate graph (every node the same degree) puts everyone in one
    # group; fairness metrics then correctly report "-" rather than a fake 0.
    if int(values.unique().numel()) < 2:
        values = torch.full((int(num_nodes),), -1, dtype=torch.long)
    return SensitiveAttribute(
        values=values,
        kind="structural",
        name=f"degree<=q{quantile:g}",
        group_names=("low-degree", "high-degree"),
    )


def demographic_attribute(
    values: torch.Tensor,
    *,
    name: str,
    group_names: tuple[str, ...] | None = None,
) -> SensitiveAttribute:
    """Wrap a dataset-provided protected attribute (``-1`` = unknown)."""

    values = torch.as_tensor(values, dtype=torch.long).reshape(-1)
    num_groups = int(values.max().item()) + 1 if int((values >= 0).sum()) else 0
    if group_names is None:
        group_names = tuple(f"{name}={index}" for index in range(num_groups))
    return SensitiveAttribute(
        values=values,
        kind="demographic",
        name=name,
        group_names=group_names,
    )


def feature_attribute(
    x: torch.Tensor,
    column: int,
    *,
    name: str | None = None,
) -> SensitiveAttribute:
    """Binarize a feature column at its median and treat it as protected."""

    column = int(column)
    if column < 0 or column >= int(x.size(1)):
        raise ValueError(f"sensitive feature column {column} is out of range")
    feature = torch.as_tensor(x[:, column]).float()
    threshold = feature.median()
    values = (feature > threshold).long()
    if int(values.unique().numel()) < 2:
        values = torch.full((int(x.size(0)),), -1, dtype=torch.long)
    return SensitiveAttribute(
        values=values,
        kind="demographic",
        name=name or f"feature[{column}]>median",
        group_names=(f"x{column}<=med", f"x{column}>med"),
    )


def resolve(
    *,
    kind: str,
    data,
    demographic: SensitiveAttribute | None,
    degree_quantile: float = 0.2,
    feature_column: int | None = None,
) -> tuple[SensitiveAttribute | None, SensitiveAttribute]:
    """Return ``(demographic_or_None, structural)`` for one dataset.

    ``kind`` selects what the *optimizer* targets; both attributes are still
    returned so both reporting blocks can be filled.
    """

    structural = structural_attribute(
        data.edge_index, int(data.num_nodes), quantile=degree_quantile
    )
    if feature_column is not None:
        return feature_attribute(data.x, feature_column), structural
    if kind == "none":
        return None, structural
    if kind == "degree":
        return None, structural
    if kind == "demographic":
        if demographic is None:
            raise ValueError(
                "--sensitive demographic requires a dataset with a protected "
                "attribute (FB100); use 'auto' or 'degree' otherwise"
            )
        return demographic, structural
    # auto
    return demographic, structural


def optimization_target(
    apply_to: str,
    demographic: SensitiveAttribute | None,
    structural: SensitiveAttribute,
) -> SensitiveAttribute:
    """Pick the attribute the differentiable fairness terms act on."""

    if apply_to == "demographic":
        if demographic is None:
            raise ValueError(
                "--fair-apply-to demographic requires a dataset with a protected attribute"
            )
        return demographic
    if apply_to == "structural":
        return structural
    return demographic if demographic is not None else structural
