"""Dataset loading and protected-attribute resolution."""

from .datasets import (
    CANONICAL_DATASETS,
    FB100_PREFIX,
    SPLIT_PROTOCOLS,
    DatasetBundle,
    available_datasets,
    canonicalize_dataset_name,
    dataset_summary,
    fb100_dataset_names,
    load_dataset,
    split_fingerprint,
)
from .fb100 import COLUMN_NAMES as FB100_COLUMN_NAMES
from .fb100 import TASK_SPECS as FB100_TASK_SPECS
from .fb100 import available_schools, load_fb100
from .sensitive import (
    SensitiveAttribute,
    demographic_attribute,
    feature_attribute,
    node_degrees,
    optimization_target,
    resolve,
    structural_attribute,
)

__all__ = [
    "CANONICAL_DATASETS",
    "FB100_COLUMN_NAMES",
    "FB100_PREFIX",
    "FB100_TASK_SPECS",
    "SPLIT_PROTOCOLS",
    "DatasetBundle",
    "SensitiveAttribute",
    "available_datasets",
    "available_schools",
    "canonicalize_dataset_name",
    "dataset_summary",
    "demographic_attribute",
    "fb100_dataset_names",
    "feature_attribute",
    "load_dataset",
    "load_fb100",
    "node_degrees",
    "optimization_target",
    "resolve",
    "split_fingerprint",
    "structural_attribute",
]
