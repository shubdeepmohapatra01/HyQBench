# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Metrics: an open interface, plus the ones this suite ships.

See :mod:`.base` for the interface and how to add a metric, in-tree or from
another package. Importing this package registers the built-in structural, CV
and stellar-rank metrics.
"""

from . import cv, stellar, structural  # noqa: F401  - imported for registration
from .base import (
    ENTRY_POINT_GROUP,
    Metric,
    MetricSpec,
    Need,
    compute,
    discover_plugins,
    get_metric_class,
    list_metrics,
    metric_specs,
    register_metric,
    structural_metrics,
)

__all__ = [
    "ENTRY_POINT_GROUP",
    "Metric",
    "MetricSpec",
    "Need",
    "compute",
    "discover_plugins",
    "get_metric_class",
    "list_metrics",
    "metric_specs",
    "register_metric",
    "structural_metrics",
]
