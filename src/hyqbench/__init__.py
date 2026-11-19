# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""HyQBench: a benchmarking suite for hybrid CV-DV quantum computation.

Every benchmark implements one interface — prepare a circuit, measure some
observables, score the result on :math:`[0, 1]` — so workloads as different as
cat-state preparation and a variational optimization can sit in the same table
and on the same radar plot.

Running one benchmark::

    >>> import hyqbench
    >>> bench = hyqbench.get_benchmark("cat_state", size=4)
    >>> result = bench.run()
    >>> result.score > 0.9
    True

Benchmarks name no device. The runner binds one, defaulting to hybridlane's
pure-Python ``default.hybrid``, so the same benchmark can be run analytically,
on Bosonic Qiskit, or examined structurally without being executed at all::

    >>> bench.features()["hybrid_gates"]
    2

See :mod:`hyqbench.core.metrics` for the metric interface, which is open: the
suite ships structural, CV and stellar-rank metrics, and anything else can be
registered in-tree or from another package.
"""

from . import benchmarks
from .core import (
    BQ_DEVICE,
    DEFAULT_DEVICE,
    Benchmark,
    BenchmarkResult,
    BenchmarkSpec,
    Family,
    MetricContext,
    default_sizes,
    get_benchmark,
    get_benchmark_class,
    iter_instances,
    list_benchmarks,
    make_device,
    register,
    registry,
    run_benchmark,
    run_suite,
)
from .core.metrics import (
    Metric,
    MetricSpec,
    discover_plugins,
    list_metrics,
    metric_specs,
    register_metric,
)

__version__ = "0.1.0"

__all__ = [
    "BQ_DEVICE",
    "DEFAULT_DEVICE",
    "Benchmark",
    "BenchmarkResult",
    "BenchmarkSpec",
    "Family",
    "Metric",
    "MetricContext",
    "MetricSpec",
    "__version__",
    "benchmarks",
    "default_sizes",
    "discover_plugins",
    "get_benchmark",
    "get_benchmark_class",
    "iter_instances",
    "list_benchmarks",
    "list_metrics",
    "make_device",
    "metric_specs",
    "register",
    "register_metric",
    "registry",
    "run_benchmark",
    "run_suite",
]
