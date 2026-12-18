# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""The suite's machinery: the benchmark interface, metrics, runner and reports."""

from .benchmark import Benchmark, BenchmarkSpec, Family, ObservableMap
from .context import MetricContext
from .device import BQ_DEVICE, DEFAULT_DEVICE, make_device
from .registry import (
    default_sizes,
    get_benchmark,
    get_benchmark_class,
    iter_instances,
    list_benchmarks,
    register,
    registry,
)
from .result import BenchmarkResult
from .runner import run_benchmark, run_suite

__all__ = [
    "BQ_DEVICE",
    "DEFAULT_DEVICE",
    "Benchmark",
    "BenchmarkResult",
    "BenchmarkSpec",
    "Family",
    "MetricContext",
    "ObservableMap",
    "default_sizes",
    "get_benchmark",
    "get_benchmark_class",
    "iter_instances",
    "list_benchmarks",
    "make_device",
    "register",
    "registry",
    "run_benchmark",
    "run_suite",
]
