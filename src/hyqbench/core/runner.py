# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Executing benchmarks and collecting their results.

The runner is what makes the suite device-parameterized: a benchmark names no
device, and this module binds one at execution time. It also owns the validity
verdict, so a single place decides whether a run's numbers can be trusted.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pennylane as qml

from .benchmark import Benchmark
from .context import MetricContext
from .device import DEFAULT_DEVICE, graph_decomposition, make_device
from .result import BenchmarkResult


def run_benchmark(
    benchmark: Benchmark,
    *,
    device: str = DEFAULT_DEVICE,
    cutoff: int | None = None,
    shots: int | None = None,
    metrics: Iterable[str] | None = None,
    metric_options: Mapping[str, Mapping[str, Any]] | None = None,
    device_kwargs: Mapping[str, Any] | None = None,
) -> BenchmarkResult:
    """Execute one benchmark and return its result record.

    Args:
        benchmark: The instance to run.
        device: Which hybridlane backend to execute on.
        cutoff: Fock truncation; defaults to the benchmark's.
        shots: Shot count; defaults to the benchmark's, ``None`` being analytic.
        metrics: Metric names to compute alongside the score. Defaults to the
            benchmark's ``default_metrics``.
        metric_options: Per-metric constructor keyword arguments.
        device_kwargs: Extra keyword arguments for the device.

    Returns:
        The :class:`~hyqbench.core.result.BenchmarkResult`, with ``valid``
        False if anything casts doubt on the numbers.
    """
    cutoff = cutoff if cutoff is not None else benchmark.resolve_cutoff()
    benchmark.check_cutoff(cutoff)
    shots = shots if shots is not None else benchmark.default_shots

    all_keys = list(benchmark.observables())
    isolated = benchmark.isolated_observables()
    stages: dict[Any, list[str]] = {}
    for key in all_keys:
        if key not in isolated:
            stages.setdefault(benchmark.stage_of(key), []).append(key)

    start = time.perf_counter()
    measured: dict[str, Any] = {}
    for stage, keys in stages.items():
        measured |= _execute_group(benchmark, keys, device, cutoff, shots, device_kwargs, stage)
    for key in all_keys:
        if key in isolated:
            stage = benchmark.stage_of(key)
            measured |= _execute_group(
                benchmark, [key], device, cutoff, shots, device_kwargs, stage
            )
    runtime = time.perf_counter() - start

    measured = {k: measured[k] for k in all_keys}
    measured |= benchmark.derived(measured)
    for key in benchmark.transient_observables:
        measured.pop(key, None)
    result = BenchmarkResult(
        spec=benchmark.spec,
        score=_checked_score(benchmark, benchmark.score(measured)),
        measured=measured,
        ideal=dict(benchmark.ideal()),
        device=device,
        cutoff=cutoff,
        shots=shots,
        runtime_s=runtime,
    )

    names = tuple(metrics) if metrics is not None else benchmark.default_metrics
    if names:
        from .metrics import compute

        ctx = MetricContext(benchmark, device=device, cutoff=cutoff, shots=shots)
        result.metrics = compute(benchmark, names, options=metric_options, ctx=ctx)
        _note_metric_limits(result)

    _check_against_ideal(benchmark, result)
    benchmark.check(result)
    return result


def _execute_group(
    benchmark: Benchmark,
    keys: Sequence[str],
    device: str,
    cutoff: int,
    shots: int | None,
    device_kwargs: Mapping[str, Any] | None,
    stage: Any = None,
) -> dict[str, Any]:
    """Execute one circuit measuring the observables named in ``keys``.

    Observables whose thunks queue gates get a group of their own, since those
    gates would otherwise disturb the state the rest are measured on. The
    circuit is prepared at ``stage`` (see :meth:`Benchmark.stage_of`).
    """
    kwargs = benchmark.device_wires() | dict(device_kwargs or {})
    dev = make_device(device, cutoff=cutoff, **kwargs)

    def qfunc() -> Any:
        benchmark.prepare_stage(stage)
        built = benchmark.observables()
        return tuple(built[k]() for k in keys)

    qnode = qml.QNode(qfunc, dev)
    if shots is not None:
        qnode = qml.set_shots(shots)(qnode)

    with graph_decomposition():
        raw = qnode()
    return _as_mapping(raw, keys)


def _checked_score(benchmark: Benchmark, value: Any) -> float:
    """Return ``value`` as a float, enforcing the suite-wide score convention.

    Every score lies in :math:`[0, 1]`, with 0 the worst and 1 the best, so
    scores mean the same thing across benchmarks. A value outside that range,
    or not finite, is a bug in the benchmark rather than a bad run, so it raises.
    """
    score = float(value)
    if not np.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(
            f"{type(benchmark).__name__}.score returned {score!r}; every score must be "
            "a finite number in [0, 1], 0 being worst and 1 best"
        )
    return score


def _as_mapping(raw: Any, keys: Sequence[str]) -> dict[str, Any]:
    """Pair a QNode's return value back up with the observable names."""
    if len(keys) == 1:
        values: Sequence[Any] = raw if isinstance(raw, tuple) else (raw,)
    else:
        values = raw
    return dict(zip(keys, values, strict=True))


def _check_against_ideal(benchmark: Benchmark, result: BenchmarkResult) -> None:
    r"""Invalidate a run whose measured values drift from their closed form.

    Any key a benchmark's :meth:`~hyqbench.core.benchmark.Benchmark.ideal`
    shares with its observables is compared against what was measured. This is
    the suite's guard against a Fock truncation too tight for the state being
    prepared: the score itself often looks plausible while a moment like
    :math:`\langle N \rangle` has already collapsed against the cutoff.
    """
    tol = benchmark.ideal_tolerance
    for key, expected in result.ideal.items():
        if key not in result.measured or not isinstance(expected, int | float):
            continue
        measured = float(np.real(result.measured[key]))
        scale = max(abs(float(expected)), 1e-12)
        deviation = abs(measured - float(expected)) / scale
        if deviation > tol:
            result.warn(
                f"Measured {key}={measured:.6g} deviates from the closed-form "
                f"{float(expected):.6g} by {deviation:.1%} (tolerance {tol:.1%}); "
                f"the Fock cutoff of {result.cutoff} is likely too small.",
                invalidates=True,
            )


def _note_metric_limits(result: BenchmarkResult) -> None:
    """Act on metrics that report on the trustworthiness of the run.

    ``cutoff_stability`` invalidates: if the energy moves when the truncation
    is doubled, the state did not fit and every number is suspect. A
    non-saturated ``stellar_rank_scaling`` only warns, because it undermines
    the rank itself without saying anything about the benchmark's score.
    """
    stability = result.metrics.get("cutoff_stability")
    if isinstance(stability, Mapping) and not stability.get("stable", True):
        result.warn(
            f"<N> moved by {stability.get('relative_change', 0):.1%} when the Fock "
            f"cutoff was doubled from {stability.get('cutoff')} to "
            f"{stability.get('doubled_cutoff')}; the state does not fit inside "
            "this truncation.",
            invalidates=True,
        )

    scaling = result.metrics.get("stellar_rank_scaling")
    if isinstance(scaling, Mapping) and not scaling.get("saturated", True):
        ranks = list(scaling.get("ranks", []))
        cutoffs = list(scaling.get("cutoffs", []))
        result.warn(
            f"Stellar rank has not saturated in the Fock cutoff (ranks {ranks} "
            f"at cutoffs {cutoffs}); treat it as a lower bound at this "
            "truncation, not as the state's rank."
        )


def run_suite(
    benchmarks: Iterable[Benchmark],
    **kwargs: Any,
) -> list[BenchmarkResult]:
    """Run several benchmarks with the same settings.

    Args:
        benchmarks: The instances to run, e.g. from
            :func:`~hyqbench.core.registry.iter_instances`.
        **kwargs: Passed through to :func:`run_benchmark`.

    Returns:
        One result per benchmark, in the order given.
    """
    return [run_benchmark(b, **kwargs) for b in benchmarks]
