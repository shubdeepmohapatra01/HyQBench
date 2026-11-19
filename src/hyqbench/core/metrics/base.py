# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""The metric interface, its registry, and the driver that runs metrics.

A metric is any named quantity computed from a benchmark. The interface is
deliberately open: the suite ships structural, CV and non-Gaussianity metrics,
but a metric is just a class with a :class:`MetricSpec` and a ``compute``
method, so anyone can add one without touching this package.

Each metric declares what it :attr:`MetricSpec.needs`, which is what keeps the
cheap ones cheap. A metric needing only ``"tape"`` never causes a simulation;
asking for ``"density_matrix"`` runs the circuit once, cached across every
metric in the same pass.

Registering a metric in-tree::

    @register_metric
    class MeanPhotonNumber(Metric):
        spec = MetricSpec(
            name="mean_photon_number",
            needs=frozenset({"density_matrix"}),
            higher_is_better=None,
        )

        def compute(self, ctx):
            ...

Registering one from another package: expose it in the ``hyqbench.metrics``
entry-point group and call :func:`discover_plugins`.
"""

from __future__ import annotations

import abc
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from ..context import MetricContext
from ..device import DEFAULT_DEVICE

if TYPE_CHECKING:
    from ..benchmark import Benchmark

Need = Literal["tape", "state", "density_matrix", "samples"]
"""What a metric requires: the circuit alone, or a simulated quantity."""

ENTRY_POINT_GROUP = "hyqbench.metrics"
"""Entry-point group third-party metrics register themselves in."""


@dataclass(frozen=True)
class MetricSpec:
    """What a metric is called, what it needs, and how to read its value.

    Attributes:
        name: The registry key, e.g. ``"wigner_negativity"``.
        needs: Which quantities :meth:`Metric.compute` touches. Declaring this
            accurately is what lets the driver skip simulation entirely for
            structural metrics.
        higher_is_better: Whether larger values are better, or ``None`` when
            the metric is descriptive rather than a quality measure (a gate
            count is neither good nor bad).
        unit: Physical unit, if any.
        bounds: ``(low, high)`` when the value is bounded, else ``None``.
        description: One line shown in ``hyqbench metrics``.
    """

    name: str
    needs: frozenset[Need] = field(default_factory=frozenset)
    higher_is_better: bool | None = None
    unit: str | None = None
    bounds: tuple[float, float] | None = None
    description: str = ""


class Metric(abc.ABC):
    """Base class for every metric.

    Subclasses set :attr:`spec` and implement :meth:`compute`. Metrics are
    instantiated without arguments by the driver, so any tunable belongs in
    ``__init__`` with a default, and is passed through
    :func:`compute`'s ``options``.
    """

    spec: ClassVar[MetricSpec]

    @abc.abstractmethod
    def compute(self, ctx: MetricContext) -> Any:
        """Compute this metric's value from ``ctx``.

        Args:
            ctx: Lazy access to the tape and any simulated quantity.

        Returns:
            Usually a float; a dict when the metric is irreducibly
            multi-valued, e.g. a connectivity breakdown.
        """


_METRICS: dict[str, type[Metric]] = {}


def register_metric(cls: type[Metric]) -> type[Metric]:
    """Register a metric class under its ``spec.name``.

    Raises:
        ValueError: If the name is already taken by a different class.
    """
    name = cls.spec.name
    if name in _METRICS and _METRICS[name] is not cls:
        raise ValueError(
            f"Metric name {name!r} is already registered to {_METRICS[name].__qualname__}"
        )
    _METRICS[name] = cls
    return cls


def get_metric_class(name: str) -> type[Metric]:
    """Look up a registered metric class by name.

    Raises:
        KeyError: If no metric is registered under ``name``.
    """
    try:
        return _METRICS[name]
    except KeyError:
        known = ", ".join(sorted(_METRICS)) or "none"
        raise KeyError(f"Unknown metric {name!r}. Registered: {known}") from None


def list_metrics(need: Need | None = None) -> tuple[str, ...]:
    """Return registered metric names, optionally only those needing ``need``."""
    if need is None:
        return tuple(sorted(_METRICS))
    return tuple(sorted(n for n, c in _METRICS.items() if need in c.spec.needs))


def metric_specs() -> Mapping[str, MetricSpec]:
    """Return every registered metric's spec, keyed by name."""
    return {name: cls.spec for name, cls in sorted(_METRICS.items())}


def structural_metrics() -> tuple[str, ...]:
    """Return the metrics computable from the tape alone, without simulating."""
    return tuple(sorted(n for n, c in _METRICS.items() if c.spec.needs <= frozenset({"tape"})))


def discover_plugins() -> tuple[str, ...]:
    """Register metrics advertised by other installed packages.

    Looks in the ``hyqbench.metrics`` entry-point group. Each entry point must
    load to a :class:`Metric` subclass.

    Returns:
        The names of the metrics newly registered by this call.
    """
    from importlib.metadata import entry_points

    added: list[str] = []
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        cls = ep.load()
        if not (isinstance(cls, type) and issubclass(cls, Metric)):
            raise TypeError(
                f"Entry point {ep.name!r} in {ENTRY_POINT_GROUP} loaded "
                f"{cls!r}, which is not a Metric subclass"
            )
        if cls.spec.name not in _METRICS:
            register_metric(cls)
            added.append(cls.spec.name)
    return tuple(added)


def compute(
    benchmark: Benchmark,
    metrics: Iterable[str] | None = None,
    *,
    device: str = DEFAULT_DEVICE,
    cutoff: int | None = None,
    shots: int | None = None,
    options: Mapping[str, Mapping[str, Any]] | None = None,
    ctx: MetricContext | None = None,
) -> dict[str, Any]:
    """Compute metrics for ``benchmark``.

    Args:
        benchmark: The benchmark to measure.
        metrics: Metric names to compute. Defaults to the benchmark's
            ``default_metrics`` if it sets any, else every structural metric —
            so the default never costs a simulation.
        device: Backend for any simulation a metric needs.
        cutoff: Fock truncation; defaults to the benchmark's.
        shots: Shot count for sampled metrics, ``None`` for analytic.
        options: Per-metric constructor keyword arguments, keyed by metric name.
        ctx: An existing context to reuse, so a caller that has already
            simulated does not pay for it twice.

    Returns:
        The computed values, keyed by metric name.
    """
    names = (
        tuple(metrics)
        if metrics is not None
        else (benchmark.default_metrics or structural_metrics())
    )
    if ctx is None:
        ctx = MetricContext(benchmark, device=device, cutoff=cutoff, shots=shots)
    options = options or {}

    out: dict[str, Any] = {}
    for name in names:
        cls = get_metric_class(name)
        try:
            out[name] = cls(**options.get(name, {})).compute(ctx)
        except Exception as exc:
            raise RuntimeError(f"Metric {name!r} failed: {exc}") from exc
    return out
