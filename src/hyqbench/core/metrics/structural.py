# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Structural metrics, read off the circuit without simulating it.

These are the CV-DV analogue of the structural half of SuperMarQ's feature
vector: register sizes, how the gates divide between the qubit, qumode and
hybrid sectors, depth, parallelism and connectivity.

They are computed on the *decomposed* circuit, the one the device will really
execute. A state-preparation benchmark's logical tape is often a single custom
gate, so counting that would say nothing; what matters is the native gates it
expands into.

Unlike HyQBench's originals, which guessed at a register's type from its name
(``qmode``, ``cv``, ``osc``, ...), these classify wires with
:func:`hybridlane.wires.type_check`, so the split is the one hybridlane itself
derives from each gate's type signature.
"""

from __future__ import annotations

from collections.abc import Hashable
from itertools import combinations
from typing import Any

from .base import Metric, MetricSpec, register_metric

_CACHE_KEY = "structural"

_SKIP = frozenset({"Barrier", "Snapshot", "WireCut"})


def circuit_structure(ctx: Any) -> dict[str, Any]:
    """Walk the tape once, classifying every gate and wire pair.

    Cached on the context, so the individual scalars below share one walk.

    Args:
        ctx: The metric context.

    Returns:
        Counts of gates and connections by sector, plus depth.
    """
    if _CACHE_KEY in ctx.cache:
        return ctx.cache[_CACHE_KEY]

    qubits = set(ctx.qubit_wires)
    qumodes = set(ctx.qumode_wires)

    counts = {"qubit_gates": 0, "qumode_gates": 0, "hybrid_gates": 0}
    entangling = 0
    edges: dict[str, set[tuple[str, str]]] = {
        "qubit_qubit": set(),
        "qubit_qumode": set(),
        "qumode_qumode": set(),
    }
    entangling_by_sector = {"qubit_qubit": 0, "qubit_qumode": 0, "qumode_qumode": 0}
    last_layer: dict[Hashable, int] = {}
    layer_sizes: dict[int, int] = {}

    for op in ctx.native_tape.operations:
        if type(op).__name__ in _SKIP:
            continue
        wires = list(op.wires)
        touches_qubit = any(w in qubits for w in wires)
        touches_qumode = any(w in qumodes for w in wires)

        if touches_qubit and touches_qumode:
            counts["hybrid_gates"] += 1
        elif touches_qumode:
            counts["qumode_gates"] += 1
        elif touches_qubit:
            counts["qubit_gates"] += 1

        # As-soon-as-possible layering: a gate lands one layer after the
        # latest gate on any of its wires.
        layer = 1 + max((last_layer.get(w, 0) for w in wires), default=0)
        for w in wires:
            last_layer[w] = layer
        layer_sizes[layer] = layer_sizes.get(layer, 0) + 1

        if len(wires) < 2:
            continue
        entangling += 1
        if touches_qubit and touches_qumode:
            entangling_by_sector["qubit_qumode"] += 1
        elif touches_qumode:
            entangling_by_sector["qumode_qumode"] += 1
        elif touches_qubit:
            entangling_by_sector["qubit_qubit"] += 1
        for a, b in combinations(wires, 2):
            sector = _sector(a, b, qubits, qumodes)
            if sector is not None:
                edges[sector].add(_edge(a, b))

    total = sum(counts.values())
    depth = _depth(ctx.native_tape)

    structure = {
        **counts,
        "total_gates": total,
        "entangling_gates": entangling,
        "entangling_by_sector": entangling_by_sector,
        "max_gates_per_layer": max(layer_sizes.values(), default=0),
        "depth": depth,
        "connectivity": {k: len(v) for k, v in edges.items()},
    }
    ctx.cache[_CACHE_KEY] = structure
    return structure


def _edge(a: Hashable, b: Hashable) -> tuple[str, str]:
    """Return an order-independent key for the wire pair ``(a, b)``."""
    sa, sb = str(a), str(b)
    return (sa, sb) if sa <= sb else (sb, sa)


def _sector(a: Hashable, b: Hashable, qubits: set[Hashable], qumodes: set[Hashable]) -> str | None:
    """Classify the wire pair ``(a, b)`` into one of the three sectors."""
    a_mode, b_mode = a in qumodes, b in qumodes
    a_bit, b_bit = a in qubits, b in qubits
    if a_mode and b_mode:
        return "qumode_qumode"
    if a_bit and b_bit:
        return "qubit_qubit"
    if (a_mode and b_bit) or (a_bit and b_mode):
        return "qubit_qumode"
    return None


def _depth(tape: Any) -> int:
    """Return the tape's critical-path depth, or 0 if it cannot be computed."""
    try:
        return int(tape.graph.get_depth())
    except Exception:
        return 0


def _scalar_metric(
    name: str,
    getter: Any,
    description: str,
    *,
    higher_is_better: bool | None = None,
    bounds: tuple[float, float] | None = None,
) -> type[Metric]:
    """Build and register a metric that reads one key out of the circuit walk."""

    class _Structural(Metric):
        spec = MetricSpec(
            name=name,
            needs=frozenset({"tape"}),
            higher_is_better=higher_is_better,
            bounds=bounds,
            description=description,
        )

        def compute(self, ctx: Any) -> Any:
            return getter(circuit_structure(ctx), ctx)

    _Structural.__name__ = "".join(part.title() for part in name.split("_"))
    _Structural.__qualname__ = _Structural.__name__
    return register_metric(_Structural)


NumQubits = _scalar_metric(
    "num_qubits", lambda _s, ctx: len(ctx.qubit_wires), "Number of qubit wires."
)
NumQumodes = _scalar_metric(
    "num_qumodes", lambda _s, ctx: len(ctx.qumode_wires), "Number of qumode wires."
)
Depth = _scalar_metric("depth", lambda s, _c: s["depth"], "Circuit critical-path depth.")
TotalGates = _scalar_metric("total_gates", lambda s, _c: s["total_gates"], "Total number of gates.")
QubitGates = _scalar_metric(
    "qubit_gates", lambda s, _c: s["qubit_gates"], "Gates acting only on qubits."
)
QumodeGates = _scalar_metric(
    "qumode_gates", lambda s, _c: s["qumode_gates"], "Gates acting only on qumodes."
)
HybridGates = _scalar_metric(
    "hybrid_gates",
    lambda s, _c: s["hybrid_gates"],
    "Gates coupling a qubit to a qumode.",
)
EntanglingGates = _scalar_metric(
    "entangling_gates",
    lambda s, _c: s["entangling_gates"],
    "Gates acting on two or more wires.",
)


@register_metric
class HybridRatio(Metric):
    """Fraction of gates that couple the qubit and qumode sectors."""

    spec = MetricSpec(
        name="hybrid_ratio",
        needs=frozenset({"tape"}),
        bounds=(0.0, 1.0),
        description="Fraction of gates coupling a qubit to a qumode.",
    )

    def compute(self, ctx: Any) -> float:
        """Return hybrid gates over total gates, or 0 for an empty circuit."""
        s = circuit_structure(ctx)
        return s["hybrid_gates"] / s["total_gates"] if s["total_gates"] else 0.0


@register_metric
class Parallelism(Metric):
    """Average number of gates per circuit layer."""

    spec = MetricSpec(
        name="parallelism",
        needs=frozenset({"tape"}),
        description="Average gates per layer (total gates / depth).",
    )

    def compute(self, ctx: Any) -> float:
        """Return gates per layer, or 0 when the depth is unknown."""
        s = circuit_structure(ctx)
        return s["total_gates"] / s["depth"] if s["depth"] else 0.0


MaxGatesPerLayer = _scalar_metric(
    "max_gates_per_layer",
    lambda s, _c: s["max_gates_per_layer"],
    "Largest number of gates in one as-soon-as-possible layer.",
)


@register_metric
class EntanglingBySector(Metric):
    """Multi-wire gates, split by the sectors they couple.

    A gate touching both a qubit and a qumode counts as ``qubit_qumode``;
    otherwise it is ``qubit_qubit`` or ``qumode_qumode``. Ported from
    HyQBench v1's ``count_entangling_gates``.
    """

    spec = MetricSpec(
        name="entangling_by_sector",
        needs=frozenset({"tape"}),
        description="Multi-wire gates by sector (qubit-qubit, qubit-qumode, qumode-qumode).",
    )

    def compute(self, ctx: Any) -> dict[str, int]:
        """Return the per-sector count of multi-wire gates."""
        return dict(circuit_structure(ctx)["entangling_by_sector"])


@register_metric
class Connectivity(Metric):
    """Count of distinct wire pairs coupled, split by sector."""

    spec = MetricSpec(
        name="connectivity",
        needs=frozenset({"tape"}),
        description="Distinct coupled wire pairs, by sector.",
    )

    def compute(self, ctx: Any) -> dict[str, int]:
        """Return the per-sector count of distinct coupled wire pairs."""
        return dict(circuit_structure(ctx)["connectivity"])
