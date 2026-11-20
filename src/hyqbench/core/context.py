# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Lazy access to the quantities metrics are computed from.

A :class:`MetricContext` is handed to every metric, and computes nothing until
asked. That laziness is what keeps structural metrics free: counting gates
never triggers a simulation, because the tape is available without one, while
asking for a reduced density matrix runs the circuit exactly once and caches
the result for every metric that needs it.

Reduced qumode states come from :func:`hybridlane.density_matrix`, so the
partial trace over the Fock-encoded qubit registers is the device's problem
rather than ours.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any

import hybridlane as hqml
import numpy as np
import pennylane as qml

from .device import DEFAULT_DEVICE, decompose_tape, graph_decomposition, make_device

if TYPE_CHECKING:
    from .benchmark import Benchmark


class MetricContext:
    """Everything a metric may need, computed on demand and cached.

    Attributes:
        benchmark: The benchmark being measured.
        device: Name of the backend used for any simulation.
        cutoff: The Fock truncation in use.
        shots: Shot count for sampled quantities, ``None`` for analytic.
    """

    def __init__(
        self,
        benchmark: Benchmark,
        *,
        device: str = DEFAULT_DEVICE,
        cutoff: int | None = None,
        shots: int | None = None,
    ) -> None:
        """Bind a benchmark and the settings any simulation should use."""
        self.benchmark = benchmark
        self.device = device
        self.cutoff = cutoff if cutoff is not None else benchmark.resolve_cutoff()
        self.shots = shots
        self._dm_cache: dict[tuple[Hashable, ...], np.ndarray] = {}
        self.cache: dict[str, Any] = {}
        """Scratch space for metrics to memoize intermediate work in.

        Keyed by the metric module's own name, so a metric group computing one
        expensive intermediate (a circuit walk, a Wigner grid) can share it
        across the individual scalars derived from it. Third-party metrics may
        use it the same way.
        """

    @cached_property
    def tape(self) -> Any:
        """The benchmark's measurement-free preparation tape."""
        return self.benchmark.circuit()

    @cached_property
    def wire_types(self) -> Any:
        """The benchmark's wires, classified into qubits and qumodes."""
        return hqml.wires.type_check(self.tape)

    @property
    def qubit_wires(self) -> Sequence[Hashable]:
        """The benchmark's qubit wires."""
        return list(self.wire_types.qubits)

    @property
    def qumode_wires(self) -> Sequence[Hashable]:
        """The benchmark's qumode wires."""
        return list(self.wire_types.qumodes)

    @cached_property
    def native_tape(self) -> Any:
        """The preparation tape as the device will actually execute it.

        Running the device's own preprocessing is what makes structural
        metrics meaningful: the logical tape for a state-preparation benchmark
        is often a single custom gate, and what a report should show is the
        native gates that gate expands into. Graph-based decomposition is
        enabled for the expansion, since that is how a benchmark's registered
        decompositions get applied.
        """
        return decompose_tape(self.tape, self.device, self.cutoff)

    def _qnode(self, measurement: Any) -> Any:
        """Build a QNode running :meth:`Benchmark.prepare` then ``measurement``."""
        dev = make_device(self.device, cutoff=self.cutoff, **self.benchmark.device_wires())

        def qfunc():
            self.benchmark.prepare()
            return measurement()

        return qml.QNode(qfunc, dev)

    def _execute(self, measurement: Any) -> Any:
        """Execute one measurement on this context's device."""
        with graph_decomposition():
            return self._qnode(measurement)()

    @cached_property
    def state(self) -> np.ndarray:
        """The full statevector after preparation."""
        return np.asarray(self._execute(hqml.state))

    def density_matrix(self, wires: Hashable | Sequence[Hashable]) -> np.ndarray:
        """Return the reduced density matrix on ``wires``, cached per subsystem.

        Args:
            wires: One wire label, or a sequence of them.

        Returns:
            The reduced density matrix as a complex array.
        """
        if isinstance(wires, str) or not isinstance(wires, list | tuple | set):
            key: tuple[Hashable, ...] = (wires,)
        else:
            key = tuple(wires)
        if key not in self._dm_cache:
            target = key[0] if len(key) == 1 else list(key)
            rho = self._execute(lambda: hqml.density_matrix(wires=target))
            self._dm_cache[key] = np.asarray(rho)
        return self._dm_cache[key]

    @cached_property
    def qumode_density_matrices(self) -> dict[Hashable, np.ndarray]:
        """The single-qumode reduced density matrix for every qumode."""
        return {w: self.density_matrix(w) for w in self.qumode_wires}
