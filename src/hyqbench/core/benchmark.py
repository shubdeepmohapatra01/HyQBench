# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""The benchmark interface that every member of the suite implements.

A benchmark is split into four pieces so that each can be used without the
others:

- :meth:`Benchmark.prepare` queues the state-preparation gates and nothing
  else. It carries no measurements and names no device, so structural metrics
  can analyse it without simulating anything and CV metrics can append
  whichever measurement they need.
- :meth:`Benchmark.observables` names the measurements the score is computed
  from. It returns *thunks* rather than measurement processes, so the
  processes get constructed inside the QNode's queue rather than leaking into
  whatever queue happens to be open at call time.
- :meth:`Benchmark.score` turns those measured values into a single number in
  :math:`[0, 1]`, where 1 is a perfect run. This is what makes benchmarks of
  different families comparable, and it is the one method a new benchmark has
  to think hardest about.
- :meth:`Benchmark.ideal` reports the closed-form reference the score should
  be read against, when one exists.

Size is deliberately a plain integer whose physical meaning is per-benchmark:
photon amplitude for the cat state, preparation rounds for GKP, register size
for state transfer, lattice sites for JCH, ansatz depth for the variational
benchmarks. Each subclass documents its own interpretation in
:attr:`Benchmark.size_label`, which is what reports and plots label the axis
with.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import hybridlane as hqml
import pennylane as qml
from pennylane.tape import QuantumScript

if TYPE_CHECKING:
    from .result import BenchmarkResult


class Family(StrEnum):
    """The kind of workload a benchmark represents.

    Used to group rows in reports and to pick sensible defaults: state
    preparation benchmarks score against a closed-form target state, whereas
    variational ones score against a known optimum.
    """

    STATE_PREP = "state_preparation"
    ALGORITHM = "algorithm"
    SIMULATION = "simulation"
    VARIATIONAL = "variational"


ObservableMap = Mapping[str, Callable[[], Any]]
"""Named measurement thunks, each constructing one measurement when called."""


@dataclass(frozen=True)
class BenchmarkSpec:
    """The identity of one concrete benchmark instance.

    Attributes:
        name: Registry key of the benchmark, e.g. ``"cat_state"``.
        family: Which :class:`Family` the workload belongs to.
        size: The scalability knob's value.
        size_label: What ``size`` means physically, e.g. ``"alpha"``.
        params: Any further knobs that are not the size.
        reference: Citation for the protocol being benchmarked.
    """

    name: str
    family: Family
    size: int
    size_label: str
    params: Mapping[str, Any] = field(default_factory=dict)
    reference: str = ""

    @property
    def instance_id(self) -> str:
        """A stable, filesystem-safe identifier, e.g. ``cat_state-alpha4``."""
        return f"{self.name}-{self.size_label}{self.size}"

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view of this spec."""
        return {
            "name": self.name,
            "family": str(self.family),
            "size": self.size,
            "size_label": self.size_label,
            "params": dict(self.params),
            "reference": self.reference,
            "instance_id": self.instance_id,
        }


class Benchmark(abc.ABC):
    r"""Base class for every benchmark in the suite.

    Subclasses set the class-level metadata, then implement
    :meth:`prepare`, :meth:`observables` and :meth:`score`.

    Attributes:
        name: Registry key. Set by :func:`~hyqbench.core.registry.register`.
        family: Which :class:`Family` the workload belongs to.
        size_label: The physical meaning of ``size`` for this benchmark.
        reference: Citation for the protocol.
        default_cutoff: Fock truncation used when the caller gives none. Must
            be a power of two for ``bosonicqiskit.hybrid``.
        default_shots: Shot count used when the caller gives none; ``None``
            means analytic.
        default_metrics: Metric names computed by default for this benchmark.
        ideal_tolerance: How far a measured value may drift from its
            closed-form counterpart before the run is flagged invalid.
        transient_observables: Observables measured only so that
            :meth:`derived` can compute from them (a reduced density matrix,
            say). The runner drops them from the result once :meth:`derived`
            has run, so reports carry the derived scalar, not the raw array.
    """

    name: ClassVar[str] = ""
    family: ClassVar[Family]
    size_label: ClassVar[str] = "size"
    reference: ClassVar[str] = ""
    default_cutoff: ClassVar[int] = 256
    default_shots: ClassVar[int | None] = None
    default_metrics: ClassVar[tuple[str, ...]] = ()
    ideal_tolerance: ClassVar[float] = 0.05
    """Relative drift from :meth:`ideal` that invalidates a run."""
    transient_observables: ClassVar[frozenset[str]] = frozenset()
    """Observables dropped from the result after :meth:`derived` has used them."""

    def __init__(self, size: int, **params: Any) -> None:
        """Build one instance of this benchmark.

        Args:
            size: The scalability knob; see :attr:`size_label`.
            **params: Further benchmark-specific knobs.
        """
        self._size = int(size)
        self._params = dict(params)
        self.validate()

    def validate(self) -> None:
        """Check ``size`` and ``params``, raising :class:`ValueError` if unusable.

        The default implementation only rejects a non-positive size. Subclasses
        that have further constraints should override it and call
        ``super().validate()``.
        """
        if self._size <= 0:
            raise ValueError(f"{type(self).__name__}: size must be positive, got {self._size}")

    @property
    def size(self) -> int:
        """The scalability knob's value."""
        return self._size

    @property
    def params(self) -> Mapping[str, Any]:
        """Read-only view of the non-size knobs."""
        return MappingProxyType(self._params)

    @property
    def spec(self) -> BenchmarkSpec:
        """The identity of this instance."""
        return BenchmarkSpec(
            name=self.name or type(self).__name__,
            family=self.family,
            size=self._size,
            size_label=self.size_label,
            params=dict(self._params),
            reference=self.reference,
        )

    @abc.abstractmethod
    def prepare(self) -> None:
        """Queue the state-preparation gates, and no measurements.

        Called inside a queuing context, so implementations just apply gates
        the way a plain PennyLane quantum function would.
        """

    @abc.abstractmethod
    def observables(self) -> ObservableMap:
        """Return the named measurements that :meth:`score` consumes.

        Each value is a zero-argument callable constructing one measurement
        process, so that construction happens inside the QNode's queue::

            {"z": lambda: hqml.expval(qml.Z("q"))}

        A thunk may also queue *gates* before returning its measurement, which
        is how properties with no direct observable get measured exactly — a
        parity or stabilizer expectation read off a fresh ancilla::

            def stabilizer():
                qml.H("anc")
                hqml.ConditionalDisplacement(alpha, 0, ["anc", "m"])
                qml.H("anc")
                return hqml.expval(qml.Z("anc"))

        Such a thunk disturbs the state, so it cannot share a circuit with
        other observables. :meth:`isolated_observables` detects that and the
        runner gives each one its own execution; nothing needs declaring.
        """

    def wire_order(self) -> tuple[Any, ...] | None:
        """Return the device wire order, or ``None`` to let the device infer it.

        A device built without ``wires=`` orders them by first use in the
        *decomposed* circuit, which a template is free to reshuffle. That is
        harmless for observables addressed by wire label, but a raw
        ``hqml.state()`` is indexed by position, so a benchmark reading one
        must pin the order here. List only wires the circuit uses: an idle wire
        has no inferable type and the device rejects it.
        """
        return None

    def device_wires(self) -> dict[str, Any]:
        """Return the ``wires=`` keyword for :func:`make_device`, if any."""
        order = self.wire_order()
        return {} if order is None else {"wires": list(order)}

    def stage_of(self, key: str) -> Any:  # noqa: ARG002
        """Return the stage the observable ``key`` is measured at.

        Most benchmarks measure everything on the one prepared state, the
        default stage ``None``. A benchmark that scores a *time series* (the
        state after each Trotter step, say) returns a different stage per
        point, and :meth:`prepare_stage` builds the circuit for each. Observables
        sharing a stage share a circuit; each stage is executed separately.
        """
        return None

    def prepare_stage(self, stage: Any) -> None:
        """Queue the state-preparation gates for ``stage``.

        The default stage ``None`` is :meth:`prepare`, so a benchmark that
        never overrides :meth:`stage_of` behaves exactly as before. Structural
        metrics always describe :meth:`prepare`, the benchmark's full circuit.
        """
        if stage is not None:
            raise ValueError(f"{type(self).__name__} has no stage {stage!r}")
        self.prepare()

    def isolated_observables(self) -> frozenset[str]:
        """Return the observables that need a circuit of their own.

        An observable whose thunk queues gates — an ancilla gadget measuring a
        parity or stabilizer — changes the state those gates act on, so any
        other observable measured in the same circuit would see the disturbed
        state rather than the prepared one. This probes each thunk in a
        throwaway queue and reports which ones queue operations.
        """
        from pennylane.operation import Operator

        isolated = set()
        for name, thunk in self.observables().items():
            with qml.queuing.AnnotatedQueue() as q:
                thunk()
            if any(isinstance(item, Operator) for item in q.queue):
                isolated.add(name)
        return frozenset(isolated)

    @abc.abstractmethod
    def score(self, measured: Mapping[str, Any]) -> float:
        """Collapse measured values into one number in :math:`[0, 1]`.

        Args:
            measured: The values of :meth:`observables`, keyed the same way.

        Returns:
            A score where 1 is a perfect run and 0 is a useless one.
        """

    def derived(self, measured: Mapping[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        """Return quantities computed from the measured ones.

        Merged into ``measured`` by the runner before scoring, so a derived
        value can be scored on and guarded against :meth:`ideal` exactly like a
        directly measured one. Use it for a linear combination that would
        otherwise need a composite observable — expectation values add, so
        summing afterwards is equivalent and avoids building an operator over
        mixed-dimension wires.
        """
        return {}

    def ideal(self) -> dict[str, Any]:
        """Return the closed-form reference values for this instance.

        Keys that match :meth:`observables` are compared against the measured
        values in reports. A benchmark with no closed form returns ``{}``.
        """
        return {}

    def resolve_cutoff(self) -> int:
        """Return the Fock truncation to use when the caller names none.

        Defaults to :attr:`default_cutoff`. Override it when the right cutoff
        follows from the instance's own parameters — a benchmark whose
        dynamics conserves excitation number, for instance, knows exactly how
        many Fock levels it needs and does not have to guess high.
        """
        return self.default_cutoff

    def check_cutoff(self, cutoff: int) -> None:  # noqa: ARG002
        """Reject a Fock truncation this benchmark knows cannot work.

        Called by the runner once the cutoff is resolved. The default accepts
        anything; override it when the instance's parameters imply a hard
        requirement, so a caller gets a clear error instead of a quietly wrong
        number. Raise :class:`ValueError` to reject.

        Deliberately a concrete no-op rather than abstract: most benchmarks
        have nothing to check, and forcing every one to write an empty
        override would be noise.
        """
        return

    def check(self, result: BenchmarkResult) -> None:  # noqa: ARG002
        """Attach benchmark-specific validity warnings to a finished run.

        Called by the runner after the closed-form guard against :meth:`ideal`,
        for checks that guard cannot express: a threshold on a diagnostic
        rather than agreement with a reference value, e.g. Fock population
        near the cutoff. Use ``result.warn(..., invalidates=True)`` to mark the
        run invalid. The default does nothing.
        """
        return

    def circuit(
        self,
        *,
        decompose: bool = False,
        device: str | None = None,
        cutoff: int | None = None,
    ) -> QuantumScript:
        """Return this benchmark's circuit as a plain PennyLane tape.

        The tape carries no measurements, so it can be reused as the prefix of
        any circuit: append your own measurements, extend it with more gates,
        transform it, or draw it.

        Args:
            decompose: When True, expand the circuit into the gates the device
                will really execute instead of leaving custom gates intact.
            device: Backend whose native gate set to target when
                ``decompose`` is set. Defaults to the suite's default device.
            cutoff: Fock truncation used for the expansion. Defaults to the
                benchmark's.

        Returns:
            A :class:`~pennylane.tape.QuantumScript`.
        """
        with qml.queuing.AnnotatedQueue() as q:
            self.prepare()
        tape = QuantumScript.from_queue(q)
        if not decompose:
            return tape

        from .device import DEFAULT_DEVICE, decompose_tape

        return decompose_tape(
            tape,
            device or DEFAULT_DEVICE,
            cutoff if cutoff is not None else self.resolve_cutoff(),
        )

    def qnode(
        self,
        measurements: Callable[[], Any] | None = None,
        *,
        device: str | None = None,
        cutoff: int | None = None,
        shots: int | None = None,
        **device_kwargs: Any,
    ) -> Any:
        """Return an executable QNode for this benchmark.

        Args:
            measurements: A callable queueing the measurements to return. When
                omitted, the benchmark's observables that can share one
                circuit are used — see the note below.
            device: Backend to bind. Defaults to the suite's default.
            cutoff: Fock truncation. Defaults to the benchmark's.
            shots: Shot count, ``None`` being analytic.
            **device_kwargs: Further device keyword arguments.

        Returns:
            A :class:`~pennylane.QNode` ready to call.

        Note:
            A QNode is one circuit, so the default measurements exclude any
            observable that :meth:`isolated_observables` flags as needing its
            own — an ancilla gadget would otherwise disturb the state the
            others are measured on. Pass such an observable explicitly, or use
            :meth:`run`, which executes each in its own circuit.

        Note:
            Graph-based decomposition must be enabled for a benchmark's custom
            gates to expand into native ones. This QNode enables it for its own
            execution; a QNode you build yourself around :meth:`prepare` needs
            :func:`pennylane.decomposition.enable_graph` first.
        """
        from .device import DEFAULT_DEVICE, graph_decomposition, make_device

        dev = make_device(
            device or DEFAULT_DEVICE,
            cutoff=cutoff if cutoff is not None else self.resolve_cutoff(),
            **(self.device_wires() | device_kwargs),
        )
        observables = measurements or self._default_measurements

        def qfunc() -> Any:
            self.prepare()
            return observables()

        qnode = qml.QNode(qfunc, dev)
        resolved_shots = shots if shots is not None else self.default_shots
        if resolved_shots is not None:
            qnode = qml.set_shots(resolved_shots)(qnode)

        original = qnode.__call__

        def call(*args: Any, **kwargs: Any) -> Any:
            with graph_decomposition():
                return original(*args, **kwargs)

        qnode.__call__ = call  # ty:ignore[invalid-assignment]
        return qnode

    def _default_measurements(self) -> Any:
        """Queue and return the observables that can share one circuit."""
        isolated = self.isolated_observables()
        built = self.observables()
        keys = [k for k in built if k not in isolated]
        if not keys:
            raise ValueError(
                f"{type(self).__name__}: every observable needs its own circuit "
                f"({sorted(isolated)}), so there is no default set. Pass "
                "`measurements` explicitly, or use run()."
            )
        return tuple(built[k]() for k in keys)

    def draw(self, *, decompose: bool = False, **kwargs: Any) -> str:
        """Return a text drawing of this benchmark's circuit.

        Args:
            decompose: Draw the decomposed circuit rather than the logical one.
            **kwargs: Passed through to :func:`pennylane.drawer.tape_text`.

        Returns:
            The drawing, as a string.

        Note:
            For the matplotlib rendering with CV-DV wire styling, use
            :meth:`draw_mpl`.
        """
        return qml.drawer.tape_text(self.circuit(decompose=decompose), **kwargs)

    def draw_mpl(
        self, *, expansion: int | None = 0, decimals: int | None = 2, **kwargs: Any
    ) -> tuple[Any, Any]:
        """Draw this benchmark's circuit with :func:`hybridlane.draw_mpl`.

        The circuit is the one :meth:`qnode` builds, so it ends in the
        benchmark's own measurements, and wires carry hybridlane's qubit and
        qumode icons.

        Args:
            expansion: How far to expand: ``0`` draws the logical gates,
                ``k`` expands custom gates ``k`` levels (``1`` shows a
                protocol's building blocks), ``None`` draws the native gates
                the device executes.
            decimals: Digits shown for gate parameters; ``None`` hides them.
            **kwargs: Passed through to :func:`hybridlane.draw_mpl`.

        Returns:
            The matplotlib ``(figure, axes)``.
        """
        from .device import graph_decomposition

        qnode = self.qnode()
        with graph_decomposition():
            if expansion is None:
                return hqml.draw_mpl(qnode, level="device", decimals=decimals, **kwargs)()
            if expansion > 0:
                qnode = qml.transforms.decompose(qnode, max_expansion=expansion)
            return hqml.draw_mpl(qnode, level="user", decimals=decimals, **kwargs)()

    def wire_types(self) -> hqml.wires.TypeCheckResult:
        """Classify this benchmark's wires into qubits and qumodes."""
        return hqml.wires.type_check(self.circuit())

    def run(self, **kwargs: Any) -> BenchmarkResult:
        """Execute this benchmark. See :func:`~hyqbench.core.runner.run_benchmark`."""
        from .runner import run_benchmark

        return run_benchmark(self, **kwargs)

    def features(self, metrics: tuple[str, ...] | None = None, **kwargs: Any) -> dict[str, Any]:
        """Compute metrics for this benchmark. See :func:`~hyqbench.core.metrics.compute`."""
        from .metrics import compute

        return compute(self, metrics=metrics, **kwargs)

    def __repr__(self) -> str:
        """Show the registry name, size and any extra params."""
        extra = "".join(f", {k}={v!r}" for k, v in self._params.items())
        return f"{type(self).__name__}({self.size_label}={self._size}{extra})"
