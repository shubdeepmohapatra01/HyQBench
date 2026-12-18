r"""Binary-knapsack VQE on an echoed-conditional-displacement (ECD) ansatz.

A knapsack problem is written as a QUBO and its binary variables are encoded in
one qubit and two qumodes, the three wires one :class:`~hyqbench.templates.ECDLayer`
acts on:

* qumode ``m0`` holds the first :math:`b_0` items in binary, :math:`n_0 = \sum_i 2^i x_i`;
* the qubit holds the last item;
* qumode ``m1`` holds the slack variable in binary, :math:`n_1 = \sum_j 2^j y_j`.

The cost, diagonal in this Fock basis, is the penalized QUBO

.. math::

    H(x, y) = -\sum_i v_i x_i + \lambda\,\Big(W - \sum_i w_i x_i - \sum_j 2^j y_j\Big)^2,

whose minimum is the best assignment that fills the knapsack to capacity
:math:`W` (the slack absorbs any spare capacity). Fock levels outside the
encoding window :math:`n_0 < 2^{b_0}`, :math:`n_1 < 2^{b_1}` carry no QUBO
cost but a confinement penalty :math:`5\,(\text{excess})^2`, so leaked amplitude
cannot alias onto a valid assignment.

The instances and their optimized ansatz parameters come from the Sandia
study (hybridlane fork, ``sandia/ecd_vqe_sandia.py``); nothing is optimized
here. Each layer is

.. math::

    \mathrm{ECD}_{m_0}(\beta_1)\,R(\theta_1, \phi_1)\,
    \mathrm{ECD}_{m_1}(\beta_2)\,R(\theta_2, \phi_2).

==============  =====  =============  =====  =====  ==========
instance        items  |q, m0, m1>    H_opt  depth  P(optimal)
==============  =====  =============  =====  =====  ==========
``knapsack3``   3      |0, 1, 0>      -7     4      0.984
``knapsack4a``  4      |1, 3, 2>      -10    7      0.439
``knapsack4b``  4      |1, 1, 1>      -9     7      0.996
==============  =====  =============  =====  =====  ==========

``knapsack4a`` is kept as the instance the ansatz does not solve: it plateaus
at :math:`P(\text{optimal}) \approx 0.44` at depth 7 and did not improve with
depth 9 or more iterations in the original study.

**Score:** :math:`P(\text{optimal})`, the probability that measuring the qubit
and both qumodes returns the optimal assignment, slack included. Also reported:
``p_optimal_items``, the probability of the optimal *items* with any in-window
slack (the knapsack's answer is the item choice; the slack is auxiliary), the energy
:math:`\langle H\rangle`, the ratio :math:`\langle H\rangle / H_\mathrm{opt}`,
the probability of a feasible assignment (inside the window and within
capacity), and the confinement (probability inside the window).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from typing import Any

import hybridlane as hqml
import numpy as np

from ..core import Benchmark, Family, register
from ..core.scoring import clamp01
from ..templates import ECDLayer
from .ecd_vqe_params import PARAMS, STORED_CONFINEMENT, STORED_ENERGY

CONFINEMENT_PENALTY = 5.0
"""Coefficient of the quadratic penalty on Fock occupation past the window."""

SANDIA_CUTOFF = 64
"""Fock cutoff per qumode the parameters were optimized and verified at."""


@dataclass(frozen=True)
class KnapsackInstance:
    r"""A knapsack QUBO and its encoding on one qubit and two qumodes.

    Attributes:
        name: Instance label.
        values: Item values, to be maximized.
        weights: Item weights.
        capacity: Knapsack capacity :math:`W`.
        penalty: QUBO penalty weight :math:`\lambda`.
        bits_m0: Item bits on qumode ``m0``; the remaining item is on the qubit.
        bits_m1: Slack bits on qumode ``m1``.
    """

    name: str
    values: tuple[float, ...]
    weights: tuple[float, ...]
    capacity: float
    penalty: float
    bits_m0: int
    bits_m1: int

    @property
    def n_items(self) -> int:
        """Number of items."""
        return len(self.values)

    @property
    def window(self) -> tuple[int, int]:
        """Encoding window ``(levels on m0, levels on m1)``."""
        return 2**self.bits_m0, 2**self.bits_m1

    def decode(self, q: Any, n0: Any, n1: Any) -> tuple[list, list]:
        """Map ``(qubit, m0 Fock, m1 Fock)`` to item bits ``x`` and slack bits ``y``."""
        x = [(n0 >> b) & 1 for b in range(self.bits_m0)] + [q]
        y = [(n1 >> b) & 1 for b in range(self.bits_m1)]
        return x, y

    def qubo(self, x: Sequence, y: Sequence) -> Any:
        """Return the penalized QUBO cost of an assignment."""
        value = sum(v * xi for v, xi in zip(self.values, x, strict=True))
        weight = sum(w * xi for w, xi in zip(self.weights, x, strict=True))
        slack = sum(2**j * yj for j, yj in enumerate(y))
        return -value + self.penalty * (self.capacity - weight - slack) ** 2

    def item_weight(self, x: Sequence) -> Any:
        """Total weight of the selected items."""
        return sum(w * xi for w, xi in zip(self.weights, x, strict=True))

    def item_value(self, x: Sequence) -> Any:
        """Total value of the selected items."""
        return sum(v * xi for v, xi in zip(self.values, x, strict=True))

    @cached_property
    def optimum(self) -> dict[str, Any]:
        """Brute-force optimum over every in-window assignment."""
        p0, p1 = self.window
        best = None
        for q, n0, n1 in product(range(2), range(p0), range(p1)):
            x, y = self.decode(q, n0, n1)
            cost = float(self.qubo(x, y))
            if best is None or cost < best["h_opt"]:
                best = {"h_opt": cost, "target": (q, n0, n1), "items": tuple(x)}
        best["value"] = float(self.item_value(best["items"]))
        best["weight"] = float(self.item_weight(best["items"]))
        return best

    def cost_diagonal(self, cutoff: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(H, in_window, feasible)`` on the grid ``(qubit, m0, m1)``.

        ``H`` is the QUBO inside the window plus the confinement penalty
        outside it; ``feasible`` marks in-window assignments within capacity.
        """
        p0, p1 = self.window
        q, n0, n1 = np.meshgrid(np.arange(2), np.arange(cutoff), np.arange(cutoff), indexing="ij")
        x, y = self.decode(q, n0, n1)
        in_window = (n0 < p0) & (n1 < p1)
        excess = np.clip(n0 - (p0 - 1), 0, None) ** 2 + np.clip(n1 - (p1 - 1), 0, None) ** 2
        h = np.where(in_window, self.qubo(x, y), 0.0) + CONFINEMENT_PENALTY * excess
        feasible = in_window & (self.item_weight(x) <= self.capacity)
        return h.astype(float), in_window, feasible


INSTANCES: dict[str, KnapsackInstance] = {
    "knapsack3": KnapsackInstance("knapsack3", (7, 3, 4), (3, 2, 3), 3, 2, 2, 2),
    "knapsack4a": KnapsackInstance("knapsack4a", (2, 3, 1, 5), (1, 1, 4, 1), 5, 2, 3, 3),
    "knapsack4b": KnapsackInstance("knapsack4b", (4, 1, 2, 5), (1, 3, 4, 2), 4, 4, 3, 3),
}
"""The Sandia instances, with their stored parameters in :data:`PARAMS`."""

DEFAULT_INSTANCE = {3: "knapsack3", 4: "knapsack4b"}
"""Instance used for each size unless ``instance=`` is given."""


@register("ecd_vqe_knapsack", sizes=(3, 4))
class ECDKnapsackVQE(Benchmark):
    r"""Knapsack VQE on the ECD ansatz, evaluated at stored optimal parameters.

    Size is the number of items. The score is :math:`P(\text{optimal})`; see
    the module docstring for the encoding, the cost and the other reported
    quantities.
    """

    family = Family.VARIATIONAL
    size_label = "n_items"
    reference = (
        "Knapsack QUBO on the echoed-conditional-displacement ansatz; instances "
        "and optimized parameters from the Sandia study (hybridlane fork, "
        "sandia/ecd_vqe_sandia.py)."
    )
    default_cutoff = SANDIA_CUTOFF
    default_metrics = (
        "num_qubits",
        "num_qumodes",
        "qubit_gates",
        "hybrid_gates",
        "total_gates",
        "depth",
        "mean_photon_number",
    )
    transient_observables = frozenset({"state"})

    def __init__(
        self,
        size: int,
        *,
        instance: str | None = None,
        params: Sequence[Sequence[float]] | None = None,
        wires: tuple[Any, Any, Any] = ("q", "m0", "m1"),
    ) -> None:
        """Build the benchmark for a ``size``-item knapsack.

        Args:
            size: Number of items, 3 or 4.
            instance: Instance name from :data:`INSTANCES`; defaults to
                :data:`DEFAULT_INSTANCE` for the size.
            params: Ansatz parameters, one row of eight per layer. Defaults to
                the stored optimum for the instance.
            wires: ``(qubit, primary qumode, auxiliary qumode)``.
        """
        name = instance if instance is not None else DEFAULT_INSTANCE.get(int(size))
        super().__init__(
            size,
            instance=name,
            params=None if params is None else tuple(tuple(map(float, row)) for row in params),
            wires=tuple(wires),
        )

    def validate(self) -> None:
        """Check the instance exists, matches the size, and the parameters are rows of 8."""
        super().validate()
        name = self._params["instance"]
        if name not in INSTANCES:
            raise ValueError(f"unknown instance {name!r}; choose from {sorted(INSTANCES)}")
        if INSTANCES[name].n_items != self._size:
            raise ValueError(f"{name} has {INSTANCES[name].n_items} items, not {self._size}")
        params = self._params["params"]
        if params is not None and any(len(row) != 8 for row in params):
            raise ValueError("params must be rows of 8, one per ECD layer")

    @property
    def problem(self) -> KnapsackInstance:
        """The knapsack instance."""
        return INSTANCES[self.params["instance"]]

    @property
    def layer_params(self) -> np.ndarray:
        """Ansatz parameters, shape ``(depth, 8)``."""
        params = self.params["params"]
        return np.asarray(PARAMS[self.problem.name] if params is None else params, dtype=float)

    @property
    def n_layers(self) -> int:
        """Ansatz depth."""
        return len(self.layer_params)

    def wire_order(self) -> tuple[Any, ...]:
        """``(qubit, m0, m1)``, so the state reshapes to ``(2, d, d)``."""
        return self.params["wires"]

    def prepare(self) -> None:
        """Queue the ECD layers."""
        for row in self.layer_params:
            ECDLayer(*row, wires=list(self.params["wires"]))

    def observables(self) -> Mapping[str, Any]:
        """The joint state vector, in :meth:`wire_order`."""
        return {"state": lambda: hqml.state()}

    def probabilities(self, state: Any) -> np.ndarray:
        """Joint Fock-basis probabilities on the grid ``(qubit, m0, m1)``."""
        vec = np.asarray(state)
        d = round(np.sqrt(vec.size // 2))
        return np.abs(vec.reshape(2, d, d)) ** 2

    def derived(self, measured: Mapping[str, Any]) -> dict[str, Any]:
        """Energy, its ratio to the optimum, and the solution probabilities."""
        probs = self.probabilities(measured["state"])
        h, in_window, feasible = self.problem.cost_diagonal(probs.shape[1])
        energy = float(np.sum(probs * h))
        opt = self.problem.optimum
        q, n0, _ = opt["target"]
        p1 = self.problem.window[1]
        return {
            "energy": energy,
            "energy_ratio": energy / opt["h_opt"],
            "p_optimal": clamp01(float(probs[opt["target"]])),
            "p_optimal_items": clamp01(float(probs[q, n0, :p1].sum())),
            "p_feasible": clamp01(float(probs[feasible].sum())),
            "confinement": clamp01(float(probs[in_window].sum())),
        }

    def score(self, measured: Mapping[str, Any]) -> float:
        r"""Return :math:`P(\text{optimal})`."""
        return clamp01(measured["p_optimal"])

    def ideal(self) -> dict[str, Any]:
        """The optimum and the energy the original study reported."""
        opt = self.problem.optimum
        return {
            "h_opt": opt["h_opt"],
            "target": opt["target"],
            "optimal_items": opt["items"],
            "optimal_value": opt["value"],
            "reference_energy": STORED_ENERGY[self.problem.name],
            "reference_confinement": STORED_CONFINEMENT[self.problem.name],
        }
