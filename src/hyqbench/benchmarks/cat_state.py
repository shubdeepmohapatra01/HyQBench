# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Cat state preparation, mediated by an ancilla qubit.

Prepares :math:`\ket{\mathrm{cat}} = \mathcal{N}(\ket{\alpha} + \ket{-\alpha})`
on a qumode using two conditional displacements driven by an ancilla qubit,
rather than writing the superposition in at the wavefunction level. What the
benchmark measures is how well that *circuit* does it: the ancilla ends up
disentangled only to the extent the protocol worked, so the ancilla's
:math:`\langle Z \rangle` reports the preparation fidelity directly, against a
closed form that improves as :math:`\alpha^{-2}`.

Size is the coherent amplitude :math:`\alpha`. Larger states are easier for
this protocol but need more Fock levels, which is exactly the trade-off the
suite is built to expose.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import hybridlane as hqml
import numpy as np
import pennylane as qml
from hybridlane.ops import Hybrid
from pennylane.decomposition.resources import adjoint_resource_rep
from pennylane.operation import Operation, Operator
from pennylane.typing import TensorLike
from pennylane.wires import Wires, WiresLike
from scipy.special import gammaln

from ..core import Benchmark, Family, register
from ..core.scoring import clamp01, real

# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


class HybridCatState(Operation, Hybrid):
    r"""Cat-state preparation on a qumode, driven by an ancilla qubit.

    .. math::

        \ket{\psi} = \mathcal{N}\left(\ket{\alpha} + \ket{-\alpha}\right)

    where :math:`\alpha = a e^{i\phi}`, with preparation fidelity

    .. math::

        F \approx 1 - \frac{\pi^2}{64\alpha^2}.

    The decomposition is two conditional displacements:

    1. :math:`\sigma_x` controlled: :math:`H \; CD_z(a, \phi) \; H`
    2. :math:`\sigma_y` controlled:
       :math:`S^\dagger \; H \; CD_z(b, -\phi + \pi/2) \; H \; S`

    with correction amplitude :math:`b = \pi / (8a)`.

    The ``wires`` attribute is ``(qubit, qumode)``.

    Note:
        Named ``HybridCatState`` rather than ``CatState`` because PennyLane
        already ships a CV state-prep operation by that name, and an
        ``Operation``'s ``name`` defaults to its class name. The bosonic-qiskit
        device resolves gates by name, so a collision here does not raise an
        import error — it silently skips decomposition and then fails with
        ``DeviceError: Unsupported hybrid operation CatState``.
    """

    num_wires = 2
    num_params = 2
    type_signature = (hqml.wires.Qubit(), hqml.wires.Qumode())
    grad_method = None

    resource_keys: ClassVar = set()

    def __init__(
        self,
        a: TensorLike,
        phi: TensorLike,
        wires: WiresLike = None,
        id: str | None = None,
    ):
        """Prepare a cat state of amplitude ``a`` and phase ``phi``."""
        super().__init__(a, phi, wires=wires, id=id)

    @staticmethod
    def compute_decomposition(
        *params: TensorLike,
        wires: WiresLike | None = None,
        **_hyperparameters: dict[str, Any],
    ) -> list[Operator]:
        """Return the two-conditional-displacement decomposition."""
        a, phi = params
        b = np.pi / (8 * a)  # ty:ignore[unsupported-operator]
        q = Wires(wires)[0]
        return [
            qml.H(q),
            hqml.ConditionalDisplacement(a, phi, wires),
            qml.H(q),
            qml.adjoint(qml.S)(q),
            qml.H(q),
            hqml.ConditionalDisplacement(
                b,
                -phi + np.pi / 2,  # ty:ignore[unsupported-operator]
                wires,
            ),
            qml.H(q),
            qml.S(q),
        ]

    @property
    def resource_params(self) -> dict[str, Any]:
        """This gate's decomposition does not depend on its parameters."""
        return {}

    def label(self, decimals=None, base_label=None, cache=None):
        """Label the gate ``Cat`` in circuit drawings."""
        return super().label(decimals=decimals, base_label=base_label or "Cat", cache=cache)


@qml.register_resources(
    {
        qml.H: 4,
        qml.S: 1,
        adjoint_resource_rep(qml.S): 1,
        hqml.ConditionalDisplacement: 2,
    }
)
def _hybrid_catstate_decomp(*params, wires, **_):
    """Mirror of :meth:`HybridCatState.compute_decomposition` for the solver."""
    a, phi = params
    q = wires[0]

    qml.H(q)
    hqml.ConditionalDisplacement(a, phi, wires)
    qml.H(q)

    qml.adjoint(qml.S)(q)
    qml.H(q)
    b = np.pi / (8 * a)
    hqml.ConditionalDisplacement(b, -phi + np.pi / 2, wires)
    qml.H(q)
    qml.S(q)


qml.add_decomps(HybridCatState, _hybrid_catstate_decomp)


# ---------------------------------------------------------------------------
# Closed-form references
# ---------------------------------------------------------------------------


def even_cat_fock_probs(alpha: float, dim: int) -> np.ndarray:
    r"""Return the Fock-basis probabilities of an even cat state.

    Computed in log space, since :math:`\alpha^{2n}/n!` overflows well before
    the distribution's tail does.

    Args:
        alpha: The coherent amplitude.
        dim: How many Fock levels to return.

    Returns:
        ``P(n)`` for ``n`` in ``range(dim)``, zero on odd ``n``.
    """
    n = np.arange(dim)
    alpha_sq = np.abs(alpha) ** 2
    log_coherent = -alpha_sq + n * np.log(alpha_sq) - gammaln(n + 1)
    log_norm = np.log(2) - np.log1p(np.exp(-2 * alpha_sq))
    log_p = log_norm + log_coherent
    log_p[n % 2 != 0] = -np.inf
    return np.exp(log_p)


def even_cat_mean_photon_number(alpha: float, dim: int = 512) -> float:
    r"""Return :math:`\langle N \rangle` for an even cat state of amplitude ``alpha``."""
    n = np.arange(dim)
    return float(np.sum(n * even_cat_fock_probs(alpha, dim)))


def cat_fidelity_bound(alpha: float) -> float:
    r"""Return the protocol's fidelity bound :math:`1 - \pi^2/(64\alpha^2)`."""
    return float(1.0 - np.pi**2 / (64.0 * alpha**2))


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


@register("cat_state", sizes=(3, 4, 5, 6))
class CatState(Benchmark):
    r"""Ancilla-mediated cat-state preparation.

    The score is the preparation fidelity :math:`F = (1 + \langle Z \rangle)/2`
    read off the ancilla qubit, which is 1 exactly when the protocol leaves the
    ancilla disentangled from a perfect cat state.

    Size is the coherent amplitude :math:`\alpha`; :meth:`ideal` reports the
    :math:`1 - \pi^2/(64\alpha^2)` bound the score should be read against,
    along with the analytic mean photon number.
    """

    family = Family.STATE_PREP
    size_label = "alpha"
    reference = (
        "Two-conditional-displacement cat preparation, as benchmarked in HyQBench "
        "(custom_gates/state_generation.py)."
    )
    default_cutoff = 256
    default_metrics = (
        "num_qubits",
        "num_qumodes",
        "depth",
        "total_gates",
        "hybrid_gates",
        "mean_photon_number",
        "qumode_purity",
    )

    def __init__(
        self,
        size: int,
        *,
        phi: float = 0.0,
        wires: tuple[Any, Any] = ("q", "m"),
    ) -> None:
        r"""Build the benchmark at amplitude ``size``.

        Args:
            size: The coherent amplitude :math:`\alpha`.
            phi: Phase of the displacement, in radians.
            wires: The ``(qubit, qumode)`` wire labels.
        """
        super().__init__(size, phi=phi, wires=tuple(wires))

    @property
    def alpha(self) -> float:
        """The coherent amplitude being prepared."""
        return float(self.size)

    @property
    def wires(self) -> tuple[Any, Any]:
        """The ``(qubit, qumode)`` wire labels."""
        return self.params["wires"]

    def prepare(self) -> None:
        """Queue the cat-state preparation."""
        HybridCatState(self.alpha, self.params["phi"], wires=list(self.wires))

    def observables(self) -> Mapping[str, Any]:
        """Measure the ancilla's ``<Z>`` and the qumode's ``<N>``."""
        qubit, qumode = self.wires
        return {
            "z": lambda: hqml.expval(qml.Z(qubit)),
            "n": lambda: hqml.expval(hqml.N(qumode)),
        }

    def score(self, measured: Mapping[str, Any]) -> float:
        r"""Return the preparation fidelity :math:`(1 + \langle Z \rangle)/2`."""
        return clamp01((1.0 + real(measured["z"])) / 2.0)

    def ideal(self) -> dict[str, Any]:
        """Return the fidelity bound and the analytic mean photon number."""
        return {
            "fidelity_bound": cat_fidelity_bound(self.alpha),
            "n": even_cat_mean_photon_number(self.alpha),
        }
