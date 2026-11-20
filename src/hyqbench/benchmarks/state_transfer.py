r"""CV-DV state transfer: quantum analog-to-digital and digital-to-analog conversion.

Moves a quantum state between a qumode and a register of :math:`n` qubits with
the protocol of Hastrup *et al.*, in its non-Abelian QSP presentation by Liu
*et al.* Both benchmarks drive the bundled
:class:`~hyqbench.templates.StateTransferCVtoDV` template; the D/A direction is
its adjoint.

**Conventions.** :math:`\hat x = (a + a^\dagger)/\sqrt 2`, :math:`\hbar = 1`.
The template's ``lmbda`` is Hastrup's :math:`\lambda`; Liu's spacing is
:math:`\Delta = 2\lambda`. The register samples the position grid
:math:`q_s = \lambda(2s - (2^n - 1))`, :math:`s = 0, \dots, 2^n - 1`, i.e.
spacing :math:`\Delta` over the window :math:`|q| \le W = \lambda(2^n - 1)`.

**Hastrup's transfer error.** The A/D map is (Hastrup Eq. 1)

.. math::

    U|\psi\rangle|0\cdots0\rangle = \sqrt{1-\varepsilon}\,|\tilde 0\rangle|\Psi\rangle
        + \sqrt{\varepsilon}\,|\Phi_\varepsilon\rangle,
    \qquad \langle\tilde 0|\Phi_\varepsilon\rangle = 0,

with :math:`|\tilde 0\rangle \propto \int dq\, \mathrm{sinc}(\pi q / 2\lambda)|q\rangle`
the state the oscillator is left in. Hence
:math:`\varepsilon = 1 - \langle\tilde 0|\rho_\mathrm{osc}|\tilde 0\rangle`
(:func:`hastrup_epsilon`), and the fidelity of recovering the input by
resetting the oscillator to :math:`|\tilde 0\rangle` and applying
:math:`U^\dagger` obeys :math:`(1-\varepsilon)^2 \le F \le 1-\varepsilon`
(Hastrup Eq. 3, App. A).

**Liu's bounds** (Theorem 2 and Eq. 42). The A/D fidelity is
:math:`1 - O(T + \Delta\,D)`, with the tail :math:`T` of :math:`|\psi|^2`
outside the window and :math:`D = \int_{|q|\le W} |d|\psi|^2/dq|\,dq`
(:func:`liu_ad_terms`). The D/A fidelity is :math:`1 - O(T_\mathrm{sinc})`,
the tail of the sinc-interpolated output
:math:`\Delta^{-1/2}\sum_s c_s\,\mathrm{sinc}(\pi(q - q_s)/\Delta)`
(:func:`liu_da_tail`).

References:
    Hastrup, Park, Brask, Filip and Andersen, *Universal unitary transfer of
    continuous-variable quantum states into a few qubits*, PRL **128**, 110503
    (2022), arXiv:2106.12272.

    Liu, Martyn, Sinanan-Singh, Smith, Girvin and Chuang, *Toward Mixed
    Analog-Digital Quantum Signal Processing: Quantum AD/DA Conversion and the
    Fourier Transform*, IEEE Trans. Signal Process. **73** (2025),
    arXiv:2408.14729.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import hybridlane as hqml
import numpy as np
import pennylane as qml

from ..core import Benchmark, Family, register
from ..core.scoring import clamp01, classical_fidelity, real
from ..templates import StateTransferCVtoDV
from .gkp_state import hermite_functions

AD_INPUTS = ("vacuum", "fock1", "cat")
"""Inputs with a closed-form position wavefunction to score against."""

DA_STATES = ("plus", "ghz", "w", "zero")
r"""Named register states for the D/A direction (Liu Fig. 4 uses the first three)."""

DEFAULT_ALPHA = 2.0
"""Cat amplitude, as in Hastrup Fig. 2."""

HASTRUP_LAMBDA = 0.29
r"""The :math:`\lambda` of Hastrup Fig. 2 (cat, :math:`\alpha = 2`, four qubits)."""

OPTIMAL_DELTA: dict[str, dict[int, float]] = {
    "vacuum": {2: 0.7599, 3: 0.4358, 4: 0.2424, 5: 0.1321},
    "fock1": {2: 1.0062, 3: 0.5589, 4: 0.3026, 5: 0.1612},
    "cat": {2: 1.9776, 3: 1.0707, 4: 0.5625, 5: 0.2921},
}
r"""Spacing :math:`\Delta = 2\lambda` minimizing :math:`\varepsilon`, per input and size.

From a bounded scalar minimization of :math:`\varepsilon` over the window
:math:`W = \lambda(2^n - 1) \in [0.8, 6]` (``xatol`` 0.005). Two checks against
the literature: the vacuum optimum at :math:`n = 4` is :math:`\Delta = 0.24`,
and the :math:`\alpha = 2` cat's at :math:`n = 4` is :math:`\lambda = 0.28`,
the value Hastrup *et al.* use for that case (:data:`HASTRUP_LAMBDA`, 0.29).
The resulting :math:`\varepsilon`:

========  =======  =======  =======  =======
input     n = 2    n = 3    n = 4    n = 5
========  =======  =======  =======  =======
vacuum    0.109    0.067    0.039    0.022
fock1     0.373    0.214    0.117    0.062
cat       0.237    0.166    0.093    0.049
========  =======  =======  =======  =======
"""

DEFAULT_DELTA_DA = 1.2
r"""D/A spacing :math:`\Delta`, i.e. :math:`\lambda = 0.6`."""

DEFAULT_SQUEEZING = 2.5
r"""Squeezing :math:`r` of the D/A start state, standing in for :math:`|\tilde 0\rangle`."""


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


def sampling_grid(n_qubits: int, lmbda: float) -> np.ndarray:
    r"""Return the position grid :math:`q_s = \lambda(2s - (2^n - 1))`."""
    s = np.arange(2**n_qubits)
    return lmbda * (2 * s - (2**n_qubits - 1))


def window(n_qubits: int, lmbda: float) -> float:
    r"""Return the half-width :math:`W = \lambda(2^n - 1) = (\Delta/2)(2^n - 1)`."""
    return float(lmbda * (2**n_qubits - 1))


def position_wavefunction(kind: str, q: np.ndarray, alpha: float = DEFAULT_ALPHA) -> np.ndarray:
    r"""Return :math:`\psi(q)` for one of :data:`AD_INPUTS`.

    ``"cat"`` is the even cat :math:`\propto |\alpha\rangle + |-\alpha\rangle`
    with real :math:`\alpha`, whose peaks sit at :math:`q = \pm\sqrt 2\alpha`.
    """
    q = np.asarray(q, dtype=float)

    def gauss(x: np.ndarray) -> np.ndarray:
        return np.pi**-0.25 * np.exp(-(x**2) / 2)

    if kind == "vacuum":
        return gauss(q)
    if kind == "fock1":
        return np.sqrt(2) * q * gauss(q)
    if kind == "cat":
        x0 = np.sqrt(2) * alpha
        return (gauss(q - x0) + gauss(q + x0)) / np.sqrt(2 * (1 + np.exp(-2 * alpha**2)))
    raise ValueError(f"unknown input {kind!r}; expected one of {AD_INPUTS}")


def target_register_state(
    kind: str, n_qubits: int, lmbda: float, alpha: float = DEFAULT_ALPHA
) -> np.ndarray:
    r"""Return the ideal register state :math:`\propto \sum_s \psi(q_s)|s\rangle`, normalized."""
    amps = position_wavefunction(kind, sampling_grid(n_qubits, lmbda), alpha)
    return amps / np.linalg.norm(amps)


def _box_quadrature(lmbda: float, dim: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Gauss-Legendre nodes on :math:`|p| \le \pi/2\lambda`, clipped to the Fock support."""
    half = min(np.pi / (2 * lmbda), np.sqrt(2 * dim + 1) + 10.0)
    oscillations = half * np.sqrt(2 * dim) / np.pi
    m = int(np.clip(8 * oscillations, 400, 12000))
    x, w = np.polynomial.legendre.leggauss(m)
    return half * x, half * w


def sinc_state(lmbda: float, dim: int) -> np.ndarray:
    r"""Return :math:`\langle k|\tilde 0\rangle` for :math:`k < \mathrm{dim}`.

    :math:`|\tilde 0\rangle = (2\lambda)^{-1/2}\int dq\,\mathrm{sinc}(\pi q/2\lambda)|q\rangle`
    is a flat box :math:`\sqrt{\lambda/\pi}` on :math:`|p| \le \pi/2\lambda` in
    momentum, so :math:`\langle k|\tilde 0\rangle = i^k\sqrt{\lambda/\pi}
    \int_{-\pi/2\lambda}^{\pi/2\lambda} h_k(p)\,dp`, using
    :math:`\langle p|k\rangle = (-i)^k h_k(p)`. Odd :math:`k` vanish. The state
    has infinite energy, so the truncated vector has norm just below 1; that
    does not bias :func:`hastrup_epsilon`, whose :math:`\rho` lives inside the
    truncation anyway.
    """
    return sinc_interpolation(np.ones(1), lmbda, dim)


def sinc_interpolation(amplitudes: Sequence[complex], lmbda: float, dim: int) -> np.ndarray:
    r"""Return the Fock coefficients of Liu's ideal D/A output.

    :math:`\psi(q) = \Delta^{-1/2}\sum_s c_s\,\mathrm{sinc}(\pi(q - q_s)/\Delta)`
    with :math:`\Delta = 2\lambda`, for the register state :math:`\sum_s c_s|s\rangle`
    (normalized here). A single amplitude gives :math:`|\tilde 0\rangle` itself.
    """
    c = np.asarray(amplitudes, dtype=complex)
    c = c / np.linalg.norm(c)
    n_qubits = round(np.log2(c.size))
    qs = sampling_grid(n_qubits, lmbda) if c.size > 1 else np.zeros(1)
    p, w = _box_quadrature(lmbda, dim)
    spectrum = c @ np.exp(-1j * np.outer(qs, p))
    k = np.arange(dim)
    return np.sqrt(lmbda / np.pi) * (1j**k) * (hermite_functions(p, dim) @ (w * spectrum))


def hastrup_epsilon(rho_qumode: np.ndarray, lmbda: float) -> float:
    r"""Return :math:`\varepsilon = 1 - \langle\tilde 0|\rho_\mathrm{osc}|\tilde 0\rangle`."""
    rho = np.asarray(rho_qumode)
    ket = sinc_state(lmbda, rho.shape[0])
    return clamp01(1.0 - real(ket.conj() @ rho @ ket))


def hastrup_bounds(epsilon: float) -> tuple[float, float]:
    r"""Return Hastrup's recovery-fidelity bounds :math:`((1-\varepsilon)^2, 1-\varepsilon)`."""
    return (1.0 - epsilon) ** 2, 1.0 - epsilon


def liu_ad_terms(
    kind: str, n_qubits: int, lmbda: float, alpha: float = DEFAULT_ALPHA
) -> dict[str, float]:
    r"""Return Liu's A/D error terms: tail :math:`T` and resolution term :math:`\Delta D`."""
    half = window(n_qubits, lmbda)
    q = np.linspace(-half - 15.0, half + 15.0, 200_001)
    density = np.abs(position_wavefunction(kind, q, alpha)) ** 2
    inside = np.abs(q) <= half
    tail = float(np.trapezoid(np.where(inside, 0.0, density), q))
    slope = np.abs(np.gradient(density, q))
    variation = float(np.trapezoid(np.where(inside, slope, 0.0), q))
    return {
        "tail": tail,
        "resolution": 2 * lmbda * variation,
        "bound": tail + 2 * lmbda * variation,
    }


def liu_da_tail(amplitudes: Sequence[complex], lmbda: float) -> float:
    r"""Return :math:`T_\mathrm{sinc}`, the weight of the ideal D/A output outside the window.

    The interpolant is normalized exactly (the shifted sincs are orthonormal),
    so the tail is one minus the weight inside.
    """
    c = np.asarray(amplitudes, dtype=complex)
    c = c / np.linalg.norm(c)
    n_qubits = round(np.log2(c.size))
    delta, half = 2 * lmbda, window(n_qubits, lmbda)
    q = np.linspace(-half, half, 40_001)
    qs = sampling_grid(n_qubits, lmbda)
    psi = (np.sinc((q[:, None] - qs[None, :]) / delta) @ c) / np.sqrt(delta)
    return clamp01(1.0 - float(np.trapezoid(np.abs(psi) ** 2, q)))


def register_state(name: str, n_qubits: int) -> np.ndarray:
    """Return one of :data:`DA_STATES` on ``n_qubits``, normalized, MSB first."""
    dim = 2**n_qubits
    vec = np.zeros(dim, dtype=complex)
    if name == "plus":
        vec[:] = 1.0
    elif name == "ghz":
        vec[0] = vec[-1] = 1.0
    elif name == "w":
        vec[[2**k for k in range(n_qubits)]] = 1.0
    elif name == "zero":
        vec[0] = 1.0
    else:
        raise ValueError(f"unknown register state {name!r}; expected one of {DA_STATES}")
    return vec / np.linalg.norm(vec)


def required_cutoff(lmbda: float) -> int:
    r"""Return a power-of-two Fock cutoff sufficient for the A/D circuit at ``lmbda``.

    The largest displacement :math:`a_{V_1} = \pi/(4\sqrt 2\lambda)` sets the
    photon number the circuit passes through, :math:`\sim 1/\lambda^2`.
    """
    need = max(256.0, CUTOFF_CONSTANT / lmbda**2)
    if need > MAX_CUTOFF:
        raise ValueError(
            f"lambda={lmbda} needs a Fock cutoff above {MAX_CUTOFF}; use a larger lambda"
        )
    return int(2 ** np.ceil(np.log2(need)))


CUTOFF_CONSTANT = 4.0
r"""Calibration of :func:`required_cutoff`: :math:`\varepsilon` converges to
:math:`5\times10^{-4}` at 512 for :math:`\lambda = 0.125`, 1024 for 0.066 and
2048 for 0.041."""

MAX_CUTOFF = 4096
"""Largest cutoff :func:`required_cutoff` will return."""


def _purity(rho: np.ndarray) -> float:
    return float(np.real(np.vdot(rho, rho)))


# ---------------------------------------------------------------------------
# A/D: qumode -> qubits
# ---------------------------------------------------------------------------


@register("state_transfer_cv_to_dv", sizes=(2, 3, 4, 5))
class CVtoDVTransfer(Benchmark):
    r"""Transfer a qumode state onto :math:`n` qubits (quantum A/D conversion).

    **Score:** :math:`1 - \varepsilon`, Hastrup's transfer error. It is the
    weight left on :math:`|\tilde 0\rangle \otimes \text{register}`, so it
    penalizes the oscillator staying entangled with the register, not only a
    wrong register distribution. It upper-bounds every other fidelity below.

    **Also reported** (from the transient joint state):

    * ``epsilon``: :math:`\varepsilon` itself.
    * ``coherent_fidelity``:
      :math:`|\langle\tilde 0|\langle\Psi_\mathrm{ideal}|\,\mathrm{out}\rangle|^2`
      with :math:`\Psi_\mathrm{ideal} \propto \sum_s\psi(q_s)|s\rangle`, Liu's
      A/D fidelity. Phase-sensitive; at most :math:`1 - \varepsilon`.
    * ``population_fidelity``: classical fidelity of the register distribution
      against :math:`|\psi(q_s)|^2`, the previous HyQBench score. Blind to
      phases and to the oscillator, so it stays high while
      :math:`\varepsilon` does not.
    * ``recovery_fidelity``: Hastrup's
      :math:`F = (1-\varepsilon)\langle\Psi|\rho_Q|\Psi\rangle` (App. A), the
      fidelity of recovering the input after resetting the oscillator to
      :math:`|\tilde 0\rangle`; lies in :math:`[(1-\varepsilon)^2, 1-\varepsilon]`.
    * ``register_purity`` and ``qumode_purity``: equal for a pure joint state;
      both :math:`\ge (1-\varepsilon)^2`.

    :meth:`ideal` carries Liu's error terms for the instance.

    **Size** is the number of qubits. :math:`\lambda` defaults to the value
    minimizing :math:`\varepsilon` for that size and input
    (:data:`OPTIMAL_DELTA`), so the score tracks the best the protocol can do
    at each :math:`n`; pass ``lmbda`` to fix it instead.

    Inputs are those of :data:`AD_INPUTS`. The cat is prepared with
    hybridlane's :class:`~hybridlane.SqueezedCatState` (no squeezing) on an
    ancilla, which leaves the ancilla in :math:`|0\rangle` to within
    :math:`4\times10^{-4}` at :math:`\alpha = 2`; the ancilla's return is
    folded into :math:`\varepsilon`.
    """

    family = Family.ALGORITHM
    size_label = "n_qubits"
    reference = (
        "Hastrup et al., PRL 128, 110503 (2022); as non-Abelian QSP in Liu et al., "
        "arXiv:2408.14729 Sec. IV-B."
    )
    default_cutoff = 512
    default_metrics = (
        "num_qubits",
        "num_qumodes",
        "qubit_gates",
        "hybrid_gates",
        "total_gates",
        "depth",
        "mean_photon_number",
        "cutoff_stability",
    )
    transient_observables = frozenset({"state"})

    def __init__(
        self,
        size: int,
        *,
        state: str = "vacuum",
        alpha: float = DEFAULT_ALPHA,
        lmbda: float | None = None,
        qumode: Any = "m",
        ancilla: Any = "anc",
    ) -> None:
        r"""Build the A/D benchmark on ``size`` qubits.

        Args:
            size: Number of qubits in the register.
            state: Input on the qumode, one of :data:`AD_INPUTS`.
            alpha: Cat amplitude, used when ``state="cat"``; must exceed 1.
            lmbda: Coupling :math:`\lambda = \Delta/2`. Defaults to the
                :math:`\varepsilon`-optimal value in :data:`OPTIMAL_DELTA`.
            qumode: Wire label for the qumode.
            ancilla: Wire for the Fock-1 or cat preparation.
        """
        super().__init__(
            size,
            state=state,
            alpha=float(alpha),
            lmbda=None if lmbda is None else float(lmbda),
            qumode=qumode,
            ancilla=ancilla,
        )

    def validate(self) -> None:
        """Reject unknown inputs, small cats and unsupported default sizes."""
        super().validate()
        kind = self._params["state"]
        if kind not in AD_INPUTS:
            raise ValueError(f"unknown input {kind!r}; expected one of {AD_INPUTS}")
        if kind == "cat" and self._params["alpha"] <= 1.0:
            raise ValueError("the cat preparation needs alpha > 1")
        if self._params["lmbda"] is None and self._size not in OPTIMAL_DELTA.get(kind, {}):
            raise ValueError(
                f"no tuned lambda for {kind!r} at n={self._size}; pass lmbda explicitly"
            )

    @property
    def qubit_wires(self) -> list[Any]:
        """The register's wire labels, most significant first."""
        return [f"q{i}" for i in range(self.size)]

    @property
    def uses_ancilla(self) -> bool:
        """Whether the input preparation needs the ancilla."""
        return self.params["state"] != "vacuum"

    @property
    def lmbda(self) -> float:
        r"""The coupling :math:`\lambda`."""
        if self.params["lmbda"] is not None:
            return self.params["lmbda"]
        return OPTIMAL_DELTA[self.params["state"]][self.size] / 2

    @property
    def delta(self) -> float:
        r"""Liu's spacing :math:`\Delta = 2\lambda`."""
        return 2 * self.lmbda

    def wire_order(self) -> tuple[Any, ...]:
        """Ancilla (if used), register MSB first, then the qumode."""
        head = [self.params["ancilla"]] if self.uses_ancilla else []
        return (*head, *self.qubit_wires, self.params["qumode"])

    def resolve_cutoff(self) -> int:
        r"""Use :func:`required_cutoff` for this instance's :math:`\lambda`."""
        return max(self.default_cutoff, required_cutoff(self.lmbda))

    def prepare(self) -> None:
        """Prepare the input on the qumode, then transfer it to the register."""
        qumode, ancilla = self.params["qumode"], self.params["ancilla"]
        if self.params["state"] == "fock1":
            hqml.FockState(1, [ancilla, qumode])
        elif self.params["state"] == "cat":
            hqml.SqueezedCatState(
                self.params["alpha"],
                np.pi / 2,
                1.0,
                include_squeezing=False,
                wires=[ancilla, qumode],
            )
        StateTransferCVtoDV(self.size, self.lmbda, wires=[*self.qubit_wires, qumode])

    def observables(self) -> Mapping[str, Any]:
        """The joint state vector, in :meth:`wire_order`."""
        return {"state": lambda: hqml.state()}

    def split_state(self, state: Any) -> np.ndarray:
        """Reshape the joint state to ``(ancilla, register, fock)``."""
        vec = np.asarray(state)
        dim_q = 2**self.size
        return vec.reshape(-1, dim_q, vec.size // (dim_q * (2 if self.uses_ancilla else 1)))

    def derived(self, measured: Mapping[str, Any]) -> dict[str, Any]:
        r"""Hastrup's :math:`\varepsilon`, the three fidelities and both purities."""
        psi = self.split_state(measured["state"])
        flat = psi.reshape(-1, psi.shape[-1])
        # Tr(rho_osc^2) from the small Gram matrix: never build the d x d rho_osc
        gram = flat @ flat.conj().T
        rho_register = np.einsum("asm,atm->st", psi, psi.conj())

        captured = psi[0] @ sinc_state(self.lmbda, psi.shape[-1]).conj()
        epsilon = clamp01(1.0 - real(np.vdot(captured, captured)))
        kind, alpha = self.params["state"], self.params["alpha"]
        target = target_register_state(kind, self.size, self.lmbda, alpha)
        encoded = captured / np.linalg.norm(captured)
        populations = np.clip(np.real(np.diag(rho_register)), 0.0, None)
        return {
            "epsilon": epsilon,
            "coherent_fidelity": clamp01(abs(np.vdot(target, captured)) ** 2),
            "population_fidelity": classical_fidelity(populations / populations.sum(), target**2),
            "recovery_fidelity": clamp01(
                (1 - epsilon) * real(encoded.conj() @ rho_register @ encoded)
            ),
            "register_purity": _purity(rho_register),
            "qumode_purity": _purity(gram),
        }

    def score(self, measured: Mapping[str, Any]) -> float:
        r"""Return :math:`1 - \varepsilon`."""
        return clamp01(1.0 - measured["epsilon"])

    def ideal(self) -> dict[str, Any]:
        """Liu's error terms, the grid and the spacing for this instance."""
        terms = liu_ad_terms(self.params["state"], self.size, self.lmbda, self.params["alpha"])
        return {
            "lmbda": self.lmbda,
            "delta": self.delta,
            "window": window(self.size, self.lmbda),
            "liu_tail": terms["tail"],
            "liu_resolution": terms["resolution"],
            "liu_bound": terms["bound"],
        }


# ---------------------------------------------------------------------------
# D/A: qubits -> qumode
# ---------------------------------------------------------------------------


@register("state_transfer_dv_to_cv", sizes=(2, 3, 4))
class DVtoCVTransfer(Benchmark):
    r"""Transfer an :math:`n`-qubit register state into a qumode (quantum D/A).

    Runs :math:`U^\dagger` on the register state and a squeezed vacuum
    :math:`S(r)|0\rangle` standing in for :math:`|\tilde 0\rangle`.

    **Score:** :math:`P(|0\cdots0\rangle)`, the probability the register is
    emptied. A complete transfer leaves the qubits unentangled in
    :math:`|0\cdots0\rangle`.

    **Also reported:** ``register_purity`` and ``qumode_purity`` (equal, as the
    joint state is pure), and ``sinc_fidelity``, the overlap of the oscillator
    with Liu's sinc-interpolated output (:func:`sinc_interpolation`).

    The squeezed start sets a trade-off the score exposes. The register
    empties when the start state's momentum spectrum is flat over
    :math:`|p| \le \pi/\Delta`, which needs :math:`\Delta e^r \gg 1`; the
    output then has narrow Gaussian peaks at :math:`q_s` rather than sinc
    lobes, so ``sinc_fidelity`` falls as the score rises. At the defaults
    (:math:`r = 2.5`, :math:`\Delta = 1.2`) the score is 0.992 at every size.

    Size is the number of qubits.
    """

    family = Family.ALGORITHM
    size_label = "n_qubits"
    reference = (
        "Adjoint of Hastrup et al., PRL 128, 110503 (2022); D/A direction of "
        "Liu et al., arXiv:2408.14729 Sec. IV-B."
    )
    default_cutoff = 512
    default_metrics = (
        "num_qubits",
        "num_qumodes",
        "qubit_gates",
        "hybrid_gates",
        "total_gates",
        "depth",
        "mean_photon_number",
        "cutoff_stability",
    )
    transient_observables = frozenset({"state"})

    def __init__(
        self,
        size: int,
        *,
        state: str | Sequence[complex] = "plus",
        squeezing: float = DEFAULT_SQUEEZING,
        lmbda: float = DEFAULT_DELTA_DA / 2,
        qumode: Any = "m",
    ) -> None:
        r"""Build the D/A benchmark on ``size`` qubits.

        Args:
            size: Number of qubits whose state is transferred.
            state: One of :data:`DA_STATES`, or an amplitude vector of length
                :math:`2^n` (MSB first).
            squeezing: Squeezing :math:`r` of the start state.
            lmbda: Coupling :math:`\lambda = \Delta/2`.
            qumode: Wire label for the qumode.
        """
        super().__init__(
            size,
            state=state if isinstance(state, str) else tuple(complex(a) for a in state),
            squeezing=float(squeezing),
            lmbda=float(lmbda),
            qumode=qumode,
        )

    def validate(self) -> None:
        """Check the register state against the size."""
        super().validate()
        state = self._params["state"]
        if isinstance(state, str):
            register_state(state, self._size)
        elif len(state) != 2**self._size:
            raise ValueError(
                f"state has length {len(state)}, expected {2**self._size} "
                f"for a {self._size}-qubit register"
            )

    @property
    def qubit_wires(self) -> list[Any]:
        """The register's wire labels, most significant first."""
        return [f"q{i}" for i in range(self.size)]

    @property
    def amplitudes(self) -> np.ndarray:
        """The normalized register state being transferred."""
        state = self.params["state"]
        if isinstance(state, str):
            return register_state(state, self.size)
        vec = np.asarray(state, dtype=complex)
        return vec / np.linalg.norm(vec)

    @property
    def lmbda(self) -> float:
        r"""The coupling :math:`\lambda`."""
        return self.params["lmbda"]

    @property
    def delta(self) -> float:
        r"""Liu's spacing :math:`\Delta = 2\lambda`."""
        return 2 * self.lmbda

    def wire_order(self) -> tuple[Any, ...]:
        """Register MSB first, then the qumode."""
        return (*self.qubit_wires, self.params["qumode"])

    def prepare(self) -> None:
        """Prepare the register, squeeze the qumode, then run the adjoint transfer."""
        qumode = self.params["qumode"]
        qml.StatePrep(self.amplitudes, wires=self.qubit_wires)
        hqml.Squeezing(self.params["squeezing"], 0.0, qumode)
        qml.adjoint(StateTransferCVtoDV(self.size, self.lmbda, wires=[*self.qubit_wires, qumode]))

    def observables(self) -> Mapping[str, Any]:
        """The joint state vector, in :meth:`wire_order`."""
        return {"state": lambda: hqml.state()}

    def derived(self, measured: Mapping[str, Any]) -> dict[str, Any]:
        """Return probability, both purities and the sinc-target fidelity."""
        vec = np.asarray(measured["state"])
        psi = vec.reshape(2**self.size, -1)
        rho_register = psi @ psi.conj().T
        target = sinc_interpolation(self.amplitudes, self.lmbda, psi.shape[1])
        overlaps = psi @ target.conj()
        return {
            "p_return": clamp01(real(rho_register[0, 0])),
            "register_purity": _purity(rho_register),
            # pure joint state: the oscillator's purity equals the register's
            "qumode_purity": _purity(psi.T @ psi.conj()),
            "sinc_fidelity": clamp01(real(np.vdot(overlaps, overlaps))),
        }

    def score(self, measured: Mapping[str, Any]) -> float:
        r"""Return :math:`P(|0\cdots0\rangle)`."""
        return clamp01(measured["p_return"])

    def ideal(self) -> dict[str, Any]:
        """Liu's D/A tail for this register state, and the spacing."""
        return {
            "delta": self.delta,
            "window": window(self.size, self.lmbda),
            "liu_tail": liu_da_tail(self.amplitudes, self.lmbda),
            "hastrup_squeezing": float(np.log(1.12 / self.lmbda)),
        }
