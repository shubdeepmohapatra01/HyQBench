r"""Deterministic GKP state preparation with non-Abelian QSP unentangling.

Prepares an approximate square-lattice Gottesman-Kitaev-Preskill state on a
qumode with one ancilla qubit, following Singh et al., "Towards non-abelian
quantum signal processing" (arXiv:2504.19992, Sec. 4.3). Starting from a
squeezed vacuum of width :math:`\Delta`, each of ``n_cd`` rounds

1. **entangles**: :math:`E = e^{-i\sqrt{\pi}\,\hat p\,\sigma_x}` (``XCD``)
   splits every Gaussian peak into two, :math:`\pm\sqrt{\pi}` apart, and tags
   them with :math:`|\pm\rangle`;
2. **unentangles**: the gadget :math:`\mathcal{U} = S\,\mathrm{GCR}^\dagger(-\theta_k)\,S^\dagger`,

   .. math::

       \mathcal{U}_k = e^{-i\theta_k\Delta^2\hat p\,\sigma_x/(2\sqrt{\pi})}\,
                       e^{+i\theta_k\hat x\,\sigma_y/(2\sqrt{\pi})},

   rotates the qubit on peak :math:`n` (centred at :math:`x = n\sqrt{\pi}`)
   by :math:`n\theta_k` back towards :math:`|g\rangle`. The small
   :math:`\hat p`-conditioned term cancels, to first order, the error the
   main rotation makes across the width of each peak.

After ``n_cd`` rounds the peaks sit at :math:`x = n\sqrt{\pi}` with
:math:`n \equiv n_\mathrm{cd} \pmod 2`, so the state approximates the logical
:math:`|0\rangle` for even ``n_cd`` and :math:`|1\rangle` for odd.

Units are hybridlane's standard ones throughout: :math:`\hat x = (a +
a^\dagger)/\sqrt{2}`, :math:`\hbar = 1`.

The unentangling angles
-----------------------
:math:`\mathcal{U}_k` can only rotate peak :math:`n` by an angle linear in
:math:`n`, while the angle each peak *needs* follows from the binomial
weights the previous rounds left behind. :func:`unentangling_angles` picks the
:math:`\theta_k` that minimizes the leading-order residual entanglement, a
weighted least-squares fit, in closed form. It is exact for the first two
rounds (:math:`\pi/2` and :math:`\pi/4`) and tracks a brute-force optimum
closely after that.

Note:
    hybridlane's own :class:`hybridlane.templates.GKPState` uses the same
    circuit with the angles :math:`\pi/4, \pi/4, \pi/(4k), \ldots` quoted in
    the paper's main text. Those are right only in round 2; in round 1 the
    qubit is left at purity 0.75. This module therefore builds the rounds
    itself from hybridlane's ``XCD`` and ``GaussianControlledRotation``
    rather than calling that template.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import hybridlane as hqml
import numpy as np
import pennylane as qml
from hybridlane.ops import Hybrid
from hybridlane.templates.non_abelian_qsp import GCR
from pennylane.decomposition.resources import adjoint_resource_rep
from pennylane.operation import Operation, Operator
from pennylane.typing import TensorLike
from pennylane.wires import Wires, WiresLike
from scipy.special import comb

from ..core import Benchmark, Family, register
from ..core.scoring import clamp01, real

SQRT_PI = float(np.sqrt(np.pi))
r"""Half the GKP lattice spacing: peaks sit at :math:`x = n\sqrt{\pi}`."""

CD_AMPLITUDE = float(np.sqrt(np.pi / 2))
r"""``XCD`` amplitude whose branches are :math:`\pm\sqrt{\pi}` apart in :math:`\hat x`."""

MATCHING_CONSTANT = float(1.0 / (2.0 * np.pi))
r""":math:`n_\mathrm{cd}\Delta^2` at which the binomial envelope matches the codeword's.

After :math:`n_\mathrm{cd}` rounds the peak amplitudes
:math:`\sqrt{\binom{n}{j}/2^n}` fall off as :math:`e^{-x^2/(4\pi n)}`, while
:math:`e^{-\Delta^2\hat n}` imposes :math:`e^{-\Delta^2 x^2/2}`; equating them gives
:math:`n\Delta^2 = 1/(2\pi)`. A sweep of the fidelity to
:func:`finite_energy_gkp` over :math:`(\Delta, n)` peaks at
:math:`n\Delta^2 \approx 0.16`-:math:`0.24`. Singh et al. quote :math:`0.32 = 1/\pi`
(App. F), plausibly the same condition for a :math:`\Delta` defined
:math:`\sqrt{2}` smaller."""

# ---------------------------------------------------------------------------
# Closed-form references
# ---------------------------------------------------------------------------


def unentangling_angles(n_cd: int) -> tuple[float, ...]:
    r"""Return the unentangling angle :math:`\theta_k` for each of ``n_cd`` rounds.

    After the entangling step of round :math:`k`, peak :math:`n = 2j - k`
    carries the qubit state :math:`u|+\rangle + v|-\rangle` with
    :math:`u = \sqrt{\binom{k-1}{j-1}}` and :math:`v = \sqrt{\binom{k-1}{j}}`,
    which :math:`|g\rangle` is reached from by a rotation
    :math:`\varphi_n = 2\arctan\frac{u-v}{u+v}`. The gadget supplies
    :math:`n\theta`, so the residual qubit infidelity is, to leading order,
    :math:`\tfrac14\sum_n p_n(n\theta - \varphi_n)^2` with peak weights
    :math:`p_n = \binom{k}{j}/2^k`, minimized by

    .. math::

        \theta_k = \frac{\sum_n p_n\, n\, \varphi_n}{\sum_n p_n\, n^2}.

    Args:
        n_cd: Number of rounds.

    Returns:
        The angles, round 1 first.
    """
    angles = []
    for k in range(1, int(n_cd) + 1):
        num = den = 0.0
        for j in range(k + 1):
            n = 2 * j - k
            u = float(np.sqrt(comb(k - 1, j - 1))) if j >= 1 else 0.0
            v = float(np.sqrt(comb(k - 1, j))) if j <= k - 1 else 0.0
            phi = 2.0 * np.arctan2(u - v, u + v)
            weight = comb(k, j) / 2.0**k
            num += weight * n * phi
            den += weight * n * n
        angles.append(float(num / den))
    return tuple(angles)


def matched_delta(n_cd: int) -> float:
    r"""Return the peak width :math:`\Delta = \sqrt{1/(2\pi n_\mathrm{cd})}` matched to ``n_cd``."""
    return float(np.sqrt(MATCHING_CONSTANT / n_cd))


def squeezing_db(delta: float) -> float:
    r"""Return the squeezing :math:`20\log_{10}(1/\Delta)` in dB."""
    return float(20.0 * np.log10(1.0 / delta))


def hermite_functions(x: Sequence[float] | np.ndarray, nmax: int) -> np.ndarray:
    r"""Return the oscillator eigenfunctions :math:`\psi_n(x)` for :math:`n < n_\max`.

    Uses the normalized three-term recurrence, which stays finite where the
    Hermite polynomials and :math:`e^{-x^2/2}` would separately overflow and
    underflow. :math:`\hbar = 1`, :math:`\hat x = (a + a^\dagger)/\sqrt{2}`.

    Args:
        x: Positions to evaluate at.
        nmax: Number of eigenfunctions.

    Returns:
        Array of shape ``(nmax, len(x))``.
    """
    x = np.asarray(x, dtype=float)
    psi = np.zeros((nmax, x.size))
    psi[0] = np.pi**-0.25 * np.exp(-(x**2) / 2)
    if nmax > 1:
        psi[1] = np.sqrt(2.0) * x * psi[0]
    for n in range(1, nmax - 1):
        psi[n + 1] = np.sqrt(2.0 / (n + 1)) * x * psi[n] - np.sqrt(n / (n + 1)) * psi[n - 1]
    return psi


def finite_energy_gkp(delta: float, logical: int, dim: int) -> np.ndarray:
    r"""Return the Fock amplitudes of the finite-energy GKP state :math:`|\mu_\Delta\rangle`.

    .. math::

        |\mu_\Delta\rangle \propto e^{-\Delta^2 \hat n}
            \sum_{s\in\mathbb{Z}} |x = (2s + \mu)\sqrt{\pi}\rangle,

    the standard normalizable GKP codeword (Royer, Singh & Girvin, PRL 125,
    260509), with peaks of width :math:`\approx\Delta` under a Gaussian
    envelope of width :math:`\approx 1/\Delta`.

    Args:
        delta: Envelope parameter :math:`\Delta`.
        logical: :math:`\mu \in \{0, 1\}`.
        dim: Number of Fock levels.

    Returns:
        Normalized real amplitudes, length ``dim``.
    """
    if logical not in (0, 1):
        raise ValueError(f"logical must be 0 or 1, got {logical!r}")
    smax = int(np.ceil(np.sqrt(2 * dim + 1) / (2 * SQRT_PI))) + 3
    xs = (2 * np.arange(-smax, smax + 1) + logical) * SQRT_PI
    amps = hermite_functions(xs, dim).sum(axis=1) * np.exp(-(delta**2) * np.arange(dim))
    return amps / np.linalg.norm(amps)


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


class HybridGKPState(Operation, Hybrid):
    r"""Squeeze, then ``n_cd`` rounds of entangle-and-unentangle.

    The ``wires`` are ``(qubit, qumode)``; the qubit must start in
    :math:`|g\rangle` and the qumode in vacuum. Each round is

    .. math::

        S\,\mathrm{GCR}^\dagger(-\theta_k, \sqrt{\pi/2}, \Delta)\,S^\dagger
        \;\mathrm{XCD}(\sqrt{\pi/2}, 0),

    built from hybridlane's ``XCD`` and ``GaussianControlledRotation``.

    Named ``HybridGKPState`` because :mod:`hybridlane.templates` already
    exports a ``GKPState``, and PennyLane keys decompositions by class name.
    """

    num_wires = 2
    num_params = 1
    ndim_params = (0,)
    type_signature = (hqml.wires.Qubit(), hqml.wires.Qumode())
    grad_method = None

    resource_keys: ClassVar = {"n_cd", "squeeze"}

    def __init__(
        self,
        delta: TensorLike,
        n_cd: int,
        thetas: Sequence[float] | None = None,
        wires: WiresLike = None,
        id: str | None = None,
    ):
        r"""Prepare a GKP state of peak width ``delta`` in ``n_cd`` rounds.

        Args:
            delta: Peak width :math:`\Delta`; the initial squeezing is
                :math:`r = -\ln\Delta`.
            n_cd: Number of entangle-and-unentangle rounds.
            thetas: Unentangling angles, one per round. Defaults to
                :func:`unentangling_angles`.
            wires: ``(qubit, qumode)``.
            id: Optional identifier.
        """
        n_cd = int(n_cd)
        if thetas is None:
            thetas = unentangling_angles(n_cd)
        if len(thetas) != n_cd:
            raise ValueError(f"need {n_cd} angles, got {len(thetas)}")
        super().__init__(delta, wires=wires, id=id)
        self.hyperparameters["n_cd"] = n_cd
        self.hyperparameters["thetas"] = tuple(float(t) for t in thetas)

    @property
    def resource_params(self) -> dict[str, Any]:
        """Gate counts depend on the round count and whether to squeeze."""
        return {
            "n_cd": self.hyperparameters["n_cd"],
            "squeeze": not bool(qml.math.isclose(self.data[0], 1.0)),
        }

    @staticmethod
    def compute_decomposition(
        *params: TensorLike,
        wires: WiresLike | None = None,
        **hyperparameters: Any,
    ) -> list[Operator]:
        """Return the squeeze-then-rounds decomposition."""
        with qml.queuing.AnnotatedQueue() as q:
            _queue_rounds(params[0], Wires(wires), **hyperparameters)
        return q.queue

    def label(self, decimals=None, base_label=None, cache=None):
        """Label the gate ``GKP`` in circuit drawings."""
        return super().label(decimals=decimals, base_label=base_label or "GKP", cache=cache)


def _queue_rounds(delta, wires, n_cd, thetas, **_) -> None:
    """Queue the preparation; shared by the gate and its registered decomposition."""
    q, m = wires[0], wires[1]
    if not qml.math.isclose(delta, 1.0):
        hqml.Squeezing(-qml.math.log(delta), 0.0, m)
    for theta in thetas[:n_cd]:
        hqml.XCD(CD_AMPLITUDE, 0.0, [q, m])
        qml.adjoint(qml.S)(q)
        qml.adjoint(GCR)(-theta, CD_AMPLITUDE, delta, wires=[q, m])
        qml.S(q)


def _hybrid_gkp_resources(n_cd: int, squeeze: bool) -> dict[Any, int]:
    """Gate counts for one decomposition."""
    counts: dict[Any, int] = {hqml.Squeezing: 1} if squeeze else {}
    return counts | {
        hqml.XCD: n_cd,
        qml.S: n_cd,
        adjoint_resource_rep(qml.S): n_cd,
        adjoint_resource_rep(GCR): n_cd,
    }


@qml.register_resources(_hybrid_gkp_resources)
def _hybrid_gkp_decomp(delta, wires, **hyperparameters):
    """Registered decomposition for the graph-based solver."""
    _queue_rounds(delta, wires, **hyperparameters)


qml.add_decomps(HybridGKPState, _hybrid_gkp_decomp)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


@register("gkp_state", sizes=(1, 2, 3, 4, 5))
class GKPState(Benchmark):
    r"""Deterministic GKP codeword preparation.

    Size is the number of entangle-and-unentangle rounds :math:`n_\mathrm{cd}`.
    Unless ``delta`` is given, the initial squeezing is matched to it,
    :math:`\Delta = \sqrt{1/(2\pi n_\mathrm{cd})}` (:data:`MATCHING_CONSTANT`), so a
    larger size is both deeper and more squeezed, and the state gets better,
    not merely different.

    The **score** is the fidelity
    :math:`F = \langle\mu_\Delta|\rho_\mathrm{m}|\mu_\Delta\rangle` of the
    qumode's reduced state to the exact finite-energy codeword
    (:func:`finite_energy_gkp`) with the same :math:`\Delta`, and
    :math:`\mu = n_\mathrm{cd} \bmod 2`. Tracing out the qubit means residual
    entanglement lowers the score, as it should.

    Also measured, and reported alongside:

    * ``stabilizer_x`` :math:`= \mathrm{Re}\langle S_x\rangle =
      \langle\cos 2\sqrt{\pi}\hat x\rangle` and ``stabilizer_p``
      :math:`= \mathrm{Re}\langle S_p\rangle = \langle\cos 2\sqrt{\pi}\hat p\rangle`,
      for the ideal square-GKP stabilizers
      :math:`S_x = e^{i2\sqrt{\pi}\hat x}` and :math:`S_p = e^{i2\sqrt{\pi}\hat p}`,
      each read out exactly with a fresh ancilla. They are labelled by the
      quadrature in the exponent, as in Singh et al. (Eqs. 23-24, the
      :math:`\Delta \to 0` limit of :math:`S_{x,\Delta}, S_{p,\Delta}`). Some
      references label by the direction a stabilizer *displaces* instead,
      which swaps the names: :math:`S_p` shifts :math:`\hat x`;
    * ``qubit_purity`` :math:`= \tfrac12(1 + |\vec r|^2)` of the preparation
      qubit, 1 exactly when it ends unentangled;
    * ``p_g`` :math:`= (1 + \langle Z\rangle)/2`, the probability it ends in
      :math:`|g\rangle` (Singh's success probability).
    """

    family = Family.STATE_PREP
    size_label = "rounds"
    reference = (
        "Singh, Royer, Girvin et al., non-Abelian QSP GKP preparation, "
        "arXiv:2504.19992, Sec. 4.3 and App. F."
    )
    default_cutoff = 256
    default_metrics = (
        "num_qubits",
        "num_qumodes",
        "qubit_gates",
        "qumode_gates",
        "hybrid_gates",
        "total_gates",
        "depth",
        "mean_photon_number",
        "qumode_purity",
        "wigner_negativity",
        "truncation_cost",
    )
    transient_observables = frozenset({"rho"})

    def __init__(
        self,
        size: int,
        *,
        delta: float | None = None,
        wires: tuple[Any, Any] = ("q", "m"),
        ancilla: Any = "anc",
    ) -> None:
        r"""Build the benchmark with ``size`` rounds.

        Args:
            size: Number of rounds :math:`n_\mathrm{cd}`.
            delta: Peak width :math:`\Delta`. Defaults to
                :func:`matched_delta` of ``size``.
            wires: The ``(qubit, qumode)`` wire labels.
            ancilla: Wire for the stabilizer readouts; must differ from ``wires``.
        """
        super().__init__(
            size,
            delta=float(delta) if delta is not None else matched_delta(size),
            wires=tuple(wires),
            ancilla=ancilla,
        )

    def validate(self) -> None:
        """Reject bad sizes, widths and clashing wires."""
        super().validate()
        if not 0.0 < self._params["delta"] <= 1.0:
            raise ValueError(f"delta must lie in (0, 1], got {self._params['delta']}")
        if self._params["ancilla"] in self._params["wires"]:
            ancilla, wires = self._params["ancilla"], self._params["wires"]
            raise ValueError(f"ancilla wire {ancilla!r} must differ from {wires!r}")

    @property
    def n_cd(self) -> int:
        """Number of rounds."""
        return self.size

    @property
    def delta(self) -> float:
        r"""Peak width :math:`\Delta`."""
        return float(self.params["delta"])

    @property
    def logical(self) -> int:
        r"""Which codeword the rounds produce, :math:`n_\mathrm{cd} \bmod 2`."""
        return self.n_cd % 2

    @property
    def wires(self) -> tuple[Any, Any]:
        """The ``(qubit, qumode)`` wire labels."""
        return self.params["wires"]

    def prepare(self) -> None:
        """Queue the GKP preparation."""
        HybridGKPState(self.delta, self.n_cd, wires=list(self.wires))

    def observables(self) -> Mapping[str, Any]:
        """Qubit Bloch vector, qumode state, ``<N>`` and both ideal stabilizers."""
        qubit, qumode = self.wires
        ancilla = self.params["ancilla"]

        def stabilizer(phi: float) -> Any:
            # CD(sqrt(pi/2), phi) on a |+> ancilla imprints e^{+-i sqrt(pi) q},
            # q = x for phi = pi/2 and q = -p for phi = 0; <Z> after H is <cos 2 sqrt(pi) q>.
            qml.H(ancilla)
            hqml.ConditionalDisplacement(CD_AMPLITUDE, phi, [ancilla, qumode])
            qml.H(ancilla)
            return hqml.expval(qml.Z(ancilla))

        return {
            "qubit_x": lambda: hqml.expval(qml.X(qubit)),
            "qubit_y": lambda: hqml.expval(qml.Y(qubit)),
            "qubit_z": lambda: hqml.expval(qml.Z(qubit)),
            "n": lambda: hqml.expval(hqml.N(qumode)),
            "rho": lambda: hqml.density_matrix(wires=qumode),
            "stabilizer_x": lambda: stabilizer(np.pi / 2),
            "stabilizer_p": lambda: stabilizer(0.0),
        }

    def derived(self, measured: Mapping[str, Any]) -> dict[str, Any]:
        """Fidelity to the exact codeword, qubit purity and success probability."""
        rho = np.asarray(measured["rho"])
        target = finite_energy_gkp(self.delta, self.logical, rho.shape[0])
        bloch = np.array([real(measured[k]) for k in ("qubit_x", "qubit_y", "qubit_z")])
        return {
            "fidelity": clamp01(real(target @ rho @ target)),
            "qubit_purity": float(0.5 * (1.0 + bloch @ bloch)),
            "p_g": clamp01(0.5 * (1.0 + bloch[2])),
        }

    def score(self, measured: Mapping[str, Any]) -> float:
        r"""Return the fidelity to :math:`|\mu_\Delta\rangle`."""
        return clamp01(measured["fidelity"])

    def ideal(self) -> dict[str, Any]:
        r"""Return the target codeword and its own stabilizer values.

        Keys deliberately differ from the measured ones: the gap between the
        prepared state and the exact codeword is what the benchmark measures,
        not a truncation artifact, so the runner must not guard on it.
        """
        target = finite_energy_gkp(self.delta, self.logical, self.default_cutoff)
        dim = target.size
        a = np.diag(np.sqrt(np.arange(1, dim)), 1)
        x = (a + a.T) / np.sqrt(2)
        evals, evecs = np.linalg.eigh(x)
        coeffs = evecs.T @ target
        cos_x = float(np.sum(coeffs**2 * np.cos(2 * SQRT_PI * evals)))
        return {
            "target_logical": self.logical,
            "target_delta": self.delta,
            "target_squeezing_db": squeezing_db(self.delta),
            "target_stabilizer": cos_x,
            "unentangling_angles": unentangling_angles(self.n_cd),
        }
