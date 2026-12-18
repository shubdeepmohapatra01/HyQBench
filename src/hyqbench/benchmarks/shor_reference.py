# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
# ruff: noqa: D107
r"""Position-space reference for the CV-DV Shor circuit.

An independent simulator for the circuit of :mod:`~hyqbench.benchmarks.shor`,
written the way the paper reasons: wavefunctions :math:`\psi(x)` on a uniform
position grid, with every gate built by exponentiating its generator in that
basis. It exists to be a test oracle, in the same role the dense QuTiP
notebook plays for the QFT benchmark in this suite --- not to replace the
hybridlane circuit, which is what the benchmark actually measures.

Why a second simulator is worth having here
-------------------------------------------

The Fock simulation's error budget is dominated by truncation, and badly: a
peak of width :math:`\Delta` needs :math:`\approx 1.7/\Delta^2` Fock levels
before its tails fall below 1% (see
:func:`~hyqbench.benchmarks.shor.squeezed_cutoff`), while mode A's peaks are
*halved* :math:`m` times inside :math:`V_{a,N,m}`. So the thing most likely
to be wrong about a Fock number is the cutoff, not the circuit --- and a
disagreement between the two cannot be diagnosed from inside one of them.

This reference fails differently. Its error is aliasing, set by the grid
spacing ``dx`` and span ``n*dx``, and it needs
:math:`n \sim x_{\max}/\Delta_{\min}` points rather than
:math:`1.7/\Delta_{\min}^2` levels --- a factor :math:`1/\Delta` better,
which is a useful constant but not an asymptotic rescue. Two simulators whose
leading errors are unrelated, agreeing, is evidence; one simulator near its
own limit is not.

Design
------

Every gate is a dense :math:`n \times n` matrix in the position basis, from
the grid's own quadrature operators:

.. math::

    Q = \mathrm{diag}(x_j), \qquad
    P = U^\dagger \mathrm{diag}(p_k)\, U, \qquad
    \hat n = (Q^2 + P^2 - I)/2

with :math:`U` the unitary DFT between the two grids. The paper's gates are
then :math:`M_\alpha = e^{-i\log\alpha\,(QP+PQ)/2}`,
:math:`e^{-iRP}`, :math:`e^{i\pi Q}` (already diagonal) and
:math:`e^{\mp i\pi\hat n/2}`, each exponentiated once and cached.

Two deliberate differences from the circuit under test, both so that this
side is the *ideal* unitary rather than a second copy of the same
decomposition:

* Qubit-controlled gates are applied directly to the :math:`\ket{1}` branch,
  rather than being built from :math:`\sigma_z`-conditioned gates.
* :math:`\mathrm{ctrl}M_\alpha` applies :math:`M_\alpha` to that branch
  rather than going through the paper's two controlled rotations.

Each mode carries its own grid, which is what keeps this affordable: mode B
only ever holds wide peaks, so it needs far fewer points than A or C.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.linalg import expm

__all__ = [
    "Grid",
    "ReferenceCircuit",
    "comb_wavefunction",
    "gaussian_wavefunction",
]


# ---------------------------------------------------------------------------
# Grid and single-mode operators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    r"""A uniform, centred position grid and its conjugate momentum grid.

    The grids are :math:`x_j = (j - n/2)\,dx` and :math:`p_k = (k - n/2)\,dp`
    with :math:`dx\,dp = 2\pi/n`, which is the pairing that makes the DFT
    between them unitary.

    Choosing the two numbers is the whole art of using this reference:
    ``dx`` must resolve the narrowest peak the mode ever holds (about four
    samples across :math:`\Delta` is comfortable) and ``n*dx`` must span the
    largest position it ever holds, with room for the tails.

    Args:
        n: Number of grid points. Even, so that the grid is symmetric.
        dx: Grid spacing.
    """

    n: int
    dx: float

    def __post_init__(self) -> None:
        if self.n % 2:
            raise ValueError(f"grid size must be even, got {self.n}")

    @property
    def dp(self) -> float:
        r"""Momentum spacing, :math:`2\pi/(n\,dx)`."""
        return 2 * np.pi / (self.n * self.dx)

    @property
    def span(self) -> float:
        """Width of the position window."""
        return self.n * self.dx

    @cached_property
    def x(self) -> np.ndarray:
        """Position grid, centred on zero."""
        return (np.arange(self.n) - self.n // 2) * self.dx

    @cached_property
    def p(self) -> np.ndarray:
        """Momentum grid, centred on zero."""
        return (np.arange(self.n) - self.n // 2) * self.dp

    @cached_property
    def dft(self) -> np.ndarray:
        r"""The unitary DFT between the two grids, :math:`U_{kj} = e^{-ip_k x_j}/\sqrt n`."""
        return np.exp(-1j * np.outer(self.p, self.x)) / np.sqrt(self.n)

    @cached_property
    def Q(self) -> np.ndarray:  # noqa: N802
        """Position operator, diagonal in this basis."""
        return np.diag(self.x).astype(complex)

    @cached_property
    def P(self) -> np.ndarray:  # noqa: N802
        """Momentum operator, diagonal in the conjugate basis."""
        u = self.dft
        return u.conj().T @ np.diag(self.p).astype(complex) @ u

    @cached_property
    def number(self) -> np.ndarray:
        r"""Number operator, :math:`\hat n = (Q^2 + P^2 - I)/2`."""
        q, p = self.Q, self.P
        return (q @ q + p @ p - np.eye(self.n)) / 2

    # -- gates ------------------------------------------------------------

    def multiply(self, alpha: float) -> np.ndarray:
        r""":math:`M_\alpha = S(-\log\alpha)`, so :math:`\ket{x} \to \ket{\alpha x}`."""
        q, p = self.Q, self.P
        return expm(-1j * np.log(alpha) * (q @ p + p @ q) / 2)

    def translate(self, shift: float) -> np.ndarray:
        r""":math:`e^{-iRP}`, so :math:`\ket{x} \to \ket{x + R}`."""
        return expm(-1j * shift * self.P)

    def phase_q(self, c: float) -> np.ndarray:
        r""":math:`e^{icQ}`, diagonal: a momentum displacement by ``c``."""
        return np.diag(np.exp(1j * c * self.x))

    def rotation(self, theta: float) -> np.ndarray:
        r""":math:`R(\theta) = e^{-i\theta\hat n}`, a phase-space rotation."""
        return expm(-1j * theta * self.number)


def gaussian_wavefunction(grid: Grid, delta: float, center: float = 0.0) -> np.ndarray:
    r"""Return :math:`\chi_\Delta(z)` on ``grid``, normalized on the grid.

    The paper's approximate position eigenstate (Section 2.1),
    :math:`\Psi_\Delta(x) = (\pi\Delta^2)^{-1/4} e^{-x^2/(2\Delta^2)}`, whose
    probability density has variance :math:`\Delta^2/2`.

    Args:
        grid: The mode's grid.
        delta: Peak width.
        center: Peak position.

    Returns:
        A complex array of length ``grid.n``.
    """
    psi = np.exp(-((grid.x - center) ** 2) / (2 * delta**2)).astype(complex)
    return psi / np.sqrt(np.sum(np.abs(psi) ** 2))


def comb_wavefunction(
    grid: Grid,
    kappa: float,
    delta: float,
    spacing: float = 1.0,
    center: float = 0.0,
    window: tuple[float, float] | None = None,
) -> np.ndarray:
    r"""Return the approximate GKP state :math:`\mathrm{GKP}_{\kappa,\Delta}`.

    .. math::

        \mathrm{GKP}_{\kappa,\Delta}(x) \propto \sum_{z \in \mathbb{Z}}
            e^{-\kappa^2 z^2/2}\, e^{-(x-z)^2/(2\Delta^2)}

    (Eq. 1), with peaks on the **integers** --- the paper's convention, which
    differs from the error-correction literature's :math:`\sqrt{2\pi}`
    spacing. ``spacing`` generalizes that to the :math:`N`-spaced comb
    :math:`M_N \mathrm{GKP}` used in mode B, and ``center`` to the
    :math:`e^{-iRP}` shift applied to mode A.

    Args:
        grid: The mode's grid.
        kappa: Envelope width; the number of visible peaks is
            :math:`\sim 1/(\kappa \cdot \mathrm{spacing})`.
        delta: Width of each peak, before scaling by ``spacing``.
        spacing: Distance between peaks.
        center: Where the envelope is centred.
        window: Optional ``(low, high)`` restriction of the support, applied
            as the paper's projection :math:`\Pi_{[-1/2,\,2R-1/2]}` (circuit
            4 of the supplementary material). Mode A needs it at small
            :math:`m`: the pseudomodular power is only
            :math:`a^x \bmod N` for :math:`x \in \{0, \ldots, 2^m-1\}`, and
            at :math:`m = 2` a Gaussian envelope wide enough to span four
            peaks also spills onto :math:`x < 0` and :math:`x \ge 2^m`,
            where the arithmetic means nothing. The paper does not have to
            care, since its :math:`\kappa_A = 2^{-16n}` envelope sits far
            inside a register of :math:`2^{17n}` slots.

    Returns:
        A complex array of length ``grid.n``.
    """
    reach = max(int(np.ceil(grid.span / (2 * spacing))) + 1, 1)
    psi = np.zeros(grid.n, dtype=complex)
    for z in range(-reach, reach + 1):
        envelope = np.exp(-(kappa**2) * z**2 / 2)
        if envelope < 1e-300:
            continue
        psi += envelope * np.exp(
            -((grid.x - center - z * spacing) ** 2) / (2 * (delta * spacing) ** 2)
        )
    if window is not None:
        psi = np.where((grid.x >= window[0]) & (grid.x <= window[1]), psi, 0.0)
    norm = np.sqrt(np.sum(np.abs(psi) ** 2))
    if norm == 0:
        raise ValueError("comb has no support on this grid; check spacing and span")
    return psi / norm


# ---------------------------------------------------------------------------
# The circuit
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _cached_gate(grid: Grid, kind: str, value: float) -> np.ndarray:
    """Build and cache one single-mode gate matrix.

    ``expm`` on a few hundred points is milliseconds, but ``V_{a,N,m}`` asks
    for the same handful of matrices thousands of times.
    """
    if kind == "multiply":
        return grid.multiply(value)
    if kind == "translate":
        return grid.translate(value)
    if kind == "phase_q":
        return grid.phase_q(value)
    if kind == "rotation":
        return grid.rotation(value)
    raise ValueError(f"unknown gate {kind!r}")


class ReferenceCircuit:
    r"""The circuit :math:`Q_{a,N}` on three position grids and a qubit.

    The state is held as an array of shape ``(2, nA, nB, nC)``: axis 0 is the
    qubit, the rest are modes A, B and C. Gates mutate it in place, so the
    usual pattern is to build, apply, and then read
    :meth:`momentum_density`.

    Args:
        grid_a: Grid for mode A, which holds the exponent register. Needs
            the finest spacing: its peaks are halved ``m`` times.
        grid_b: Grid for mode B, which holds the pseudomodular power. Needs
            the widest span but the coarsest spacing.
        grid_c: Grid for mode C, the bit sink. Its peaks *widen*, by
            :math:`2^m`, so it needs span rather than resolution.
    """

    def __init__(self, grid_a: Grid, grid_b: Grid, grid_c: Grid) -> None:
        self.grids = (grid_a, grid_b, grid_c)
        self.state = np.zeros((2, grid_a.n, grid_b.n, grid_c.n), dtype=complex)

    # -- construction -----------------------------------------------------

    def set_product(
        self,
        psi_a: np.ndarray,
        psi_b: np.ndarray,
        psi_c: np.ndarray,
        qubit: np.ndarray | None = None,
    ) -> ReferenceCircuit:
        r"""Set the state to a product state, with the qubit in :math:`\ket 0`.

        Args:
            psi_a: Mode A wavefunction.
            psi_b: Mode B wavefunction.
            psi_c: Mode C wavefunction.
            qubit: Optional qubit amplitudes; defaults to :math:`\\ket 0`.

        Returns:
            ``self``, for chaining.
        """
        if qubit is None:
            qubit = np.array([1.0, 0.0], dtype=complex)
        self.state = np.einsum("q,a,b,c->qabc", qubit, psi_a, psi_b, psi_c)
        return self

    # -- primitives -------------------------------------------------------

    def _axis(self, mode: str) -> int:
        return {"A": 1, "B": 2, "C": 3}[mode]

    def _grid(self, mode: str) -> Grid:
        return self.grids[self._axis(mode) - 1]

    def apply_mode(self, mode: str, matrix: np.ndarray, branch: int | None = None) -> None:
        """Apply a single-mode ``matrix`` to ``mode``.

        Args:
            mode: One of ``"A"``, ``"B"``, ``"C"``.
            matrix: The gate, in the position basis.
            branch: If given, apply only to that qubit branch, which is how
                a projector-controlled gate is realized here.
        """
        axis = self._axis(mode)
        if branch is None:
            self.state = np.moveaxis(np.moveaxis(self.state, axis, -1) @ matrix.T, -1, axis)
            return
        block = np.moveaxis(self.state[branch], axis - 1, -1) @ matrix.T
        self.state[branch] = np.moveaxis(block, -1, axis - 1)

    def apply_qubit(self, matrix: np.ndarray) -> None:
        """Apply a 2x2 ``matrix`` to the qubit."""
        self.state = np.einsum("ij,j...->i...", matrix, self.state)

    def gate(self, mode: str, kind: str, value: float) -> np.ndarray:
        """Return one of ``mode``'s cached gate matrices."""
        return _cached_gate(self._grid(mode), kind, value)

    # -- the paper's gates ------------------------------------------------

    HADAMARD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)

    def multiply(self, mode: str, alpha: float, branch: int | None = None) -> None:
        r"""Apply :math:`M_\alpha` to ``mode`` (Fig. 3a)."""
        if alpha == 1:
            return
        self.apply_mode(mode, self.gate(mode, "multiply", alpha), branch)

    def translate(self, mode: str, shift: float, branch: int | None = None) -> None:
        r"""Apply :math:`e^{-i\,\mathrm{shift}\,P}` to ``mode`` (Fig. 3b)."""
        self.apply_mode(mode, self.gate(mode, "translate", shift), branch)

    def extract_lsb(self, mode: str, sign: float = 1.0) -> None:
        r"""XOR the LSB of ``mode``'s position into the qubit (Fig. 3d).

        :math:`H\,(\mathrm{ctrl}\,e^{\pm i\pi Q})\,H`, exact for integer
        positions.

        ``sign`` selects the adjoint, which is **not** the same operation:
        :math:`(\mathrm{ctrl}\,e^{i\pi Q})^2 = \mathrm{ctrl}\,e^{2i\pi Q}
        \neq I`, so this gate is not an involution. On an exact integer the
        two signs are indistinguishable, since
        :math:`e^{i\pi x} = e^{-i\pi x} = (-1)^x`; they differ precisely on
        the off-integer content that finite squeezing produces, which is the
        content :math:`V_\alpha^\dagger` has to undo.

        Args:
            mode: Which mode to read.
            sign: ``+1`` for the gate, ``-1`` for its adjoint.
        """
        self.apply_qubit(self.HADAMARD)
        self.apply_mode(mode, self.gate(mode, "phase_q", sign * np.pi), branch=1)
        self.apply_qubit(self.HADAMARD)

    def v_alpha(self, alpha: float) -> None:
        r"""Apply :math:`V_\alpha` (Eq. 14).

        .. math::

            \ket{x}\ket{y}\ket{z}\ket{0} \mapsto
            \ket{(x - x_0)/2}\, \ket{\alpha^{x_0} y}\, \ket{2z + x_0}\, \ket{0}
        """
        self.multiply("C", 2.0)
        self.extract_lsb("A")
        self.translate("A", -1.0, branch=1)
        self.multiply("B", alpha, branch=1)
        self.translate("C", 1.0, branch=1)
        self.extract_lsb("C")
        self.multiply("A", 0.5)

    def v_alpha_adjoint(self, alpha: float) -> None:
        r"""Apply :math:`V_\alpha^\dagger`, the exact reverse of :meth:`v_alpha`.

        Each of the seven steps is inverted and the order reversed, the LSB
        extractions included --- see :meth:`extract_lsb` on why ``sign=-1``
        is needed there rather than a second copy of the same gate.
        """
        self.multiply("A", 2.0)
        self.extract_lsb("C", sign=-1.0)
        self.translate("C", -1.0, branch=1)
        self.multiply("B", 1 / alpha, branch=1)
        self.translate("A", 1.0, branch=1)
        self.extract_lsb("A", sign=-1.0)
        self.multiply("C", 0.5)

    def v_anm(self, a: int, N: int, m: int) -> None:
        r"""Apply :math:`V_{a,N,m}`: :math:`y \mapsto f_{a,N,m}(x)\, y` (Eq. 16).

        The first :math:`m` factors do the multiplication and spill
        :math:`x`'s bits into mode C; the :math:`(V_1^\dagger)^m` tail puts
        them back.
        """
        for i in range(m):
            self.v_alpha(float(pow(a, 2**i, N)))
        for _ in range(m):
            self.v_alpha_adjoint(1.0)

    def v_anm_adjoint(self, a: int, N: int, m: int) -> None:
        r"""Apply :math:`V_{a,N,m}^\dagger`: :math:`y \mapsto y / f_{a,N,m}(x)`."""
        for _ in range(m):
            self.v_alpha(1.0)
        for i in reversed(range(m)):
            self.v_alpha_adjoint(float(pow(a, 2**i, N)))

    def u_anm(self, a: int, N: int, m: int) -> None:
        r"""Apply :math:`U_{a,N,m}`: :math:`y \mapsto y + f_{a,N,m}(x)` (Eq. 22)."""
        self.v_anm_adjoint(a, N, m)
        self.translate("B", 1.0)
        self.v_anm(a, N, m)

    # -- readout ----------------------------------------------------------

    def norm(self) -> float:
        """Return the state's norm, which should stay at 1."""
        return float(np.sqrt(np.sum(np.abs(self.state) ** 2)))

    def qubit_populations(self) -> np.ndarray:
        """Return ``[P(0), P(1)]`` for the qubit."""
        return np.array([np.sum(np.abs(self.state[b]) ** 2) for b in (0, 1)])

    def position_moments(self, mode: str) -> tuple[float, float]:
        r"""Return :math:`(\langle x \rangle, \mathrm{sd}(x))` for ``mode``."""
        grid = self._grid(mode)
        axis = self._axis(mode)
        density = np.sum(
            np.abs(self.state) ** 2,
            axis=tuple(i for i in range(4) if i != axis),
        )
        density = density / density.sum()
        mean = float(density @ grid.x)
        second = float(density @ grid.x**2)
        return mean, float(np.sqrt(max(second - mean**2, 0.0)))

    def momentum_density(self, mode: str = "A") -> tuple[np.ndarray, np.ndarray]:
        r"""Return ``(w, density)`` for a homodyne :math:`P` measurement.

        The outcome is reported in the paper's units, :math:`w = p/2\pi`,
        because its analysis uses the :math:`e^{2\pi i x w}` convention: the
        comb of peaks then sits at :math:`w \equiv d/r \pmod 1`, which is
        what the post-processing in Definition 2.1 reads.

        Args:
            mode: Which mode to measure. The algorithm measures A.

        Returns:
            ``w`` in increasing order, and a density normalized so that
            ``sum(density) * (w[1] - w[0]) == 1``.
        """
        grid = self._grid(mode)
        axis = self._axis(mode)
        amplitudes = np.moveaxis(self.state, axis, -1) @ grid.dft.T
        weights = np.sum(np.abs(amplitudes) ** 2, axis=(0, 1, 2))
        w = grid.p / (2 * np.pi)
        dw = grid.dp / (2 * np.pi)
        return w, weights / (weights.sum() * dw)

    def edge_weight(self, mode: str, fraction: float = 0.02) -> float:
        r"""Return the probability sitting in the outer ``fraction`` of ``mode``'s grid.

        **The guard this simulator needs.** Every gate here is unitary *on
        the grid*, so a wavefunction pushed past the window does not lose
        norm --- it aliases back in and quietly corrupts the result while
        ``norm()`` still reads 1.000000. Checking the norm proves nothing;
        checking the edges does. This plays the role
        ``cutoff_stability`` plays for the Fock simulations.

        A mode's span has to hold more than its nominal positions, because
        :math:`M_\alpha` widens peaks as well as moving them: mode B's peak
        of width :math:`\Delta_B` becomes :math:`f_{a,N,m}(x)\Delta_B`, so at
        :math:`f = 4` a seemingly comfortable window is not.

        Keep ``fraction`` small. It is a fraction of the *grid*, not of the
        occupied region, and a mode whose content legitimately sits far from
        the origin --- mode B holds :math:`f_{a,N,m}(x)`, which reaches 21
        for :math:`N = 55, a = 21` --- will have that peak inside a
        generously-sized "edge" and report a false alarm.

        Args:
            mode: Which mode to check.
            fraction: How much of each end counts as "the edge".

        Returns:
            The weight in the edges; anything above ~1e-4 is worth a second
            look, and above ~1e-2 the run is not to be trusted.
        """
        axis = self._axis(mode)
        density = np.sum(
            np.abs(self.state) ** 2, axis=tuple(i for i in range(4) if i != axis)
        )
        density = density / density.sum()
        edge = max(int(len(density) * fraction), 1)
        return float(density[:edge].sum() + density[-edge:].sum())

    def edge_report(self, fraction: float = 0.02) -> dict[str, float]:
        """Return :meth:`edge_weight` for all three modes."""
        return {mode: self.edge_weight(mode, fraction) for mode in ("A", "B", "C")}

    def reduced_density_matrix(self, mode: str = "A") -> np.ndarray:
        """Return one mode's reduced density matrix, tracing out the rest."""
        axis = self._axis(mode)
        n = self._grid(mode).n
        psi = np.moveaxis(self.state, axis, -1).reshape(-1, n)
        return psi.conj().T @ psi

    def momentum_density_at(
        self, w: np.ndarray, mode: str = "A", normalize: bool = True
    ) -> np.ndarray:
        r"""Return the homodyne density at arbitrary ``w``, off the FFT grid.

        .. math::

            p(w) = \bra{w} \rho_{\mathrm{mode}} \ket{w},
            \qquad \braket{w | x_j} \propto e^{2\pi i w x_j}

        Using the reduced density matrix rather than
        :meth:`momentum_density` **decouples the resolution in** :math:`w`
        **from the grid span**, which matters here: the FFT's spacing is
        :math:`dw = 1/(n\,dx)`, so resolving a comb whose teeth are
        :math:`1/r` apart would otherwise force a position window tens of
        units wide --- pure zero-padding, paid for in three-mode memory. This
        way mode A's grid only has to hold the register.

        Args:
            w: Outcomes to evaluate, in units of :math:`p/2\pi`.
            mode: Which mode to measure.
            normalize: Scale to unit area over the supplied ``w``.

        Returns:
            The density at each ``w``.
        """
        grid = self._grid(mode)
        rho = self.reduced_density_matrix(mode)
        phase = np.exp(2j * np.pi * np.outer(np.asarray(w, dtype=float), grid.x))
        density = np.einsum("wj,jk,wk->w", phase, rho, phase.conj()).real
        if normalize and len(w) > 1:
            density = density / np.trapezoid(density, w)
        return density
