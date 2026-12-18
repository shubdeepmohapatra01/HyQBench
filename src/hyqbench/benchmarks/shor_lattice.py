# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Exact cell-lattice simulator for the CV-DV Shor circuit.

Simulates the circuit :math:`Q_{a,N}` of Brenner, Caha, Coiteux-Roy and
König (arXiv:2412.13164) at the level of its composite gates (Fig. 3), with
the same ideal semantics as :mod:`~hyqbench.benchmarks.shor_reference`, but
built on three structural facts that make the cost independent of :math:`N`:

1. **Modes A and C are only ever scaled, translated by integers, and given
   position-dependent phases** (:math:`M_\alpha`, :math:`e^{\mp iP}`,
   :math:`e^{\pm i\pi Q}`), possibly qubit-controlled. Each mode is tiled by
   cells -- unit cells for A, cells of width :math:`2^{-m}` for C, in that
   mode's *frame* -- sampled on a fixed local grid. A scaling is a relabelling
   of the frame, every translation the circuit performs is a whole number of
   cells, and a phase is pointwise, so **no gate ever resamples**: the
   simulation is exact up to how the initial wavefunctions are sampled.
2. **Mode B is never a control.** Its state is the initial comb pushed through
   an affine map :math:`y \mapsto s\,y + t` that depends on the branch, with
   :math:`s, t` rational. B is carried as that map (exact ``Fraction``\ s), and
   enters the readout only through the overlaps :math:`\langle B_{k'}|B_k\rangle`.
3. **The readout needs no momentum grid.** The post-processing only sees
   :math:`c = \mathrm{round}(q\,\mathrm{frac}(w))`, and the projector onto one
   rounding cell has a position-space kernel supported on integer lags, so

   .. math::

       P(c) = \sum_{n \in \mathbb{Z}} e^{2\pi i c n/q}\,
              \frac{\sin(\pi n/q)}{\pi n}\, C(n), \qquad
       C(n) = \mathrm{Tr}\bigl[\rho_A\, e^{-inP}\bigr],

   with :math:`C(n)` the autocorrelation of mode A's reduced state at lag
   :math:`n` cells (the :math:`n = 0` factor is :math:`1/q`).

The state is a sparse dict ``(b_key, cell_a, cell_c) -> array[2, nd_a, nd_c]``
(qubit, A local, C local). Entries whose weight falls below ``prune`` are
dropped and their weight reported, so nothing is lost silently.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .gkp_state import hermite_functions
from .shor import multiplicative_order, post_process, shor_modulus

SQRT_PI = math.sqrt(math.pi)

# ---------------------------------------------------------------------------
# Initial states, as functions of position in the paper's units
# ---------------------------------------------------------------------------


def comb_function(kappa: float, delta: float, center: float = 0.0, spacing: float = 1.0):
    r"""Return :math:`x \mapsto \mathrm{GKP}_{\kappa,\Delta}((x - c)/s)`, Eq. (1), unnormalized."""
    z_max = int(math.ceil(6.0 / max(kappa, 1e-12))) + 1

    def f(x):
        x = (np.asarray(x, dtype=float) - center) / spacing
        z0 = np.round(x)
        out = np.zeros_like(x, dtype=complex)
        reach = int(math.ceil(8 * delta)) + 1
        for off in range(-reach, reach + 1):
            z = z0 + off
            ok = np.abs(z) <= z_max
            out += np.where(ok, np.exp(-(kappa**2) * z**2 / 2 - (x - z) ** 2 / (2 * delta**2)), 0)
        return out

    return f


def gaussian_function(delta: float, center: float = 0.0):
    """Return a Gaussian of width ``delta``, unnormalized."""
    return lambda x: np.exp(-((np.asarray(x, dtype=float) - center) ** 2) / (2 * delta**2)).astype(
        complex
    )


@dataclass
class FockComb:
    r"""A single-mode state given by Fock amplitudes, as a function of the paper's position.

    ``scale`` maps the paper's position to hybridlane's, :math:`x_{hl} = s\,(x - c)`:
    a square-lattice GKP :math:`|0_L\rangle` has peaks :math:`2\sqrt\pi` apart, so
    ``scale = 2 sqrt(pi)`` gives integer spacing, and ``scale = 2 sqrt(pi)/N`` spacing N.
    Mixed states are carried as their eigen-decomposition.
    """

    vectors: np.ndarray  # (k, dim) eigenvectors
    weights: np.ndarray  # (k,)
    scale: float = 2 * SQRT_PI
    center: float = 0.0

    @classmethod
    def from_density_matrix(cls, rho, keep: float = 1e-6, **kw) -> FockComb:
        lam, vec = np.linalg.eigh(rho)
        order = np.argsort(lam)[::-1]
        lam, vec = lam[order], vec[:, order]
        sel = lam > keep * lam[0]
        return cls(vec[:, sel].T.copy(), lam[sel] / lam[sel].sum(), **kw)

    def component(self, j: int):
        c = self.vectors[j]
        dim = c.size

        def f(x):
            xs = self.scale * (np.asarray(x, dtype=float) - self.center)
            flat = xs.ravel()
            return (c @ hermite_functions(flat, dim)).reshape(xs.shape) * math.sqrt(self.scale)

        return f


# ---------------------------------------------------------------------------
# The simulator
# ---------------------------------------------------------------------------

HADAMARD = np.array([[1, 1], [1, -1]]) / math.sqrt(2)


@dataclass
class LatticeShor:
    """Cell-lattice simulation of Q_{a,N} (see the module docstring).

    Args:
        m: Exponent register size, which fixes mode C's cell width 2^-m.
        nd_a: Samples per A cell (unit width in A's frame).
        nd_c: Samples per C cell (width 2^-m in C's frame).
        prune: Drop entries whose weight falls below this.
    """

    m: int
    nd_a: int = 64
    nd_c: int = 32
    prune: float = 1e-14
    state: dict = field(default_factory=dict)
    lam_a: Fraction = Fraction(1)
    lam_c: Fraction = Fraction(1)
    pruned: float = 0.0

    def __post_init__(self):
        self.cell_c = Fraction(1, 2**self.m)
        self.delta_a = (np.arange(self.nd_a) + 0.5) / self.nd_a - 0.5  # in A cells
        self.delta_c = (np.arange(self.nd_c) + 0.5) / self.nd_c - 0.5  # in C cells
        self.dA = 1.0 / self.nd_a
        self.dC = float(self.cell_c) / self.nd_c

    # -- initialization ---------------------------------------------------------

    def set_product(self, psi_a: Callable, psi_c: Callable, cells_a, cells_c) -> None:
        """Start in psi_a(x) psi_c(z) |0>, with B at the identity map; normalizes."""
        self.state = {}
        self.lam_a, self.lam_c = Fraction(1), Fraction(1)
        a_vals = {ca: psi_a(ca + self.delta_a) for ca in cells_a}
        c_vals = {
            cc: psi_c(float(cc * self.cell_c) + self.delta_c * float(self.cell_c)) for cc in cells_c
        }
        key_b = (Fraction(1), Fraction(0))
        total = 0.0
        for ca, va in a_vals.items():
            for cc, vc in c_vals.items():
                arr = np.zeros((2, self.nd_a, self.nd_c), complex)
                arr[0] = np.outer(va, vc)
                w = float(np.sum(np.abs(arr) ** 2)) * self.dA * self.dC
                if w > self.prune:
                    self.state[(key_b, ca, cc)] = arr
                    total += w
        for arr in self.state.values():
            arr /= math.sqrt(total)

    def norm(self) -> float:
        return sum(float(np.sum(np.abs(a) ** 2)) for a in self.state.values()) * self.dA * self.dC

    # -- primitive gates --------------------------------------------------------

    def _move(self, branch, rekey):
        """Rebuild the state, moving qubit component(s) ``branch`` to ``rekey(key)``."""
        new: dict = {}
        for key, arr in self.state.items():
            for q in (0, 1):
                if branch is not None and q != branch:
                    target = key
                else:
                    target = rekey(key)
                part = arr[q]
                if not part.any():
                    continue
                dest = new.get(target)
                if dest is None:
                    dest = new[target] = np.zeros_like(arr)
                dest[q] += part
        self.state = new

    def multiply(self, mode: str, alpha, branch: int | None = None) -> None:
        r"""Apply :math:`M_\alpha`; only mode B may be qubit-controlled here."""
        alpha = Fraction(alpha).limit_denominator(10**12)
        if alpha == 1:
            return
        if mode == "A":
            assert branch is None
            self.lam_a *= alpha
        elif mode == "C":
            assert branch is None
            self.lam_c *= alpha
        else:
            self._move(branch, lambda k: ((k[0][0] * alpha, k[0][1] * alpha), k[1], k[2]))

    def translate(self, mode: str, shift, branch: int | None = None) -> None:
        r"""Apply :math:`e^{-i\,\mathrm{shift}\,P}`: :math:`x \mapsto x + \mathrm{shift}`."""
        shift = Fraction(shift)
        if mode == "B":
            self._move(branch, lambda k: ((k[0][0], k[0][1] + shift), k[1], k[2]))
            return
        if mode == "A":
            cells = shift / self.lam_a
            assert cells.denominator == 1, f"A shift {shift} is not whole cells at frame {self.lam_a}"
            d = int(cells)
            self._move(branch, lambda k: (k[0], k[1] + d, k[2]))
        else:
            cells = shift / (self.lam_c * self.cell_c)
            assert cells.denominator == 1, f"C shift {shift} is not whole cells at frame {self.lam_c}"
            d = int(cells)
            self._move(branch, lambda k: (k[0], k[1], k[2] + d))

    def phase(self, mode: str, c: float, branch: int = 1) -> None:
        r"""Apply :math:`e^{i c x}` to the ``branch`` component of ``mode``."""
        lam = float(self.lam_a if mode == "A" else self.lam_c)
        for key, arr in self.state.items():
            if mode == "A":
                x = lam * (key[1] + self.delta_a)
                arr[branch] *= np.exp(1j * c * x)[:, None]
            else:
                x = lam * float(self.cell_c) * (key[2] + self.delta_c)
                arr[branch] *= np.exp(1j * c * x)[None, :]

    def hadamard(self) -> None:
        for arr in self.state.values():
            a0, a1 = arr[0].copy(), arr[1]
            arr[0] = (a0 + a1) / math.sqrt(2)
            arr[1] = (a0 - a1) / math.sqrt(2)

    def _prune(self) -> None:
        keep = {}
        for key, arr in self.state.items():
            w = float(np.sum(np.abs(arr) ** 2)) * self.dA * self.dC
            if w > self.prune:
                keep[key] = arr
            else:
                self.pruned += w
        self.state = keep

    # -- composite gates (Fig. 3) -----------------------------------------------

    def extract_lsb(self, mode: str, sign: float = 1.0) -> None:
        self.hadamard()
        self.phase(mode, sign * math.pi, branch=1)
        self.hadamard()

    def v_alpha(self, alpha) -> None:
        self.multiply("C", 2)
        self.extract_lsb("A")
        self.translate("A", -1, branch=1)
        self.multiply("B", alpha, branch=1)
        self.translate("C", 1, branch=1)
        self.extract_lsb("C")
        self.multiply("A", Fraction(1, 2))
        self._prune()

    def v_alpha_adjoint(self, alpha) -> None:
        self.multiply("A", 2)
        self.extract_lsb("C", sign=-1.0)
        self.translate("C", -1, branch=1)
        self.multiply("B", 1 / Fraction(alpha), branch=1)
        self.translate("A", 1, branch=1)
        self.extract_lsb("A", sign=-1.0)
        self.multiply("C", Fraction(1, 2))
        self._prune()

    def v_anm(self, a: int, N: int) -> None:
        for i in range(self.m):
            self.v_alpha(pow(a, 2**i, N))
        for _ in range(self.m):
            self.v_alpha_adjoint(1)

    def v_anm_adjoint(self, a: int, N: int) -> None:
        for _ in range(self.m):
            self.v_alpha(1)
        for i in reversed(range(self.m)):
            self.v_alpha_adjoint(pow(a, 2**i, N))

    def u_anm(self, a: int, N: int) -> None:
        self.v_anm_adjoint(a, N)
        self.translate("B", 1)
        self.v_anm(a, N)

    # -- readout ----------------------------------------------------------------

    def b_keys(self) -> list:
        return sorted({k[0] for k in self.state})

    def lag_correlations(self, overlap: Callable) -> dict[int, complex]:
        r"""Return :math:`C(n) = \sum_{k,k'} G_{kk'} \sum \psi_k(x)\,\overline{\psi_{k'}(x-n)}`.

        ``overlap(k, k_prime)`` returns :math:`\langle B_{k'}|B_k\rangle`.
        """
        assert self.lam_a == 1, "mode A must be back in its own frame"
        keys = self.b_keys()
        gram = {(k, kp): overlap(k, kp) for k in keys for kp in keys}
        # group by (C cell, B key): a matrix whose rows are the A cells
        groups: dict = {}
        for (kb, ca, cc), arr in self.state.items():
            groups.setdefault(cc, {}).setdefault(kb, []).append((ca, arr.ravel()))
        corr: dict[int, complex] = {}
        scale = self.dA * self.dC
        for by_key in groups.values():
            mats = {}
            for kb, rows in by_key.items():
                cells = np.array([ca for ca, _ in rows])
                mats[kb] = (cells, np.stack([v for _, v in rows]))
            for kb, (cells, mat) in mats.items():
                for kbp, (cellsp, matp) in mats.items():
                    g = gram[(kb, kbp)]
                    if g == 0:
                        continue
                    inner = matp.conj() @ mat.T  # [i', i] = <psi_{k'}(cell'_i') | psi_k(cell_i)>
                    lags = cells[None, :] - cellsp[:, None]
                    for n in np.unique(lags):
                        val = g * inner[lags == n].sum() * scale
                        corr[int(n)] = corr.get(int(n), 0) + val
        return corr

    def cell_probabilities(self, q: int, overlap: Callable) -> np.ndarray:
        """Return P(c) for c in Z_q, the rounded fractional momentum (module docstring)."""
        corr = self.lag_correlations(overlap)
        c = np.arange(q)
        p = np.zeros(q)
        for n, val in corr.items():
            weight = 1.0 / q if n == 0 else math.sin(math.pi * n / q) / (math.pi * n)
            p += (val * np.exp(2j * math.pi * c * n / q)).real * weight
        return p


# ---------------------------------------------------------------------------
# Mode B overlaps
# ---------------------------------------------------------------------------


def b_overlap_function(psi_b0: Callable, support: tuple[float, float], width: float, points_per_width=12):
    r"""Return ``overlap(k, k')`` for mode B states :math:`B_k(y) = B_0((y - t)/s)/\sqrt{s}`.

    Computed by quadrature over :math:`B_0`'s support after the substitution
    :math:`y = s u + t`: :math:`\langle B_{k'}|B_k\rangle = \sqrt{s/s'}\int
    \overline{B_0((s u + t - t')/s')}\, B_0(u)\, du`.
    """
    lo, hi = support
    cache: dict = {}

    def overlap(k, kp):
        if (k, kp) in cache:
            return cache[(k, kp)]
        (s, t), (sp, tp) = k, kp
        ratio = float(s / sp)
        du = width * min(1.0, 1.0 / ratio) / points_per_width
        u = np.arange(lo, hi, du)
        v = (float(s) * u + float(t - tp)) / float(sp)
        val = math.sqrt(ratio) * np.sum(np.conj(psi_b0(v)) * psi_b0(u)) * du
        cache[(k, kp)] = val
        cache[(kp, k)] = np.conj(val)
        return val

    return overlap


def normalized(psi: Callable, support: tuple[float, float], width: float) -> Callable:
    lo, hi = support
    u = np.arange(lo, hi, width / 20)
    norm = math.sqrt(np.sum(np.abs(psi(u)) ** 2) * width / 20)
    return lambda x: psi(x) / norm


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def success_table(a: int, N: int) -> np.ndarray:
    """Return ok[c]: whether register value c in Z_q yields a factor."""
    q = shor_modulus(N)
    return np.array([post_process(c / q, a, N) is not None for c in range(q)])


def random_baseline(a: int, N: int) -> float:
    """Success probability of a uniformly random outcome under the same post-processing."""
    return float(success_table(a, N).mean())


def advantage_score(p: float, p_rand: float) -> float:
    """max(0, (p - p_rand) / (1 - p_rand)): 0 = no period information, 1 = always factors."""
    return max(0.0, (p - p_rand) / (1 - p_rand)) if p_rand < 1 else 0.0


@dataclass
class ShorRun:
    p_factor: float
    p_random: float
    score: float
    norm: float
    pruned: float
    entries: int
    b_keys: int
    order: int


def run_instance(
    a: int,
    N: int,
    m: int,
    psi_a: Callable,
    psi_b0: Callable,
    b_support: tuple[float, float],
    b_width: float,
    delta_c: float,
    cells_a,
    nd_a: int = 64,
    nd_c: int = 32,
    prune: float = 1e-14,
) -> ShorRun:
    """Run U_{a,N,m} from psi_a (x) B0 (x) squeezed vacuum (x) |0> and score it."""
    sim = LatticeShor(m, nd_a=nd_a, nd_c=nd_c, prune=prune)
    reach = int(math.ceil(6 * delta_c * 2**m)) + 1
    sim.set_product(psi_a, gaussian_function(delta_c), cells_a, range(-reach, reach + 1))
    sim.u_anm(a, N)
    q = shor_modulus(N)
    overlap = b_overlap_function(psi_b0, b_support, b_width)
    probs = sim.cell_probabilities(q, overlap)
    ok = success_table(a, N)
    total = probs.sum()
    p = float(probs[ok].sum() / total)
    p_rand = float(ok.mean())
    return ShorRun(
        p_factor=p,
        p_random=p_rand,
        score=advantage_score(p, p_rand),
        norm=float(total),
        pruned=sim.pruned,
        entries=len(sim.state),
        b_keys=len(sim.b_keys()),
        order=multiplicative_order(a, N),
    )
