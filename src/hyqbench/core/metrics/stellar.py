# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Stellar rank: how non-Gaussian a qumode's state is.

The stellar rank :math:`r^\star` of a pure state is the minimum number of
photon additions needed to build it from a Gaussian state, equivalently the
number of zeros of its stellar function. Gaussian states have rank 0 and the
Fock state :math:`\ket{n}` has rank :math:`n`, so the rank counts the
non-Gaussian resources a state actually contains.

Two facts shape everything in this module.

**Cat and GKP states have infinite stellar rank.** Two of this suite's
benchmarks prepare exactly those, so an exact rank is not a number we can
report. What is well defined is the :math:`\epsilon`-approximate rank of Hahn
*et al.*,

.. math::

    r^\star_\epsilon(\rho) := \inf_{\tau\,:\,F(\rho, \tau) \ge 1 - \epsilon}
        r^\star(\tau),

the smallest rank among states within fidelity :math:`1 - \epsilon` of
:math:`\rho`. Every number this module reports is that quantity, and it is
meaningless without the :math:`\epsilon` it was computed at.

**The measured rank depends on the Fock truncation.** At a cutoff too small to
hold the :math:`\epsilon`-optimal approximant, the estimate is an artifact of
the truncation and climbs as the cutoff grows; once the cutoff is large enough
it settles. That happens for infinite-rank states too — a cat state's
*exact* rank is unbounded, but its :math:`\epsilon`-approximate rank at a
fixed :math:`\epsilon` is finite and converges. What grows without bound for
such a state is the rank as :math:`\epsilon \to 0`, not at fixed
:math:`\epsilon`.

That makes the rank-versus-cutoff curve the honest diagnostic:
:class:`StellarRankScaling` reports it, and its ``saturated`` flag says
whether the number has converged in the cutoff or is still truncation-limited.
The suite uses that flag instead of a tail-weight truncation metric, since it
measures the thing one actually cares about.

The estimator here is the stellar fidelity of Chabaud *et al.*,

.. math::

    f^\star_n(\psi) = \max_{\hat{G}} \bra{\psi} \hat{G}^\dagger
        \mathbf{\Pi}_n \hat{G} \ket{\psi},

with :math:`\mathbf{\Pi}_n` projecting onto at most :math:`n` photons and
:math:`\hat{G}` ranging over Gaussian unitaries. The rank is then the smallest
:math:`n` whose stellar fidelity reaches :math:`1 - \epsilon`. Rotations are
left out of the optimization because :math:`e^{i\theta \hat{N}}` commutes with
:math:`\mathbf{\Pi}_n`, which leaves four real parameters: a displacement and
a squeezing.

References:
    Chabaud, Markham and Grosshans, *Stellar Representation of Non-Gaussian
    Quantum States*, PRL **124**, 063605 (2020), arXiv:1907.11009.

    Hahn, Ferrini, Ferraro and Chabaud, *Assessing non-Gaussian quantum state
    conversion with the stellar rank*, Quantum (2026), arXiv:2410.23721.
"""

from __future__ import annotations

from typing import Any

import hybridlane as hqml
import numpy as np
from scipy.optimize import minimize

from .base import Metric, MetricSpec, register_metric

DEFAULT_EPSILON = 0.01
r"""Default :math:`\epsilon` for the approximate rank: a 99% fidelity target."""

PURITY_WARN = 0.99
"""Below this reduced-state purity, the pure-state estimator is only indicative."""

TRIM_WEIGHT = 1e-10
"""Fock weight allowed to be discarded when trimming a state before optimizing."""

_GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))
_MAX_RANK = 32


def _gaussian(dim: int, params: np.ndarray) -> np.ndarray:
    r"""Return the Fock matrix of :math:`S(r,\theta) D(a,\phi)` truncated to ``dim``."""
    a, phi, r, theta = params
    d = np.asarray(hqml.Displacement.compute_fock_matrix((dim,), a, phi))
    s = np.asarray(hqml.Squeezing.compute_fock_matrix((dim,), r, theta))
    return s @ d


def _starts(n_starts: int) -> np.ndarray:
    r"""Return a deterministic spread of :math:`(a, \phi, r, \theta)` start points.

    Uses a golden-angle schedule rather than random restarts, so a reported
    rank is reproducible run to run.
    """
    k = np.arange(n_starts, dtype=float)
    span = max(n_starts - 1, 1)
    return np.stack(
        [
            2.0 * k / span,
            (k * _GOLDEN_ANGLE) % (2.0 * np.pi),
            0.8 * (k / span - 0.5),
            (0.5 * k * _GOLDEN_ANGLE) % np.pi,
        ],
        axis=1,
    )


def trim(psi: np.ndarray, weight: float = TRIM_WEIGHT) -> np.ndarray:
    """Drop empty Fock levels off the top of ``psi``, keeping it normalized.

    The Gaussian optimization builds two dense matrix exponentials per
    objective evaluation, so its cost is cubic in the working dimension. A
    state simulated at a cutoff of 256 but supported on 40 levels should be
    optimized at 40, not 256. Levels are only dropped while the discarded
    weight stays below ``weight``, and some headroom is kept above the support
    so a displacement has somewhere to move amplitude to.

    Args:
        psi: A normalized state vector in the Fock basis.
        weight: Total probability allowed to be discarded.

    Returns:
        The trimmed, renormalized state vector.
    """
    probs = np.abs(psi) ** 2
    tail = np.cumsum(probs[::-1])[::-1]
    keep = int(np.argmax(tail < weight)) if np.any(tail < weight) else psi.shape[0]
    keep = min(max(2 * keep, 8), psi.shape[0])
    trimmed = psi[:keep]
    norm = np.linalg.norm(trimmed)
    return trimmed / norm if norm > 0 else trimmed


def _principal_state(rho: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``rho``'s dominant eigenvector and its purity.

    The stellar fidelity formula is a pure-state one. For a mixed reduced
    state the dominant eigenvector is used and the purity reported alongside,
    so a caller can see how far from pure the estimate was taken.
    """
    evals, evecs = np.linalg.eigh(rho)
    psi = evecs[:, int(np.argmax(evals))]
    psi = psi / np.linalg.norm(psi)
    return trim(psi), float(np.real(np.trace(rho @ rho)))


def stellar_fidelity(
    psi: np.ndarray, n: int, *, n_starts: int = 6, warm_start: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    r"""Maximize the weight of ``psi`` below ``n`` photons over Gaussian unitaries.

    Args:
        psi: A normalized single-mode state vector in the Fock basis.
        n: The photon-number cut defining :math:`\mathbf{\Pi}_n`.
        n_starts: How many deterministic start points to optimize from.
        warm_start: An extra start point, typically the previous ``n``'s optimum.

    Returns:
        ``(f, params)``: the stellar fidelity :math:`f^\star_n` and the
        Gaussian parameters achieving it.
    """
    dim = psi.shape[0]

    def negative_weight(params: np.ndarray) -> float:
        transformed = _gaussian(dim, params) @ psi
        return -float(np.sum(np.abs(transformed[: n + 1]) ** 2))

    bounds = [(0.0, 6.0), (0.0, 2.0 * np.pi), (-2.0, 2.0), (0.0, np.pi)]
    candidates = list(_starts(n_starts))
    if warm_start is not None:
        candidates.insert(0, warm_start)

    best, best_params = -np.inf, candidates[0]
    for start in candidates:
        res = minimize(negative_weight, start, method="L-BFGS-B", bounds=bounds)
        if -res.fun > best:
            best, best_params = -float(res.fun), np.asarray(res.x)
    return min(best, 1.0), best_params


def stellar_rank(
    psi: np.ndarray,
    *,
    epsilon: float = DEFAULT_EPSILON,
    max_rank: int = _MAX_RANK,
    n_starts: int = 6,
) -> tuple[int, bool]:
    r"""Return the :math:`\epsilon`-approximate stellar rank of ``psi``.

    Walks :math:`n` upward and stops at the first stellar fidelity reaching
    :math:`1 - \epsilon`, so a low-rank state costs only a few optimizations.

    Args:
        psi: A normalized single-mode state vector in the Fock basis.
        epsilon: Fidelity slack; the rank is for a :math:`1-\epsilon` target.
        max_rank: Where to give up and report a lower bound.
        n_starts: Deterministic start points per optimization.

    Returns:
        ``(rank, converged)``. ``converged`` is False when the search hit
        ``max_rank`` without reaching the target, making the rank a lower bound.
    """
    target = 1.0 - epsilon
    cap = min(max_rank, psi.shape[0] - 1)
    params: np.ndarray | None = None
    for n in range(cap + 1):
        f, params = stellar_fidelity(psi, n, n_starts=n_starts, warm_start=params)
        if f >= target:
            return n, True
    return cap, False


def stellar_profile(psi: np.ndarray, n_max: int, *, n_starts: int = 6) -> np.ndarray:
    r"""Return :math:`f^\star_0 \ldots f^\star_{n_{max}}` for ``psi``.

    The profile is forced non-decreasing, which it is mathematically — a wider
    projector cannot do worse — but which independent local optimizations can
    otherwise violate by a hair.
    """
    cap = min(n_max, psi.shape[0] - 1)
    values, params = [], None
    for n in range(cap + 1):
        f, params = stellar_fidelity(psi, n, n_starts=n_starts, warm_start=params)
        values.append(f)
    return np.maximum.accumulate(np.asarray(values))


def _qumode_state(ctx: Any, wire: Any) -> tuple[np.ndarray, float]:
    """Return one qumode's dominant pure state and its purity."""
    return _principal_state(ctx.density_matrix(wire))


@register_metric
class StellarRank(Metric):
    r"""The :math:`\epsilon`-approximate stellar rank, maximized over qumodes.

    Reported as a single integer for plotting. Because cat and GKP states have
    infinite exact rank, read this together with
    :class:`StellarRankScaling`, which says whether the number saturated in
    the cutoff or is still climbing.
    """

    spec = MetricSpec(
        name="stellar_rank",
        needs=frozenset({"density_matrix"}),
        higher_is_better=True,
        description="Epsilon-approximate stellar rank (non-Gaussianity), max over qumodes.",
    )

    def __init__(
        self,
        epsilon: float = DEFAULT_EPSILON,
        max_rank: int = _MAX_RANK,
        n_starts: int = 6,
    ) -> None:
        """Set the fidelity slack, the rank ceiling and the optimizer restarts."""
        self.epsilon = epsilon
        self.max_rank = max_rank
        self.n_starts = n_starts

    def compute(self, ctx: Any) -> int:
        """Return the largest approximate stellar rank across the qumodes."""
        ranks = []
        for wire in ctx.qumode_wires:
            psi, _purity = _qumode_state(ctx, wire)
            rank, _converged = stellar_rank(
                psi,
                epsilon=self.epsilon,
                max_rank=self.max_rank,
                n_starts=self.n_starts,
            )
            ranks.append(rank)
        return max(ranks) if ranks else 0


@register_metric
class StellarFidelityProfile(Metric):
    r"""The stellar fidelities :math:`f^\star_n` up to ``n_max``, per qumode.

    The curve behind :class:`StellarRank`: where it crosses
    :math:`1 - \epsilon` *is* the rank. Useful for seeing how sharply a state
    sits at its rank, rather than only which integer it rounds to.
    """

    spec = MetricSpec(
        name="stellar_fidelity",
        needs=frozenset({"density_matrix"}),
        bounds=(0.0, 1.0),
        description="Stellar fidelity profile f*_n per qumode.",
    )

    def __init__(self, n_max: int = 8, n_starts: int = 6) -> None:
        """Set how far up the profile goes and the optimizer restarts."""
        self.n_max = n_max
        self.n_starts = n_starts

    def compute(self, ctx: Any) -> dict[str, Any]:
        """Return the profile and purity for each qumode."""
        out: dict[str, Any] = {}
        for wire in ctx.qumode_wires:
            psi, purity = _qumode_state(ctx, wire)
            profile = stellar_profile(psi, self.n_max, n_starts=self.n_starts)
            out[str(wire)] = {
                "profile": profile.tolist(),
                "purity": purity,
                "pure_enough": purity >= PURITY_WARN,
            }
        return out


@register_metric
class StellarRankScaling(Metric):
    r"""How the measured stellar rank grows with the Fock truncation.

    This is the module's truncation diagnostic, and it replaces a tail-weight
    metric. A rank measured at too tight a cutoff is an artifact of the
    truncation and rises as the cutoff grows; once there is room for the
    :math:`\epsilon`-optimal approximant it settles. So:

    - ``saturated`` True — the rank has converged in the cutoff, and the
      reported integer is a property of the state at this
      :math:`\epsilon`. This happens for cat and GKP states too, whose
      *exact* rank is infinite but whose approximate rank at fixed
      :math:`\epsilon` is finite.
    - ``saturated`` False — still truncation-limited. The rank is a lower
      bound here, and reports should not present it as the state's rank.

    A non-saturated rank is reported as a warning rather than a failed run: it
    undermines the rank, not the benchmark's score.
    """

    spec = MetricSpec(
        name="stellar_rank_scaling",
        needs=frozenset({"density_matrix"}),
        description="Stellar rank versus Fock cutoff, with a saturation verdict.",
    )

    def __init__(
        self,
        cutoffs: tuple[int, ...] | None = None,
        epsilon: float = DEFAULT_EPSILON,
        max_rank: int = _MAX_RANK,
        n_starts: int = 4,
    ) -> None:
        """Set the cutoff ladder, the fidelity slack and the optimizer restarts."""
        self.cutoffs = cutoffs
        self.epsilon = epsilon
        self.max_rank = max_rank
        self.n_starts = n_starts

    def _ladder(self, ctx: Any) -> tuple[int, ...]:
        """Return the cutoffs to sweep, defaulting to a halving ladder."""
        if self.cutoffs is not None:
            return tuple(sorted(self.cutoffs))
        top = int(ctx.cutoff)
        return tuple(c for c in (top // 4, top // 2, top) if c >= 8) or (top,)

    def compute(self, ctx: Any) -> dict[str, Any]:
        """Return the rank at each cutoff and whether it saturated."""
        from ..context import MetricContext

        ladder = self._ladder(ctx)
        ranks: list[int] = []
        for cutoff in ladder:
            sub = (
                ctx
                if cutoff == ctx.cutoff
                else MetricContext(ctx.benchmark, device=ctx.device, cutoff=cutoff)
            )
            per_wire = []
            for wire in sub.qumode_wires:
                psi, _purity = _qumode_state(sub, wire)
                rank, _converged = stellar_rank(
                    psi,
                    epsilon=self.epsilon,
                    max_rank=self.max_rank,
                    n_starts=self.n_starts,
                )
                per_wire.append(rank)
            ranks.append(max(per_wire) if per_wire else 0)

        saturated = len(ranks) >= 2 and ranks[-1] == ranks[-2]
        return {
            "cutoffs": list(ladder),
            "ranks": ranks,
            "saturated": saturated,
            "epsilon": self.epsilon,
        }
