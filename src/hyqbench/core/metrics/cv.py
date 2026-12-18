# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Continuous-variable metrics, computed from reduced qumode states.

These describe the bosonic part of a hybrid circuit's output: how much energy
it put in the modes, how pure the modes came out, and how non-classical they
are. Non-Gaussianity proper lives in :mod:`.stellar`.

Each metric averages over the circuit's qumodes, and gets each mode's reduced
state from :func:`hybridlane.density_matrix` rather than tracing out the
Fock-encoded registers by hand.

The Wigner-based metrics need QuTiP, which is the ``cv`` extra::

    pip install 'hyqbench[cv]'
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import Metric, MetricSpec, register_metric

WIGNER_G = np.sqrt(2.0)
r"""Phase-space convention, :math:`x = (a + a^\dagger) / g`, matching QuTiP's default."""

_DEFAULT_GRID_POINTS = 200
_MIN_EXTENT = 6.0


def _require_qutip() -> Any:
    """Import QuTiP, with an error naming the extra that provides it."""
    try:
        import qutip
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "The Wigner-based CV metrics need QuTiP. Install it with `pip install 'hyqbench[cv]'`."
        ) from exc
    return qutip


def _annihilation(dim: int) -> np.ndarray:
    """Return the annihilation operator truncated to ``dim`` Fock levels."""
    return np.diag(np.sqrt(np.arange(1, dim, dtype=float)), k=1)


def mean_photon_number(rho: np.ndarray) -> float:
    r"""Return :math:`\langle N \rangle = \mathrm{Tr}[\rho\, a^\dagger a]`."""
    n = np.arange(rho.shape[0], dtype=float)
    return float(np.real(np.sum(n * np.real(np.diag(rho)))))


def purity(rho: np.ndarray) -> float:
    r"""Return :math:`\mathrm{Tr}[\rho^2]`, which is 1 for a pure state."""
    return float(np.real(np.trace(rho @ rho)))


def grid_bounds(rho: np.ndarray, margin: float = 3.0) -> tuple[float, float]:
    """Estimate symmetric phase-space bounds covering the state's support.

    Uses the first two moments of :math:`x` and :math:`p` and extends by
    ``margin`` standard deviations, with a floor at the vacuum's width so a
    coherent state never gets a degenerate grid.

    Args:
        rho: A single-mode density matrix in the Fock basis.
        margin: How many standard deviations beyond the mean to include.

    Returns:
        The ``(low, high)`` bounds, symmetric about the origin.
    """
    a = _annihilation(rho.shape[0])
    ad = a.conj().T
    x = (a + ad) / WIGNER_G
    p = 1j * (ad - a) / WIGNER_G

    def ev(op: np.ndarray) -> float:
        return float(np.real(np.trace(rho @ op)))

    x_mean, p_mean = ev(x), ev(p)
    x_std = np.sqrt(max(ev(x @ x) - x_mean**2, 0.5))
    p_std = np.sqrt(max(ev(p @ p) - p_mean**2, 0.5))
    extent = max(abs(x_mean) + margin * x_std, abs(p_mean) + margin * p_std, _MIN_EXTENT)
    return -extent, extent


def wigner_grid(
    ctx: Any, wire: Any, points: int = _DEFAULT_GRID_POINTS
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute and cache one qumode's Wigner function on an adaptive grid.

    Args:
        ctx: The metric context.
        wire: Which qumode to compute for.
        points: Grid resolution per axis.

    Returns:
        ``(axis, W, cell_area)``, with ``W`` normalized so it integrates to 1.
    """
    key = f"wigner:{wire}:{points}"
    if key in ctx.cache:
        return ctx.cache[key]

    qutip = _require_qutip()
    rho = ctx.density_matrix(wire)
    low, high = grid_bounds(rho)
    axis = np.linspace(low, high, points)
    w = np.asarray(qutip.wigner(qutip.Qobj(rho), axis, axis, g=WIGNER_G, method="clenshaw"))

    cell = ((high - low) / (points - 1)) ** 2
    area = float(np.sum(w) * cell)
    if abs(area) > 1e-10:
        w = w / area
    out = (axis, w, cell)
    ctx.cache[key] = out
    return out


def _per_qumode(ctx: Any, fn: Any) -> float:
    """Average ``fn`` over every qumode, returning 0 when there are none."""
    wires = list(ctx.qumode_wires)
    if not wires:
        return 0.0
    return float(np.mean([fn(w) for w in wires]))


@register_metric
class MeanPhotonNumber(Metric):
    r"""Mean photon number :math:`\langle N \rangle`, averaged over qumodes."""

    spec = MetricSpec(
        name="mean_photon_number",
        needs=frozenset({"density_matrix"}),
        unit="photons",
        description="Mean photon number, averaged over qumodes.",
    )

    def compute(self, ctx: Any) -> float:
        """Return the qumode-averaged mean photon number."""
        return _per_qumode(ctx, lambda w: mean_photon_number(ctx.density_matrix(w)))


@register_metric
class QumodePurity(Metric):
    r"""Reduced-state purity :math:`\mathrm{Tr}[\rho^2]`, averaged over qumodes.

    Worth reading alongside any non-Gaussianity metric: a mode left strongly
    entangled with the qubit register comes out mixed, and the stellar
    quantities in :mod:`.stellar` are only sharp on near-pure states.
    """

    spec = MetricSpec(
        name="qumode_purity",
        needs=frozenset({"density_matrix"}),
        higher_is_better=True,
        bounds=(0.0, 1.0),
        description="Reduced qumode purity, averaged over qumodes.",
    )

    def compute(self, ctx: Any) -> float:
        """Return the qumode-averaged purity."""
        return _per_qumode(ctx, lambda w: purity(ctx.density_matrix(w)))


@register_metric
class TruncationCost(Metric):
    r"""Population in the highest Fock levels, averaged over qumodes.

    .. math::
        \mathcal{C}_\text{trunc} = \sum_{n = N - k}^{N - 1} \langle n | \rho | n \rangle

    for cutoff :math:`N` and tail width :math:`k` (``n_tail``), as defined in
    the HyQBench paper (arXiv:2603.04398, Eq. 1) and computed by v1's
    ``truncation_cost_all_modes``. A large value means the state presses
    against the truncation and a larger cutoff is needed. Unlike the other CV
    metrics, it depends on the cutoff by construction.
    """

    spec = MetricSpec(
        name="truncation_cost",
        needs=frozenset({"density_matrix"}),
        higher_is_better=False,
        bounds=(0.0, 1.0),
        description="Population in the top n_tail Fock levels, averaged over qumodes.",
    )

    def __init__(self, n_tail: int = 5) -> None:
        """Set how many of the highest Fock levels form the tail."""
        self.n_tail = n_tail

    def compute(self, ctx: Any) -> float:
        """Return the qumode-averaged tail population."""

        def one(wire: Any) -> float:
            populations = np.real(np.diag(ctx.density_matrix(wire)))
            return float(np.clip(np.sum(populations[-self.n_tail :]), 0.0, 1.0))

        return _per_qumode(ctx, one)


@register_metric
class WignerNegativity(Metric):
    r"""Wigner negativity :math:`\tfrac{1}{2}\left(\int |W| - 1\right)`.

    Zero for any state with a non-negative Wigner function, and positive
    exactly for those that cannot be sampled classically.
    """

    spec = MetricSpec(
        name="wigner_negativity",
        needs=frozenset({"density_matrix"}),
        bounds=(0.0, 1.0),
        description="Wigner negativity, averaged over qumodes.",
    )

    def __init__(self, points: int = _DEFAULT_GRID_POINTS) -> None:
        """Set the Wigner grid resolution per axis."""
        self.points = points

    def compute(self, ctx: Any) -> float:
        """Return the qumode-averaged Wigner negativity."""

        def one(wire: Any) -> float:
            _axis, w, cell = wigner_grid(ctx, wire, self.points)
            return max(0.5 * (float(np.sum(np.abs(w)) * cell) - 1.0), 0.0)

        return _per_qumode(ctx, one)


@register_metric
class WignerRange(Metric):
    r"""Wigner range :math:`\mathcal{R}(W_\rho) = \max W_\rho - \min W_\rho`.

    This is the quantity behind the cheapest stellar-rank witness of Wigner
    *et al.*: the optimal two-point witness value is
    :math:`\tfrac{\pi}{4}\mathcal{R}(W_\rho)`. It is reported on its own
    because it needs no optimization, so it is available even where the full
    rank estimate in :mod:`.stellar` is too expensive.
    """

    spec = MetricSpec(
        name="wigner_range",
        needs=frozenset({"density_matrix"}),
        higher_is_better=True,
        description="Range of the Wigner function, max W - min W.",
    )

    def __init__(self, points: int = _DEFAULT_GRID_POINTS) -> None:
        """Set the Wigner grid resolution per axis."""
        self.points = points

    def compute(self, ctx: Any) -> float:
        """Return the qumode-averaged Wigner range."""

        def one(wire: Any) -> float:
            _axis, w, _cell = wigner_grid(ctx, wire, self.points)
            return float(np.max(w) - np.min(w))

        return _per_qumode(ctx, one)


@register_metric
class AverageEnergy(Metric):
    r"""Total excitation energy across the qumode and qubit sectors.

    Ported from HyQBench, which weights each qumode by
    :math:`\omega_r \langle N \rangle` and each qubit by
    :math:`\omega_q \langle Z \rangle`.
    """

    spec = MetricSpec(
        name="average_energy",
        needs=frozenset({"density_matrix"}),
        unit="omega",
        description="Total qumode + qubit excitation energy.",
    )

    def __init__(self, omega_qumode: float = 1.0, omega_qubit: float = 1.0) -> None:
        """Set the per-sector energy scales."""
        self.omega_qumode = omega_qumode
        self.omega_qubit = omega_qubit

    def compute(self, ctx: Any) -> float:
        """Return the summed qumode and qubit energies."""
        energy = sum(
            self.omega_qumode * mean_photon_number(ctx.density_matrix(w)) for w in ctx.qumode_wires
        )
        z = np.array([[1.0, 0.0], [0.0, -1.0]])
        energy += sum(
            self.omega_qubit * float(np.real(np.trace(ctx.density_matrix(w) @ z)))
            for w in ctx.qubit_wires
        )
        return float(energy)


@register_metric
class CutoffStability(Metric):
    r"""Whether the state's energy is stable against doubling the Fock cutoff.

    This is the suite's truncation guard for benchmarks with no closed form to
    check against. A state that fits comfortably inside its truncation gives
    the same :math:`\langle N \rangle` at twice the cutoff; one pressing
    against the ceiling does not, because the missing amplitude has nowhere to
    go. :math:`\langle N \rangle` is used because it is the moment most
    sensitive to a truncated tail.

    A benchmark that *does* publish a closed form — the cat state's
    :math:`\langle N \rangle = \alpha^2`, say — is already guarded by the
    runner's comparison against :meth:`~hyqbench.core.benchmark.Benchmark.ideal`
    and does not need this. The cost is one extra simulation at double the
    cutoff.
    """

    spec = MetricSpec(
        name="cutoff_stability",
        needs=frozenset({"density_matrix"}),
        description="Whether <N> survives doubling the Fock cutoff.",
    )

    def __init__(self, tolerance: float = 0.01) -> None:
        """Set the relative change in energy that counts as unstable."""
        self.tolerance = tolerance

    def compute(self, ctx: Any) -> dict[str, Any]:
        """Return the energy at this cutoff and at double it, with a verdict."""
        from ..context import MetricContext

        here = _per_qumode(ctx, lambda w: mean_photon_number(ctx.density_matrix(w)))
        doubled_ctx = MetricContext(ctx.benchmark, device=ctx.device, cutoff=2 * int(ctx.cutoff))
        there = _per_qumode(
            doubled_ctx, lambda w: mean_photon_number(doubled_ctx.density_matrix(w))
        )

        change = abs(there - here) / max(abs(there), 1e-12)
        return {
            "cutoff": int(ctx.cutoff),
            "doubled_cutoff": 2 * int(ctx.cutoff),
            "mean_photon_number": here,
            "doubled_mean_photon_number": there,
            "relative_change": change,
            "stable": change <= self.tolerance,
        }
