# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""CV-QAOA: continuous optimization of a polynomial on a single qumode.

Ported from HyQBench v1's ``custom_gates/bosonic_qaoa.py`` (Bosonic Qiskit +
QuTiP), where the cost and mixer were dense matrix exponentials appended as
``UnitaryGate``\ s. Here both are synthesized exactly from native hybridlane
gates, and the problem is generalized from v1's ``(x - a)**n`` to an arbitrary
polynomial of degree at most four. Degrees up to three use only hybridlane's
own gates; the quartic term uses :class:`~hyqbench.templates.QuarticPhase`,
defined by its Fock matrix exactly as hybridlane defines ``CubicPhase``.

The variable being optimized is the **position quadrature** :math:`\hat{x}` of
a single qumode, so a successful run is one whose final state sits at the
polynomial's minimizer :math:`x^*`. For the default problem, HyQBench's
:math:`(x - 3)^2`, that means :math:`\langle \hat{x} \rangle \to 3`.

The algorithm
-------------
A particle rolling into a potential well, Trotterized. Starting from a squeezed
vacuum, alternate ``p`` times::

    U_C(eta)   = exp(-i eta f(x))      potential -- the function being minimized
    U_M(gamma) = exp(-i gamma p^2 / 2) kinetic   -- generates translation in x

and optimize the ``2p`` angles classically. Position plays the role QAOA's
bitstring plays on qubits.

How the gate count scales with the polynomial's degree
------------------------------------------------------
**Every power of** :math:`\hat{x}` **commutes with every other**, so the cost
unitary factorizes *exactly* -- there is no Trotter error inside a cost layer at
any degree::

    exp(-i eta f(x)) = prod_k exp(-i eta a_k x^k)

and each factor is **one native gate** (see :func:`cost_gates`). A degree-``d``
polynomial therefore costs ``O(d)`` gates -- one per non-zero coefficient, with
:math:`x^2` costing two -- not ``O(1)``: a dense cubic needs one more gate than
a dense quadratic, which :func:`gate_count` reports and the tests pin.

A qubit-only machine scales far worse. Discretizing ``x`` onto ``n_q`` qubits
turns :math:`x^d` into every product of up to ``d`` bit variables, i.e.
``O(n_q^d)`` Pauli terms. So the real separation is **``O(d)`` versus
``O(n_q^d)``** -- linear against exponential in the degree. That is why a
quadratic alone understates the advantage and the cubic case is worth running.

Well-posedness
--------------
A polynomial is bounded below only if its degree is even with a positive
leading coefficient. A cubic is **not**, so minimizing ``<f(x)>`` for one is
ill-posed: the optimizer discovers it can score arbitrarily well by pushing
amplitude to large negative ``x``, and the only thing stopping it is the Fock
truncation -- which makes the answer cutoff-dependent rather than physical.

Two objectives are therefore provided, and :func:`run_cv_qaoa` reports both:

``"energy"``
    :math:`\langle f(\hat{x})\rangle`. The honest algorithmic objective, and
    the default -- but it *requires* a bounded-below ``f``, which is checked.

``"localization"``
    :math:`\langle(\hat{x} - x^*)^2\rangle` for the target minimizer
    :math:`x^*`. Bounded below by 0 for any polynomial, so it is well-posed for
    the confined-cubic case. This is what HyQBench measured (its
    ``(<x> - a)**n``), except that using the variance form rather than the mean
    also rewards *localizing*: a state with the right mean and enormous spread
    scores badly here and perfectly there.

Where the numbers come from
---------------------------
The angles are *found* on a fast split-operator surrogate (JAX, exact within the
truncation), but the benchmark is *scored* on the device it is run on: the
runner measures :math:`\langle\hat x^k\rangle` for each power the polynomial
uses, plus the Fock population near the cutoff, and :meth:`CVQAOA.derived`
assembles :math:`\langle f\rangle` and :math:`\mathrm{Var}(\hat x)` from
those. So ``run(device="bosonicqiskit.hybrid")`` scores that simulator, not the
surrogate. A run whose leakage exceeds :attr:`CVQAOA.leakage_tolerance` is
marked invalid, since the truncation is then shaping the answer.
"""

from __future__ import annotations

from functools import cached_property

import hybridlane as hqml
import numpy as np
import pennylane as qml
from scipy.linalg import sqrtm

from ..core import Benchmark, Family, register
from ..core.scoring import clamp01
from ..templates import QuarticPhase
from .gkp_state import hermite_functions

#: Highest polynomial power with a gate that hybridlane itself ships. Degree 4
#: has none (`Kerr` is n^2, not x^4) -- see :data:`MAX_POWER`.
MAX_NATIVE_POWER = 3

#: Highest polynomial power the benchmark accepts. The x^4 term uses
#: hyqbench's own `QuarticPhase`, a Fock-matrix gate like `CubicPhase`.
MAX_POWER = 4


# ---------------------------------------------------------------------------
# Classical analysis of the polynomial
# ---------------------------------------------------------------------------


def poly_eval(coeffs, x):
    """Evaluate ``sum_k coeffs[k] * x**k`` (ascending order, unlike np.polyval)."""
    x = np.asarray(x, dtype=float)
    return sum(float(c) * x**k for k, c in enumerate(coeffs))


def is_bounded_below(coeffs) -> bool:
    """True if ``f`` has a global minimum, i.e. even degree with ``a_deg > 0``."""
    c = np.trim_zeros(np.asarray(coeffs, dtype=float), "b")
    if c.size <= 1:
        return True  # constant
    return bool((c.size - 1) % 2 == 0 and c[-1] > 0)


def poly_minimum(coeffs, domain=(-6.0, 6.0)):
    """Locate the minimizer of ``f`` on ``domain``, and say whether it is global.

    Returns ``(x_star, f_star, global_)``. Stationary points come from the roots
    of ``f'``; the domain endpoints are included so that an unbounded ``f``
    still yields the *local* well that the confined-cubic benchmark targets,
    rather than silently returning nothing.
    """
    c = np.asarray(coeffs, dtype=float)
    bounded = is_bounded_below(c)
    deriv = np.array([k * c[k] for k in range(1, c.size)])
    second = np.array([k * (k - 1) * c[k] for k in range(2, c.size)])

    minima = []
    if deriv.size and np.any(deriv):
        for r in np.roots(deriv[::-1]):  # np.roots wants descending order
            if abs(r.imag) > 1e-9 or not (domain[0] <= r.real <= domain[1]):
                continue
            curvature = poly_eval(second, float(r.real)) if second.size else 0.0
            if curvature > 0:  # a well, not a barrier or inflection
                minima.append(float(r.real))

    if minima:
        # For an unbounded f the domain-wide argmin is the runaway direction,
        # not the feature being optimized -- targeting it would make the
        # benchmark measure the Fock cutoff. Take the deepest *local well*
        # instead, which is what the confined-cubic problem actually poses.
        values = [poly_eval(c, xc) for xc in minima]
        best = int(np.argmin(values))
        return minima[best], values[best], bounded

    # No interior well: fall back to the better endpoint.
    ends = [float(domain[0]), float(domain[1])]
    values = [poly_eval(c, xc) for xc in ends]
    best = int(np.argmin(values))
    return ends[best], values[best], bounded


def describe(coeffs, domain=(-6.0, 6.0)) -> dict:
    """Summary of the optimization problem this polynomial poses."""
    x_star, f_star, global_ = poly_minimum(coeffs, domain)
    c = np.trim_zeros(np.asarray(coeffs, dtype=float), "b")
    return {
        "coeffs": np.asarray(coeffs, dtype=float),
        "degree": max(c.size - 1, 0),
        "x_star": x_star,
        "f_star": f_star,
        "bounded_below": global_,
        "minimum_is_global": global_,
        "domain": tuple(float(d) for d in domain),
    }


# ---------------------------------------------------------------------------
# Gate synthesis
# ---------------------------------------------------------------------------


def _sympl_rotation(theta):
    return np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])


def shear_to_native(m12, m21):
    r"""Decompose a symplectic shear into ``Squeezing(r, theta)`` then ``Rotation(phi)``.

    Handles both shears the algorithm needs, in hybridlane's conventions
    (:math:`\hat{x} = (a + a^\dagger)/\sqrt{2}`, :math:`R(\theta) =
    e^{-i\theta\hat{n}}`, and ``Squeezing(r, theta)`` already the symmetric
    form :math:`R^T(\theta) s(r) R(\theta)`):

    - cost  :math:`e^{-i\eta \hat{x}^2}`   -> ``m12 = 0,     m21 = -2 eta``
    - mixer :math:`e^{-i\gamma \hat{p}^2/2}` -> ``m12 = gamma, m21 = 0``

    Polar decomposition ``M = P R`` gives the symmetric factor ``P`` (the
    squeezer) and a residual rotation, which is exact rather than approximate:
    every 2x2 symplectic matrix factors this way. Verified against direct matrix
    exponentials to overlap 1.0 in ``test_cv_qaoa.py``.

    In closed form for the cost shear, ``r = arcsinh(eta)`` and
    ``phi = arctan(eta)``; the numerical route is used because it covers the
    mixer with the same code path.
    """
    m = np.array([[1.0, float(m12)], [float(m21), 1.0]])
    p_sym = np.real(sqrtm(m @ m.T))
    rot = np.linalg.solve(p_sym, m)
    evals, evecs = np.linalg.eigh(p_sym)  # ascending: evals[0] = e^-r
    r = float(-np.log(evals[0]))
    v = evecs[:, 0]
    theta = float(np.arctan2(v[1], v[0]))
    phi = float(np.arctan2(rot[0, 1], rot[0, 0]))
    return r, theta, phi


def cost_gates(coeffs, eta, wire):
    r"""Emit native gates for ``exp(-i eta f(x))``, exactly.

    Every power of ``x`` commutes with every other, so the product over terms
    carries **no Trotter error** regardless of degree -- unlike the qubit-side
    circuit, and unlike the JCH benchmark's Hamiltonian. Term by term:

    ==========  ==========================================  ==============
    power       unitary                                     native gate
    ==========  ==========================================  ==============
    ``x^0``     global phase                                (skipped)
    ``x^1``     :math:`e^{-i\eta a_1 \hat{x}}`             ``Displacement``
    ``x^2``     :math:`e^{-i\eta a_2 \hat{x}^2}`           ``Squeezing`` + ``Rotation``
    ``x^3``     :math:`e^{-i\eta a_3 \hat{x}^3}`           ``CubicPhase``
    ``x^4``     :math:`e^{-i\eta a_4 \hat{x}^4}`           ``QuarticPhase``
    ==========  ==========================================  ==============
    """
    c = np.asarray(coeffs, dtype=float)
    if c.size - 1 > MAX_POWER:
        raise ValueError(
            f"degree {c.size - 1} exceeds the largest supported power ({MAX_POWER}); "
            "x^5 and beyond have no gate here"
        )

    for k, a_k in enumerate(c):
        if k == 0 or a_k == 0.0:
            continue  # a_0 is a global phase; zero coefficients emit nothing
        if k == 1:
            # exp(i lam x) = D(i lam / sqrt(2)); here lam = -eta * a_1.
            hqml.Displacement(-1j * eta * a_k / np.sqrt(2), 0.0, wires=wire)
        elif k == 2:
            # Polar decomposition gives M = P R, i.e. the unitary S . R, so the
            # rotation is applied *first* -- circuit order is the reverse of
            # operator order.
            r, theta, phi = shear_to_native(0.0, -2.0 * eta * a_k)
            hqml.Rotation(phi, wires=wire)
            hqml.Squeezing(r, theta, wires=wire)
        elif k == 3:
            hqml.CubicPhase(eta * a_k, wires=wire)
        elif k == 4:
            QuarticPhase(eta * a_k, wires=wire)


def mixer_gates(gamma, wire):
    """Emit native gates for the kinetic mixer ``exp(-i gamma p^2 / 2)``.

    Rotation first, then squeezing: see the note in :func:`cost_gates`.
    """
    r, theta, phi = shear_to_native(float(gamma), 0.0)
    hqml.Rotation(phi, wires=wire)
    hqml.Squeezing(r, theta, wires=wire)


def cv_qaoa_layers(coeffs, etas, gammas, wire):
    """Apply the alternating cost/mixer layers (state preparation excluded)."""
    for eta, gamma in zip(etas, gammas, strict=True):
        cost_gates(coeffs, eta, wire)
        mixer_gates(gamma, wire)


def gate_count(coeffs, depth) -> dict:
    """Native gates for a ``depth``-layer circuit, without building it.

    One gate per non-zero coefficient (two for :math:`x^2`, which needs a
    rotation as well as a squeezer), so a degree-``d`` polynomial costs ``O(d)``
    gates per cost layer. The comparison's headline is that this is *linear* in
    the degree where the qubit-side Pauli-term count is *exponential*.
    """
    c = np.asarray(coeffs, dtype=float)
    per_cost = sum(2 if k == 2 else 1 for k, a_k in enumerate(c) if k >= 1 and a_k != 0.0)
    return {
        "n_qumodes": 1,
        "n_qubits": 0,
        "cost_gates_per_layer": per_cost,
        "mixer_gates_per_layer": 2,
        "gates_per_layer": per_cost + 2,
        "n_gates": depth * (per_cost + 2) + 1,  # +1 for the initial squeezing
        "n_parameters": 2 * depth,
    }


# ---------------------------------------------------------------------------
# Circuit and measurement
# ---------------------------------------------------------------------------

WIRE = "m0"


def make_qnode(cutoff, coeffs, wire=WIRE):
    """QNode returning the position moments the objectives are built from.

    Returns ``<x>``, ``<x^2>`` and ``<f(x)>`` from one execution. All three come
    from the same state, so the two objectives in :func:`objective_value` are
    always evaluated on identical physics rather than on separate runs.
    """
    dev = qml.device("default.hybrid", fock_level=cutoff)
    c = np.asarray(coeffs, dtype=float)

    @qml.qnode(dev)
    def circuit(squeeze, etas, gammas):
        hqml.Squeezing(-squeeze, 0.0, wires=wire)
        cv_qaoa_layers(c, etas, gammas, wire)
        return hqml.state()

    return circuit


def position_operators(cutoff):
    """``x`` and ``x^2`` as dense Fock matrices, in hybridlane's convention."""
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    x = (a + a.conj().T) / np.sqrt(2)
    return x, x @ x


def polynomial_operator(coeffs, cutoff):
    """``f(x)`` as a dense Fock matrix.

    Built by repeated matrix multiplication rather than by diagonalizing, which
    keeps it exact at any degree. Hoisted out of the optimizer loop by
    :func:`moment_operators`, since rebuilding a cutoff-squared matrix on every
    loss evaluation dominates the runtime of a multistart sweep.
    """
    x, _ = position_operators(cutoff)
    fx = np.zeros_like(x)
    power = np.eye(cutoff, dtype=float)
    for a_k in np.asarray(coeffs, dtype=float):
        fx = fx + a_k * power
        power = power @ x
    return fx


def moment_operators(coeffs, cutoff):
    """``(x, x^2, f(x))`` -- precompute once, reuse across optimizer steps."""
    x, x2 = position_operators(cutoff)
    return x, x2, polynomial_operator(coeffs, cutoff)


def leakage_window(cutoff: int) -> int:
    """Number of top Fock levels whose population counts as leakage."""
    return max(2, cutoff // 8)


def state_moments(state, coeffs, cutoff, ops=None):
    """``<x>``, ``Var(x)`` and ``<f(x)>`` for a Fock-basis statevector."""
    x, x2, fx = ops if ops is not None else moment_operators(coeffs, cutoff)
    psi = np.asarray(state).ravel()
    psi = psi / np.linalg.norm(psi)
    mean_x = float(np.real(np.vdot(psi, x @ psi)))
    mean_x2 = float(np.real(np.vdot(psi, x2 @ psi)))
    return {
        "mean_x": mean_x,
        "var_x": mean_x2 - mean_x**2,
        "energy": float(np.real(np.vdot(psi, fx @ psi))),
        # Amplitude in the top of the Fock ladder: if this is not tiny the
        # truncation is shaping the answer and the run must be repeated higher.
        "leakage": float(np.sum(np.abs(psi[-leakage_window(cutoff) :]) ** 2)),
    }


def objective_value(moments, x_star, objective):
    """Scalar the classical optimizer minimizes.

    ``"localization"`` is ``<(x - x*)^2> = Var(x) + (<x> - x*)^2``, which is
    bounded below by 0 for any polynomial and rewards a *narrow* state at the
    target -- not merely the right mean, which is all HyQBench's
    ``(<x> - a)**n`` constrained.
    """
    if objective == "energy":
        return moments["energy"]
    if objective == "localization":
        return moments["var_x"] + (moments["mean_x"] - x_star) ** 2
    if objective == "mean_distance":
        # HyQBench's choice, in squared form. Constrains only the mean, so a
        # broad state can score perfectly -- but that is also its advantage:
        # estimating a mean is shot-limited, not energy-limited, so it sidesteps
        # the O(1/eps^2) photon cost that localizing a qumode incurs.
        return (moments["mean_x"] - x_star) ** 2
    raise ValueError(f"unknown objective {objective!r}")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

#: HyQBench's reference settings, generalized. Its `(x - 3)^2` is this
#: polynomial's `[9, -6, 1]`.
HYQBENCH_QUADRATIC = (9.0, -6.0, 1.0)


def confined_cubic(x0=2.0, c2=1.0, c3=0.08):
    """Expand ``c2 (x - x0)^2 + c3 (x - x0)^3`` into ascending coefficients.

    A genuine asymmetric well at ``x0``, and the smallest polynomial that needs
    a `CubicPhase`. It is *not* bounded below -- no odd-degree polynomial is --
    so it runs with the "localization" objective.

    The barrier (the local maximum, beyond which ``f`` runs away to minus
    infinity) sits at ``x0 - 2 c2 / (3 c3)``. **The default ``c3`` places it at
    ``x = -6.3``, just outside the default domain**, and that placement is
    load-bearing rather than cosmetic: with the original ``c3 = 0.15`` the
    barrier lands at ``x = -2.4``, the initial squeezed vacuum (whose position
    variance is ``e^2 / 2 ~ 3.7``) straddles it, and population leaking into
    the runaway drags the state away from the well -- measured localization
    4.49 instead of 0.11, with no depth fixing it. Weakening the cubic term
    moves the runaway out of reach of any state prepared in the region of
    interest while keeping the anharmonicity that makes this a distinct
    problem from the quadratic.
    """
    return (
        c2 * x0**2 - c3 * x0**3,
        -2 * c2 * x0 + 3 * c3 * x0**2,
        c2 - 3 * c3 * x0,
        c3,
    )


#: The stage-2 problem: a cubic well requiring exactly one `CubicPhase`.
CONFINED_CUBIC = confined_cubic()


def golden_angle_init(depth, scale=0.5):
    """Deterministic spread-out angles, as used elsewhere in this repo.

    Zero is a fixed point of the QAOA gradient (a zero-angle cost layer is the
    identity), so the schedule must not start there; the golden angle spreads
    `2p` values without the clustering a linear ramp produces.
    """
    golden = np.pi * (3.0 - np.sqrt(5.0))
    return scale * np.cos(golden * np.arange(2 * depth))


def curvature_scale(coeffs, x_star=None) -> float:
    r"""Local curvature :math:`\kappa = |f''(x^*)| / 2` of ``f`` at its minimizer.

    For :math:`f = c (x - x^*)^2` this is exactly ``c``, and it is the local
    quadratic coefficient of any polynomial expanded about the well -- so the
    confined cubic's :math:`c_2 (x - x_0)^2 + c_3 (x - x_0)^3` also gives
    :math:`c_2`. Falls back to 1 when the curvature vanishes (a flat or linear
    ``f``), where there is no scale to remove.
    """
    c = np.asarray(coeffs, dtype=float)
    target = poly_minimum(c)[0] if x_star is None else float(x_star)
    second = np.array([k * (k - 1) * c[k] for k in range(2, c.size)])
    kappa = abs(float(poly_eval(second, target))) / 2.0 if second.size else 0.0
    return kappa if kappa > 1e-12 else 1.0


def curvature_scaled_init(depth, coeffs, x_star=None, scale=0.5):
    r"""Golden-angle start with the cost angles divided by the curvature.

    Why the curvature, and only on the cost angles
    ----------------------------------------------
    The cost layer :math:`e^{-i\eta f(\hat x)}` depends on ``eta`` and ``f``
    only through the product :math:`\eta f`: its quadratic term is the shear
    ``Squeezing(arcsinh(eta a_2))`` and its linear term the displacement
    :math:`\eta a_1/\sqrt2`. For :math:`f = c (x - x^*)^2` dividing every
    initial ``eta`` by ``c`` therefore makes the *initial circuit identical*,
    gate for gate, to the unit-curvature one -- which is known to start well.
    Without it a stiff well is entered with ``c``-times stronger shears: at
    ``c = 4`` the golden start's first cost layer squeezes by
    ``arcsinh(2) = 1.44`` (12.5 dB), the optimizer settles where the 256-level
    truncation misrepresents the gates, and the doubled-cutoff replay
    invalidates the run (position error 0.58).

    :math:`\kappa = |f''(x^*)|/2` (:func:`curvature_scale`) is used rather than
    :math:`\max_k |a_k|` because it is translation invariant: the ascending
    coefficients of :math:`(x - \pi)^2` are dominated by :math:`a_0 = \pi^2`,
    so a coefficient-norm scale would make the start depend on *where* the
    minimum is -- breaking the precision study's point that the circuit is the
    same for every decimal of ``x*`` -- while the curvature does not.

    The mixer angles are left alone. The kinetic term carries no factor of
    ``c``, and rescaling both by :math:`c^{-1/2}` (the harmonic time scale
    :math:`1/\omega`) or only ``eta`` by :math:`c^{-1/2}` were measured to be
    worse for the ``mean_distance`` objective (invalid at ``c = 4``).

    For unit curvature, including HyQBench's default :math:`(x - 3)^2`, this
    returns :func:`golden_angle_init` unchanged.
    """
    start = np.array(golden_angle_init(depth, scale), dtype=float)
    start[:depth] = start[:depth] / curvature_scale(coeffs, x_star)
    return start


#: Initializations accepted by :func:`optimize`.
INITS = ("curvature", "golden")


def _split_operator_parts(coeffs, cutoff, squeeze):
    """Eigendata and initial state shared by the numpy and JAX simulators."""
    from scipy.linalg import expm

    c = np.asarray(coeffs, dtype=float)
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    ad = a.conj().T
    x = (a + ad) / np.sqrt(2)
    p = (a - ad) / (1j * np.sqrt(2))

    lam_x, vec_x = np.linalg.eigh(x)
    lam_p, vec_p = np.linalg.eigh(p)
    f_of_x = sum(float(coef) * lam_x**k for k, coef in enumerate(c))

    vacuum = np.zeros(cutoff, dtype=complex)
    vacuum[0] = 1.0
    zeta = -float(squeeze)
    psi0 = expm(0.5 * (zeta * (a @ a) - zeta * (ad @ ad))) @ vacuum
    return vec_x, f_of_x, vec_p, 0.5 * lam_p**2, psi0


def split_operator_simulator(coeffs, cutoff, squeeze=1.0):
    """Return ``(etas, gammas) -> statevector``, exact within the truncation.

    The QNode path rebuilds every gate matrix on every call, which scales worse
    than ``O(N^2)`` in the Fock cutoff -- a single depth-5 run at cutoff 256
    took over ten minutes, and the cutoff is precisely the axis this study needs
    to push (CV's position variance is truncation-limited at ``~4 / N``).

    The structure of CV-QAOA makes that avoidable. *Every* cost-layer gate is a
    function of ``x`` alone, so they share ``x``'s eigenbasis; the mixer is a
    function of ``p`` alone. Diagonalizing each once turns every layer into two
    basis changes and a diagonal phase -- ``O(N^2)`` per layer, no matrix
    exponentials in the loop.

    This is the split-operator method, i.e. the same structure the DV side uses
    (QFT between position and momentum). That is a feature: neither side is
    handicapped by its simulator, so a runtime or accuracy difference reflects
    the encoding rather than the code.

    Validated against the hybridlane gate path by
    `test_split_operator_matches_qnode`.
    """
    vec_x, f_of_x, vec_p, kinetic, psi0 = _split_operator_parts(coeffs, cutoff, squeeze)

    def simulate(etas, gammas):
        psi = psi0.copy()
        for eta, gamma in zip(etas, gammas, strict=True):
            psi = vec_x @ (np.exp(-1j * float(eta) * f_of_x) * (vec_x.conj().T @ psi))
            psi = vec_p @ (np.exp(-1j * float(gamma) * kinetic) * (vec_p.conj().T @ psi))
        return psi

    return simulate


def jax_objective(coeffs, cutoff, depth, squeeze=1.0, objective="localization", x_star=0.0):
    """JIT-compiled loss and its analytic gradient, for the multistart sweeps.

    Two speedups over the numpy path, and the second is the larger one:

    - ``jax.jit`` fuses the per-layer basis changes.
    - **Analytic gradients via backprop.** BFGS with finite differences needs
      ``2p + 1`` circuit evaluations per gradient step; backprop needs one
      forward and one backward pass regardless of depth. At depth 8 that alone
      is most of an order of magnitude.

    Returns ``value_and_grad(params)`` where ``params`` is the concatenated
    ``[etas, gammas]``, matching what `scipy.optimize.minimize` wants for
    ``jac=True``.
    """
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "CV-QAOA optimizes its angles with JAX, which is an optional "
            "dependency: pip install 'hyqbench[jax]'"
        ) from exc

    jax.config.update("jax_enable_x64", True)

    vec_x, f_of_x, vec_p, kinetic, psi0 = _split_operator_parts(coeffs, cutoff, squeeze)
    vec_x = jnp.asarray(vec_x)
    vec_xh = jnp.asarray(vec_x.conj().T)
    vec_p = jnp.asarray(vec_p)
    vec_ph = jnp.asarray(vec_p.conj().T)
    f_of_x = jnp.asarray(f_of_x)
    kinetic = jnp.asarray(kinetic)
    psi0 = jnp.asarray(psi0)

    # x^2 is precomputed rather than written as `x_mat @ x_mat` inside the
    # jitted loss: XLA constant-folds that product at trace time, which costs
    # 45 s of compilation at cutoff 2048 for a matrix that never changes.
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    x_np = (a + a.conj().T) / np.sqrt(2)
    x_mat = jnp.asarray(x_np)
    x2_mat = jnp.asarray(x_np @ x_np)
    fx_mat = jnp.asarray(polynomial_operator(coeffs, cutoff))

    def evolve(params):
        etas, gammas = params[:depth], params[depth:]
        psi = psi0
        for layer in range(depth):
            psi = vec_x @ (jnp.exp(-1j * etas[layer] * f_of_x) * (vec_xh @ psi))
            psi = vec_p @ (jnp.exp(-1j * gammas[layer] * kinetic) * (vec_ph @ psi))
        return psi

    def loss(params):
        psi = evolve(params)
        psi = psi / jnp.linalg.norm(psi)
        mean_x = jnp.real(jnp.vdot(psi, x_mat @ psi))
        mean_x2 = jnp.real(jnp.vdot(psi, x2_mat @ psi))
        if objective == "energy":
            return jnp.real(jnp.vdot(psi, fx_mat @ psi))
        if objective == "localization":
            return (mean_x2 - mean_x**2) + (mean_x - x_star) ** 2
        if objective == "mean_distance":
            return (mean_x - x_star) ** 2
        raise ValueError(f"unknown objective {objective!r}")

    return jax.jit(jax.value_and_grad(loss)), jax.jit(evolve)


def position_distribution(psi, cutoff):
    """``(x_points, probabilities)`` for a Fock-basis statevector.

    The eigenvectors of the truncated ``x`` operator are the position
    "eigenstates" the truncation can represent, and their eigenvalues are the
    Gauss-Hermite quadrature points -- so ``|<x_j|psi>|^2`` is the position
    distribution, directly comparable to the DV side's grid probabilities.
    """
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    x = (a + a.conj().T) / np.sqrt(2)
    lam, vec = np.linalg.eigh(x)
    amps = vec.conj().T @ np.asarray(psi).ravel()
    probs = np.abs(amps) ** 2
    return lam, probs / probs.sum()


def position_density(psi, x):
    r"""Return :math:`|\psi(x)|^2` on the points ``x`` for a Fock-basis statevector.

    :math:`\psi(x) = \sum_n c_n h_n(x)` with the real oscillator eigenfunctions
    :math:`h_n`, so this is exact for the truncated state at any resolution,
    unlike :func:`position_distribution`, which lives on the Gauss-Hermite points.
    """
    c = np.asarray(psi).ravel()
    return np.abs(c @ hermite_functions(np.asarray(x, dtype=float), c.size)) ** 2


DEFAULT_TOLERANCE = 0.25
r"""Half-width :math:`\delta` of the window :func:`success_probability` integrates over."""


def window_projector(x_star: float, delta: float, cutoff: int) -> np.ndarray:
    r"""Return the Fock-basis projector onto the window :math:`|x - x^*| < \delta`.

    :math:`\Pi = \int_{x^*-\delta}^{x^*+\delta} |x\rangle\langle x|\,dx`, so
    :math:`\Pi_{mn} = \int h_m(x) h_n(x)\,dx` over the window, by Gauss-Legendre
    quadrature with enough nodes to resolve :math:`h_n` up to the cutoff.
    """
    nodes = int(max(200, 40 * 2 * delta * np.sqrt(2 * cutoff)))
    t, w = np.polynomial.legendre.leggauss(nodes)
    x = x_star + delta * t
    h = hermite_functions(x, cutoff)
    return (h * (delta * w)) @ h.T


def success_probability(psi, x_star: float, delta: float = DEFAULT_TOLERANCE) -> float:
    r"""Return :math:`P(|x - x^*| < \delta)` for a position readout of ``psi``.

    A continuous readout (homodyne) never returns :math:`x^*` exactly, so success
    has to mean "within the precision asked for". By Chebyshev's inequality
    :math:`1 - P \le \langle(x - x^*)^2\rangle / \delta^2`, so the localization
    the optimizer drives down also guarantees this probability.
    """
    c = np.asarray(psi).ravel()
    proj = window_projector(float(x_star), float(delta), c.size)
    return clamp01(float(np.real(np.vdot(c, proj @ c))))


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


def initial_moments(coeffs, cutoff: int, squeeze: float) -> dict:
    """Return the moments of the state the algorithm starts from.

    The squeezed vacuum before any layer is applied, which is the baseline the
    score measures progress from: a run that closes none of the gap between it
    and the true minimum has achieved nothing.
    """
    *_rest, psi0 = _split_operator_parts(coeffs, cutoff, squeeze)
    return state_moments(psi0, coeffs, cutoff)


def optimize(
    coeffs=HYQBENCH_QUADRATIC,
    depth: int = 5,
    *,
    cutoff: int = 64,
    squeeze: float = 1.0,
    objective: str = "energy",
    x_star: float | None = None,
    maxiter: int = 500,
    init="curvature",
    gtol: float = 1e-5,
    ftol: float = 2.220446049250313e-09,
) -> dict:
    r"""Optimize the QAOA angles, then report the state they produce.

    The angles are found on the JAX split-operator objective, which is exact
    within the truncation and gives analytic gradients — BFGS with finite
    differences would need :math:`2p + 1` evaluations per gradient step where
    backprop needs one forward and one backward pass. The resulting angles are
    then run through the *hybridlane gate circuit*, so the reported moments
    come from the thing being benchmarked rather than from the fast surrogate.

    Args:
        coeffs: Ascending polynomial coefficients.
        depth: Number of cost/mixer layers.
        cutoff: Fock truncation.
        squeeze: Squeezing of the initial state.
        objective: ``"energy"``, ``"localization"`` or ``"mean_distance"``.
        x_star: Target minimizer; found by :func:`poly_minimum` when omitted.
        maxiter: Maximum optimizer iterations.
        init: ``"curvature"`` (default, :func:`curvature_scaled_init`),
            ``"golden"`` (the unscaled :func:`golden_angle_init`), or an array
            of ``2 * depth`` starting angles ``[etas, gammas]``.
        gtol: L-BFGS-B projected-gradient tolerance (scipy's default).
        ftol: L-BFGS-B relative-reduction tolerance (scipy's default).

    Both tolerances are *absolute* once the loss is below 1, which matters for
    a target near the origin: for ``mean_distance`` at ``x* = 0.001`` the start
    already has :math:`\langle x\rangle = O(x^*)`, the gradient is ~1e-6, and
    L-BFGS-B stops at iteration 0 with error 7e-4. Passing ``gtol=1e-14,
    ftol=1e-20`` reaches 2e-13 there and leaves the pi-ladder results unchanged.

    Returns:
        The optimized angles, the moments of the final circuit state, and the
        moments the fast path predicted, for comparison.
    """
    from scipy.optimize import minimize

    target = poly_minimum(coeffs)[0] if x_star is None else float(x_star)
    if objective == "energy" and not is_bounded_below(coeffs):
        raise ValueError(
            "the 'energy' objective needs a polynomial bounded below, which "
            f"{tuple(coeffs)} is not — an odd-degree polynomial runs away to "
            "minus infinity and the optimizer will chase it until the Fock "
            "truncation stops it. Use objective='localization' instead."
        )

    value_and_grad, evolve = jax_objective(
        coeffs, cutoff, depth, squeeze=squeeze, objective=objective, x_star=target
    )
    import jax.numpy as jnp

    if isinstance(init, str):
        if init == "curvature":
            start = curvature_scaled_init(depth, coeffs, target)
        elif init == "golden":
            start = golden_angle_init(depth)
        else:
            raise ValueError(f"unknown init {init!r}; expected one of {INITS} or an array")
    else:
        start = np.asarray(init, dtype=float).ravel()
        if start.size != 2 * depth:
            raise ValueError(f"init has {start.size} angles; depth {depth} needs {2 * depth}")

    def fun_and_jac(params):
        value, grad = value_and_grad(jnp.asarray(params))
        return float(value), np.asarray(grad, dtype=float)

    result = minimize(
        fun_and_jac,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "gtol": gtol, "ftol": ftol},
    )
    etas, gammas = result.x[:depth], result.x[depth:]

    ops = moment_operators(coeffs, cutoff)
    fast_state = np.asarray(evolve(jnp.asarray(result.x)))
    fast_moments = state_moments(fast_state, coeffs, cutoff, ops=ops)

    circuit = make_qnode(cutoff, coeffs)
    circuit_state = np.asarray(circuit(squeeze, etas, gammas))
    moments = state_moments(circuit_state, coeffs, cutoff, ops=ops)

    return {
        "etas": etas,
        "gammas": gammas,
        "x_star": target,
        "objective": objective,
        "moments": moments,
        "fast_moments": fast_moments,
        "state": circuit_state,
        "iterations": int(result.nit),
        "start": np.asarray(start, dtype=float),
        "squeeze": float(squeeze),
        "cutoff": int(cutoff),
        "coeffs": tuple(float(c) for c in coeffs),
    }


@register("cv_qaoa", sizes=(1, 2, 3, 5, 8))
class CVQAOA(Benchmark):
    r"""Continuous optimization of a polynomial in a qumode's position.

    The score is how much of the gap between the starting state and the true
    minimum the optimization closed,

    .. math::

        \text{score} = \frac{\langle f \rangle_0 - \langle f \rangle}
                            {\langle f \rangle_0 - f(x^*)},

    with :math:`\langle f \rangle_0` the squeezed vacuum's energy: 1 at the
    exact minimum, 0 for a run that achieved nothing.

    ``position_error``, :math:`|\langle \hat{x} \rangle - x^*|`, is reported
    alongside and is the more direct reading of whether the algorithm found
    the answer — the optimization variable *is* the position quadrature. It is
    not the score, though, because scoring position alone would rank a state
    with the right mean and a huge spread above a genuinely localized one: the
    ``"mean_distance"`` objective reaches
    :math:`\langle \hat{x} \rangle = 3.0003` with variance 2.6, against the
    energy objective's 2.970 with variance 0.07.

    For the default problem the ``"energy"`` and ``"localization"`` objectives
    coincide *exactly*, since
    :math:`\langle (x-3)^2 \rangle = \mathrm{Var}(x) + (\langle x \rangle - 3)^2`.
    So minimizing this polynomial's energy already *is* localizing on it, and
    the residual mean error is the variance term being traded against the
    mean rather than a failure to locate :math:`x^*`.

    Size is the number of cost/mixer layers.

    What is measured on the device: ``x`` (:math:`\langle\hat x\rangle`),
    the raw moments ``x2``/``x3`` the polynomial needs (dropped from the result
    once :meth:`derived` has used them), and ``leakage``, the population of the
    top :func:`leakage_window` Fock levels. ``energy``, ``var_x`` and
    ``position_error`` are derived from those.
    """

    family = Family.VARIATIONAL
    size_label = "depth"
    reference = (
        "CV-QAOA on a single qumode (Verdon et al., arXiv:1902.00409), ported "
        "from HyQBench v1 (custom_gates/bosonic_qaoa.py); default problem its "
        "(x - 3)^2."
    )
    default_cutoff = 64
    default_metrics = (
        "num_qubits",
        "num_qumodes",
        "depth",
        "total_gates",
        "mean_photon_number",
    )
    transient_observables = frozenset({"x2", "x3", "x4", "state"})
    replay_tolerance: float = 0.01
    """Largest score shift, on replaying the same angles at twice the cutoff,
    that still counts as a valid run."""

    def __init__(
        self,
        size: int,
        *,
        coeffs=HYQBENCH_QUADRATIC,
        objective: str = "energy",
        squeeze: float = 1.0,
        cutoff: int = 64,
        maxiter: int = 500,
        init: str = "curvature",
        gtol: float = 1e-5,
        ftol: float = 2.220446049250313e-09,
        tolerance: float = DEFAULT_TOLERANCE,
        wire=WIRE,
    ) -> None:
        r"""Build the benchmark with ``size`` cost/mixer layers.

        Args:
            size: Number of QAOA layers.
            coeffs: Ascending polynomial coefficients; defaults to HyQBench's
                :math:`(x - 3)^2`.
            objective: What the classical optimizer minimizes.
            squeeze: Squeezing of the initial state.
            cutoff: Fock truncation. Set here rather than at run time because
                the optimization itself runs at this truncation.
            maxiter: Maximum optimizer iterations.
            init: Starting angles, ``"curvature"`` (default; see
                :func:`curvature_scaled_init`) or ``"golden"`` (unscaled).
            gtol: L-BFGS-B projected-gradient tolerance; see :func:`optimize`
                for why a target near ``x = 0`` wants it tighter.
            ftol: L-BFGS-B relative-reduction tolerance.
            tolerance: Half-width :math:`\delta` of the window around
                :math:`x^*` that ``success_probability`` reports. Reporting
                only; it does not enter the optimization.
            wire: The qumode's wire label.
        """
        super().__init__(
            size,
            coeffs=tuple(float(c) for c in coeffs),
            objective=objective,
            squeeze=float(squeeze),
            cutoff=int(cutoff),
            maxiter=int(maxiter),
            init=str(init),
            gtol=float(gtol),
            ftol=float(ftol),
            tolerance=float(tolerance),
            wire=wire,
        )

    def validate(self) -> None:
        """Check the degree is supported and the objective valid."""
        super().validate()
        coeffs = self._params["coeffs"]
        if len(coeffs) - 1 > MAX_POWER:
            raise ValueError(
                f"degree {len(coeffs) - 1} exceeds the largest supported power ({MAX_POWER})"
            )
        if self._params["objective"] not in ("energy", "localization", "mean_distance"):
            raise ValueError(f"unknown objective {self._params['objective']!r}")
        if self._params["init"] not in INITS:
            raise ValueError(f"unknown init {self._params['init']!r}; expected one of {INITS}")
        if self._params["tolerance"] <= 0:
            raise ValueError(f"tolerance must be positive, got {self._params['tolerance']}")

    def resolve_cutoff(self) -> int:
        """Return the truncation the optimization and the measurement share."""
        return int(self.params["cutoff"])

    def check_cutoff(self, cutoff: int) -> None:
        """Reject a run-time cutoff differing from the one optimized at.

        For a variational benchmark the truncation is not just a measurement
        setting — the optimizer searches at it, so changing it afterwards would
        score parameters found for a different problem. The optimization is
        also cached, so a run-time override would silently be ignored rather
        than re-optimized. Pass ``cutoff=`` to the constructor instead.
        """
        wanted = self.resolve_cutoff()
        if cutoff != wanted:
            raise ValueError(
                f"this benchmark optimized at a Fock cutoff of {wanted}, so it "
                f"cannot be measured at {cutoff}. The cutoff is part of the "
                "optimization: pass cutoff= to the constructor."
            )

    @property
    def coeffs(self) -> tuple[float, ...]:
        """The polynomial being minimized, ascending."""
        return self.params["coeffs"]

    @property
    def x_star(self) -> float:
        """The polynomial's true minimizer, found classically."""
        x_star, _f_star, _bounded = poly_minimum(self.coeffs)
        return float(x_star)

    @cached_property
    def baseline(self) -> dict:
        """Moments of the initial squeezed vacuum, the score's zero point."""
        return initial_moments(self.coeffs, self.resolve_cutoff(), self.params["squeeze"])

    @cached_property
    def solution(self) -> dict:
        """Run the optimization, once, and cache it."""
        return optimize(
            self.coeffs,
            self.size,
            cutoff=self.resolve_cutoff(),
            squeeze=self.params["squeeze"],
            objective=self.params["objective"],
            maxiter=self.params["maxiter"],
            init=self.params["init"],
            gtol=self.params["gtol"],
            ftol=self.params["ftol"],
        )

    def prepare(self) -> None:
        """Queue the initial squeezing and the optimized QAOA layers."""
        solution = self.solution
        hqml.Squeezing(-self.params["squeeze"], 0.0, wires=self.params["wire"])
        cv_qaoa_layers(
            np.asarray(self.coeffs),
            solution["etas"],
            solution["gammas"],
            self.params["wire"],
        )

    def wire_order(self) -> tuple:
        """Pin the single qumode, so the layout never depends on decomposition."""
        return (self.params["wire"],)

    @property
    def max_power(self) -> int:
        """Highest power of x whose moment the score needs (at least 2, for Var)."""
        c = np.trim_zeros(np.asarray(self.coeffs, dtype=float), "b")
        return max(2, c.size - 1)

    def observables(self):
        """Measure the position moments and the Fock leakage on the device.

        ``x`` is the optimization variable itself. ``x2`` and, for a cubic,
        ``x3`` are what :meth:`derived` assembles ``<f>`` and ``Var(x)`` from.
        ``leakage`` is one projector sum over the top Fock levels.
        """
        wire = self.params["wire"]
        cutoff = self.resolve_cutoff()

        def moment(k):
            return lambda: hqml.expval(qml.pow(hqml.X(wire), k))

        obs = {"x": lambda: hqml.expval(hqml.X(wire))}
        for k in range(2, self.max_power + 1):
            obs[f"x{k}"] = moment(k)
        top = range(cutoff - leakage_window(cutoff), cutoff)
        obs["leakage"] = lambda: hqml.expval(
            qml.sum(*(hqml.FockStateProjector([n], wires=wire) for n in top))
        )
        obs["state"] = lambda: hqml.state()
        return obs

    def _energy(self, moments) -> float:
        """``<f>`` from the raw moments ``[1, <x>, <x^2>, ...]``."""
        return sum(float(a_k) * moments[k] for k, a_k in enumerate(self.coeffs))

    def derived(self, measured):
        """Assemble ``<f>``, ``Var(x)`` and the position error from the moments."""
        moments = [1.0, float(np.real(measured["x"]))]
        moments += [float(np.real(measured[f"x{k}"])) for k in range(2, self.max_power + 1)]
        return {
            "energy": self._energy(moments),
            "var_x": moments[2] - moments[1] ** 2,
            "position_error": abs(moments[1] - self.x_star),
            "success_probability": success_probability(
                measured["state"], self.x_star, self.params["tolerance"]
            ),
        }

    def replay_energy(self, *, device: str | None = None, cutoff: int) -> float:
        """``<f>`` of the *same* optimized angles, executed at another cutoff.

        No re-optimization: this asks whether the circuit the optimizer found
        means the same thing at a looser truncation, which is the question the
        score's validity turns on.
        """
        wire = self.params["wire"]

        def moments():
            return [hqml.expval(qml.pow(hqml.X(wire), k)) for k in range(1, self.max_power + 1)]

        values = self.qnode(moments, device=device, cutoff=int(cutoff))()
        return self._energy([1.0, *(float(np.real(v)) for v in values)])

    def check(self, result) -> None:
        r"""Replay the optimized angles at twice the cutoff and compare scores.

        The infimum of :math:`\langle(x - x^*)^2\rangle` is approached only
        by infinite squeezing, so the optimizer always pushes the state as
        narrow as the truncation allows, and the truncated gates misrepresent
        such a state before its final Fock population shows it. Neither the
        leakage nor :math:`\langle N\rangle` (``cutoff_stability``) detects
        that; the energy of the same circuit at :math:`2N` does. The replay is
        recorded as ``energy_2x_cutoff`` / ``score_2x_cutoff``, and a score
        shift above :attr:`replay_tolerance` invalidates the run.
        """
        doubled = 2 * int(result.cutoff)
        energy = self.replay_energy(device=result.device, cutoff=doubled)
        score = float(self.score({"energy": energy}))
        result.measured["energy_2x_cutoff"] = energy
        result.measured["score_2x_cutoff"] = score
        shift = abs(score - result.score)
        if shift > self.replay_tolerance:
            result.warn(
                f"Replaying the optimized angles at a cutoff of {doubled} moves the "
                f"score from {result.score:.4f} to {score:.4f} (shift {shift:.3f}, "
                f"tolerance {self.replay_tolerance}); the cutoff of {result.cutoff} "
                "is shaping the answer. Construct the benchmark with a larger cutoff=.",
                invalidates=True,
            )

    def score(self, measured) -> float:
        """Return the fraction of the energy gap the optimization closed."""
        _x_star, f_min, _bounded = poly_minimum(self.coeffs)
        start = self.baseline["energy"]
        span = start - float(f_min)
        if span <= 0:
            return 1.0
        return clamp01((start - float(measured["energy"])) / span)

    def ideal(self) -> dict:
        """Return the polynomial's exact minimum, for reference.

        ``x_star`` deliberately does not match the ``x`` observable's name: the
        distance between them *is* the score, so guarding on it would flag the
        benchmark's own subject as a fault.
        """
        x_star, f_star, bounded = poly_minimum(self.coeffs)
        return {
            "x_star": float(x_star),
            "f_min": float(f_star),
            "f_start": self.baseline["energy"],
            "bounded_below": bool(bounded),
            "gates": gate_count(self.coeffs, self.size),
        }
