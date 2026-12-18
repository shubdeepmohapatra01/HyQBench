# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Tests for the CV-DV Shor benchmark (arXiv:2412.13164).

Every gate in this algorithm is specified by its action on *position
eigenvalues*, so that is what gets asserted: a squeezed peak is placed on an
integer, the gate is applied, and the moments of :math:`\hat x` on each mode
are compared against the closed form from the paper. Where a gate has two
inequivalent-looking constructions (the paper's rotation-only ``ctrl-M``
versus hybridlane's conditional squeezing) the two are compared as whole state
vectors, global phase included.

Two things shape the choices of cutoff and peak width throughout:

* **Truncation, not the gates, is the error budget.** A peak of width
  :math:`\Delta` needs :math:`\approx 1.7/\Delta^2` Fock levels before its
  tails are below 1%, so the tests pick cutoffs from
  :func:`~hyqbench.benchmarks.shor.mode_cutoff` rather than from a round
  number, and they use per-wire ``wire_dims`` so that a mode which only ever
  holds wide peaks does not pay mode A's bill.
* **LSB extraction is exactly as good as the squeezing**, with fidelity
  :math:`(1 + e^{-\pi^2\Delta^2/4})/2`. That is asserted against theory
  rather than being papered over with a loose tolerance.
"""

from typing import ClassVar

import hybridlane as hqml
import numpy as np
import pennylane as qml
import pytest

from hyqbench.benchmarks.shor import (
    ControlledMultiply,
    ExtractLSB,
    ModularMultiply,
    ModularTranslate,
    Multiply,
    Translate,
    VAlpha,
    _qctrl_squeezing,
    _squeeze_steps,
    discretize,
    dv_shor_success_probability,
    factoring_success_probability,
    gamma_intervals,
    ideal_momentum_density,
    instance_cost,
    lsb_kickback,
    mode_cutoff,
    multiplicative_order,
    post_process,
    pseudomodular_power,
    shor_modulus,
    squeezed_cutoff,
)

WIDE = 0.5
r"""A peak width whose own cutoff is cheap, for tests not about squeezing."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def peak(z, mode, delta=WIDE):
    r"""Queue an approximate position eigenstate :math:`\ket{\chi_\Delta(z)}`.

    The paper's own definition (Section 2.1), :math:`e^{-iPz} S(\log 1/\Delta)
    \ket{\mathrm{vac}}`: a Gaussian of width :math:`\Delta` centred on ``z``,
    so :math:`\mathrm{sd}(x) = \Delta/\sqrt 2`.
    """
    hqml.Squeezing(-np.log(delta), 0, mode)
    if z != 0:
        hqml.Displacement(z / np.sqrt(2), 0, mode)


def state_of(body, dims):
    """Return the state produced by ``body``, shaped one axis per wire.

    Args:
        body: A callable that queues the circuit.
        dims: Mapping of wire to dimension, in wire order.
    """
    wires = list(dims)
    dev = qml.device("default.hybrid", wires=wires, wire_dims=dims)

    @qml.qnode(dev)
    def circuit():
        body()
        return hqml.state()

    return np.asarray(circuit()).reshape(tuple(dims.values()))


def quad_moments(state, axis, d):
    r"""Return :math:`(\langle x\rangle, \mathrm{sd}(x))` for the mode on ``axis``."""
    a = np.diag(np.sqrt(np.arange(1, d)), 1)
    x = (a + a.conj().T) / np.sqrt(2)
    psi = np.moveaxis(state, axis, -1)
    xpsi = psi @ x.T
    mean = np.vdot(psi, xpsi).real
    second = np.vdot(xpsi, xpsi).real
    return mean, np.sqrt(max(second - mean**2, 0.0))


def qubit_populations(state):
    """Return ``(P(0), P(1))`` for the qubit on axis 0."""
    return tuple((np.abs(state[b]) ** 2).sum() for b in (0, 1))


# ---------------------------------------------------------------------------
# Classical reference arithmetic
# ---------------------------------------------------------------------------


class TestClassicalReference:
    @pytest.mark.parametrize(
        ("a", "N", "m"),
        [(4, 15, 2), (2, 15, 4), (7, 15, 4), (8, 21, 2), (2, 21, 6), (10, 33, 2)],
    )
    def test_pseudomodular_power_agrees_with_modular_power(self, a, N, m):
        """Eq. 18: f(x) == a**x mod N for every x below 2**m."""
        for x in range(2**m):
            assert pseudomodular_power(a, N, m, x) % N == pow(a, x, N)

    def test_pseudomodular_power_is_not_reduced(self):
        """f is a product of residues, so it can exceed N -- mode B pays for that."""
        assert pseudomodular_power(7, 15, 4, 0b11) == 7 * 4

    def test_pseudomodular_power_stays_small_for_order_two_bases(self):
        """Why a = 4, N = 15 is the affordable instance: f never wraps past N."""
        assert {pseudomodular_power(4, 15, 2, x) for x in range(4)} == {1, 4}

    @pytest.mark.parametrize(
        ("a", "N", "r"), [(4, 15, 2), (2, 15, 4), (8, 21, 2), (2, 21, 6), (10, 33, 2)]
    )
    def test_multiplicative_order(self, a, N, r):
        assert multiplicative_order(a, N) == r

    def test_order_rejects_non_coprime(self):
        with pytest.raises(ValueError, match="coprime"):
            multiplicative_order(3, 15)

    @pytest.mark.parametrize(("N", "q"), [(15, 256), (21, 512), (4, 32)])
    def test_shor_modulus_is_next_power_of_two_above_n_squared(self, N, q):
        assert q == shor_modulus(N)
        assert q > N**2
        assert q // 2 <= N**2


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


class TestCostModel:
    @pytest.mark.parametrize(
        ("delta", "expected"), [(0.25, 27), (0.125, 107), (0.1, 167), (0.05, 663)]
    )
    def test_squeezed_cutoff_scales_as_one_over_delta_squared(self, delta, expected):
        """Halving the width quadruples the cutoff; these are the exact values."""
        assert squeezed_cutoff(delta, eps=1e-2) == expected

    def test_squeezed_cutoff_grows_with_accuracy(self):
        widths = [squeezed_cutoff(0.1, eps=e) for e in (1e-2, 1e-4, 1e-6)]
        assert widths == sorted(widths)

    def test_vacuum_needs_nothing(self):
        assert squeezed_cutoff(1.0) == 1

    def test_mode_cutoff_adds_the_displacement_cost(self):
        assert mode_cutoff(0.25, x_max=0.0, eps=1e-2) < mode_cutoff(0.25, x_max=8.0, eps=1e-2)

    @pytest.mark.parametrize(
        ("delta", "fidelity"), [(0.3, 0.9004), (0.2, 0.9530), (0.1, 0.9878)]
    )
    def test_lsb_kickback_matches_the_gaussian_characteristic_function(self, delta, fidelity):
        assert (1 + lsb_kickback(delta)) / 2 == pytest.approx(fidelity, abs=1e-4)

    def test_instance_cost_is_dominated_by_width_not_distance(self):
        """The headline finding: squeezing is the bill, position is a rounding error."""
        cost = instance_cost(4, 15, 2, 0.3, WIDE, 0.075, eps=1e-2)
        from_width = squeezed_cutoff(cost["narrowest_a"], eps=1e-2)
        assert from_width / cost["cutoff_a"] > 0.9
        assert cost["f_max"] == 4
        assert cost["lsb_extractions"] == 16

    def test_an_extra_exponent_bit_costs_four_times_the_cutoff(self):
        two = instance_cost(4, 15, 2, 0.3, WIDE, 0.075, eps=1e-2)
        three = instance_cost(4, 15, 3, 0.3, WIDE, 0.075, eps=1e-2)
        assert three["cutoff_a"] / two["cutoff_a"] == pytest.approx(4, rel=0.15)


# ---------------------------------------------------------------------------
# M_alpha and the translation
# ---------------------------------------------------------------------------


class TestMultiply:
    @pytest.mark.parametrize("alpha", [0.5, 2.0, 3.0])
    @pytest.mark.parametrize("z", [1.0, 2.0])
    def test_scales_the_position(self, alpha, z):
        r""":math:`M_\alpha \ket{x} = \ket{\alpha x}`, width included."""
        d = mode_cutoff(min(WIDE, alpha * WIDE), alpha * z, eps=1e-8)
        state = state_of(lambda: (peak(z, "m"), Multiply(alpha, "m")), {"m": d})
        mean, sd = quad_moments(state, 0, d)
        assert mean == pytest.approx(alpha * z, rel=1e-3)
        assert sd == pytest.approx(alpha * WIDE / np.sqrt(2), rel=1e-3)

    def test_rejects_non_positive_alpha(self):
        with pytest.raises(ValueError, match="alpha > 0"):
            Multiply(0.0, "m")

    @pytest.mark.parametrize("alpha", [0.5, 2.0, 3.0, 20.0, 1 / 20.0])
    def test_decomposition_uses_constant_strength_squeezings(self, alpha):
        """Eq. 9: ell squeezings, each of strength at most 1."""
        ops = Multiply.compute_decomposition(alpha, wires=qml.wires.Wires(["m"]))
        assert len(ops) == _squeeze_steps(alpha)
        assert all(isinstance(op, hqml.Squeezing) for op in ops)
        assert all(abs(op.parameters[0]) <= 1.0 + 1e-12 for op in ops)
        assert sum(op.parameters[0] for op in ops) == pytest.approx(-np.log(alpha))

    @pytest.mark.parametrize("alpha", [2.0, 3.0])
    def test_split_into_steps_agrees_with_one_squeezing(self, alpha):
        """Not exact: a truncated squeezing is not a group element.

        Splitting :math:`S(-\\log\\alpha)` into :math:`\\ell` steps is an
        identity on :math:`L^2(\\mathbb{R})` but not on a truncated Fock
        space, so this agrees to the truncation error rather than to machine
        precision -- which is itself worth pinning down.
        """
        d = mode_cutoff(WIDE, alpha, eps=1e-8)
        split = state_of(lambda: (peak(1.0, "m"), Multiply(alpha, "m")), {"m": d})
        whole = state_of(
            lambda: (peak(1.0, "m"), hqml.Squeezing(-np.log(alpha), 0, "m")), {"m": d}
        )
        assert np.abs(split - whole).max() < 1e-6


class TestTranslate:
    @pytest.mark.parametrize("R", [1.0, 2.0, 4.0, 8.0])
    def test_shifts_the_position(self, R):
        d = mode_cutoff(WIDE, 1.0 + R, eps=1e-8)
        state = state_of(lambda: (peak(1.0, "m"), Translate(R, "m")), {"m": d})
        mean, sd = quad_moments(state, 0, d)
        assert mean == pytest.approx(1.0 + R, rel=2e-3)
        assert sd == pytest.approx(WIDE / np.sqrt(2), rel=2e-2)

    def test_native_form_uses_only_the_unit_displacement(self):
        """Eq. 11: M_R e^{-iP} M_{1/R}, so the only displacement is by 1."""
        ops = Translate.compute_decomposition(8.0, wires=qml.wires.Wires(["m"]), native=True)
        displacements = [op for op in ops if isinstance(op, hqml.Displacement)]
        assert len(displacements) == 1
        assert displacements[0].parameters[0] == pytest.approx(1 / np.sqrt(2))
        assert sum(isinstance(op, Multiply) for op in ops) == 2

    def test_default_form_is_a_single_displacement(self):
        """The simulable form: one big displacement, no intermediate squeezing."""
        ops = Translate.compute_decomposition(8.0, wires=qml.wires.Wires(["m"]))
        assert len(ops) == 1
        assert ops[0].parameters[0] == pytest.approx(8.0 / np.sqrt(2))

    @pytest.mark.parametrize("R", [2.0, 4.0])
    def test_both_forms_agree_given_enough_cutoff(self, R):
        """Same unitary, wildly different cutoff needs.

        The native form passes through ``M_{1/R}``, squeezing the peak to
        ``WIDE/R``, so it must be given a cutoff set by *that* width rather
        than by the width of either endpoint -- which is the whole reason
        the default is the direct displacement. Even granted that cutoff
        (145 levels at R=2, 2170 at R=8) the two agree only to ~3e-5, and
        the residual is the native form's own truncation, not a difference
        of unitaries.
        """
        d = mode_cutoff(WIDE / R, 1.0 + R, eps=1e-8)
        direct = state_of(lambda: (peak(1.0, "m"), Translate(R, "m")), {"m": d})
        native = state_of(
            lambda: (peak(1.0, "m"), Translate(R, "m", native=True)), {"m": d}
        )
        assert np.abs(direct - native).max() < 1e-4

    def test_rejects_non_positive_shift(self):
        with pytest.raises(ValueError, match="R > 0"):
            Translate(-1.0, "m")


# ---------------------------------------------------------------------------
# ctrl-M_alpha
# ---------------------------------------------------------------------------


class TestControlledMultiply:
    @pytest.mark.parametrize("alpha", [0.5, 2.0, 3.0])
    @pytest.mark.parametrize("b", [0, 1])
    def test_multiplies_only_when_the_qubit_is_set(self, alpha, b):
        d = mode_cutoff(min(WIDE, alpha * WIDE), alpha)

        def body():
            if b:
                qml.X("q")
            peak(1.0, "m")
            ControlledMultiply(alpha, ["q", "m"])

        state = state_of(body, {"q": 2, "m": d})
        mean, _ = quad_moments(state, 1, d)
        assert mean == pytest.approx(alpha**b, rel=2e-3)

    @pytest.mark.parametrize("alpha", [0.5, 2.5, 4.0])
    def test_rotation_form_equals_conditional_squeezing(self, alpha):
        """The paper's rotation-only decomposition is ctrl-S(-log alpha) exactly.

        Compared on a qubit superposition and as whole state vectors, so a
        relative phase between the branches would show up.
        """
        d = mode_cutoff(min(WIDE, alpha * WIDE), alpha, eps=1e-8)

        def common():
            qml.RY(0.7, "q")
            peak(1.0, "m")

        paper = state_of(
            lambda: (common(), ControlledMultiply(alpha, ["q", "m"])), {"q": 2, "m": d}
        )
        direct = state_of(
            lambda: (common(), _qctrl_squeezing(-np.log(alpha), 0, qml.wires.Wires(["q", "m"]))),
            {"q": 2, "m": d},
        )
        assert np.abs(paper - direct).max() < 1e-8

    def test_leaves_the_qubit_alone(self):
        d = mode_cutoff(WIDE, 3.0)

        def body():
            qml.RY(0.9, "q")
            peak(1.0, "m")
            ControlledMultiply(3.0, ["q", "m"])

        p0, _ = qubit_populations(state_of(body, {"q": 2, "m": d}))
        assert p0 == pytest.approx(np.cos(0.45) ** 2, abs=1e-6)

    def test_rejects_non_positive_alpha(self):
        with pytest.raises(ValueError, match="alpha > 0"):
            ControlledMultiply(-2.0, ["q", "m"])


# ---------------------------------------------------------------------------
# LSB extraction
# ---------------------------------------------------------------------------


class TestExtractLSB:
    @pytest.mark.parametrize("delta", [0.3, 0.2, 0.1])
    @pytest.mark.parametrize("z", [0, 1, 2, 3])
    def test_reads_parity_at_the_theoretical_fidelity(self, delta, z):
        r"""The qubit flips with probability :math:`(1 \pm e^{-\pi^2\Delta^2/4})/2`.

        Exact, not approximate: the extraction's whole error is the phase
        :math:`\langle e^{i\pi(x-z)}\rangle` of a Gaussian of width
        ``delta``.
        """
        d = mode_cutoff(delta, float(z), eps=1e-8)

        def body():
            peak(float(z), "m", delta)
            ExtractLSB(["q", "m"])

        _, p1 = qubit_populations(state_of(body, {"q": 2, "m": d}))
        sign = -1 if z % 2 == 0 else 1
        assert p1 == pytest.approx((1 + sign * lsb_kickback(delta)) / 2, abs=1e-5)

    @pytest.mark.parametrize("z", [0, 1, 2, 3])
    def test_leaves_the_mode_untouched(self, z):
        delta = 0.2
        d = mode_cutoff(delta, float(z), eps=1e-8)

        def body():
            peak(float(z), "m", delta)
            ExtractLSB(["q", "m"])

        state = state_of(body, {"q": 2, "m": d})
        mean, sd = quad_moments(state, 1, d)
        assert mean == pytest.approx(float(z), abs=2e-3)
        assert sd == pytest.approx(delta / np.sqrt(2), rel=1e-2)

    def test_xors_into_the_qubit(self):
        r""":math:`\ket{x}\ket{b} \mapsto \ket{x}\ket{x_0 \oplus b}`."""
        delta = 0.1
        d = mode_cutoff(delta, 3.0, eps=1e-8)

        def body():
            qml.X("q")
            peak(3.0, "m", delta)
            ExtractLSB(["q", "m"])

        p0, _ = qubit_populations(state_of(body, {"q": 2, "m": d}))
        assert p0 == pytest.approx((1 + lsb_kickback(delta)) / 2, abs=1e-5)

    def test_is_undetermined_off_the_integer_grid(self):
        """Exactness lives on the integers: a half-integer peak reads out 50/50.

        This is the failure mode that losing the squeezing produces, and the
        reason the circuit's peaks have to sit on integers.
        """
        d = mode_cutoff(0.2, 0.5, eps=1e-8)

        def body():
            peak(0.5, "m", 0.2)
            ExtractLSB(["q", "m"])

        _, p1 = qubit_populations(state_of(body, {"q": 2, "m": d}))
        assert p1 == pytest.approx(0.5, abs=1e-5)

    def test_adjoint_inverts_it(self):
        d = mode_cutoff(0.2, 2.0, eps=1e-8)

        def body():
            qml.RY(0.4, "q")
            peak(2.0, "m", 0.2)

        plain = state_of(body, {"q": 2, "m": d})
        roundtrip = state_of(
            lambda: (body(), ExtractLSB(["q", "m"]), qml.adjoint(ExtractLSB(["q", "m"]))),
            {"q": 2, "m": d},
        )
        assert np.abs(plain - roundtrip).max() < 1e-10


# ---------------------------------------------------------------------------
# Classical post-processing
# ---------------------------------------------------------------------------


class TestPostProcessing:
    @pytest.mark.parametrize(("N", "a", "r"), [(15, 4, 2), (21, 8, 2), (33, 10, 2), (35, 6, 2)])
    def test_recovers_a_factor_from_an_ideal_peak(self, N, a, r):
        """An outcome sitting exactly on d/r with d != 0 must factor."""
        for d in range(1, r):
            factor = post_process(d / r, a, N)
            assert factor is not None
            assert 1 < factor < N
            assert N % factor == 0

    @pytest.mark.parametrize(("N", "a"), [(15, 4), (21, 8), (15, 2)])
    def test_is_translation_invariant(self, N, a):
        """Only frac(w) carries information, so w and w+j must agree."""
        for w in (0.5, 0.25, 0.75):
            assert post_process(w, a, N) == post_process(w + 7, a, N)

    @pytest.mark.parametrize(("N", "a"), [(15, 4), (21, 8), (35, 6)])
    def test_the_d_equals_zero_peak_carries_nothing(self, N, a):
        """c = 0 gives no order, which is why success tops out near 1 - 1/r."""
        assert post_process(0.0, a, N) is None

    def test_discretize_rounds_the_fractional_part(self):
        q = shor_modulus(15)
        assert discretize(0.5, 15) == q // 2
        assert discretize(3.5, 15) == q // 2
        assert discretize(0.0, 15) == 0

    def test_gamma_intervals_have_the_paper_s_width(self):
        """Definition 2.1: each interval has diameter 1/q, centred on j + d/r."""
        q = shor_modulus(15)
        intervals = gamma_intervals(1, 2, 15, reach=1)
        assert len(intervals) == 3
        for low, high in intervals:
            assert high - low == pytest.approx(1 / q)
        centres = sorted((low + high) / 2 for low, high in intervals)
        assert centres == pytest.approx([-0.5, 0.5, 1.5])


# ---------------------------------------------------------------------------
# The paper's closed-form output distribution
# ---------------------------------------------------------------------------


class TestIdealDensity:
    @pytest.mark.parametrize(("a", "N", "r"), [(4, 15, 2), (2, 15, 4), (2, 21, 6)])
    def test_peaks_sit_on_multiples_of_one_over_r(self, a, N, r):
        w = np.linspace(-1.0, 1.0, 20001)
        density = ideal_momentum_density(w, a, N, kappa_a=0.1, delta_a=0.1, r=r)
        local_max = (density > np.roll(density, 1)) & (density > np.roll(density, -1))
        peaks = np.sort(w[local_max & (density > 0.05 * density.max())])
        expected = np.sort([d / r for d in range(-r, r + 1) if abs(d / r) <= 1.0])
        assert len(peaks) == len(expected)
        assert peaks == pytest.approx(expected, abs=2e-3)

    def test_normalized(self):
        w = np.linspace(-3, 3, 20001)
        density = ideal_momentum_density(w, 4, 15, 0.25, 0.3)
        assert np.trapezoid(density, w) == pytest.approx(1.0, rel=1e-6)

    def test_sharper_envelope_gives_sharper_peaks(self):
        r"""Smaller kappa_A means more superposed x, hence narrower teeth."""
        w = np.linspace(0.4, 0.6, 20001)
        widths = []
        for kappa in (0.4, 0.2, 0.1):
            density = ideal_momentum_density(w, 4, 15, kappa, 0.1, r=2)
            above = w[density > density.max() / 2]
            widths.append(above.max() - above.min())
        assert widths[0] > widths[1] > widths[2]

    def test_success_probability_rises_with_the_register(self):
        """Halving kappa_A (one more exponent bit) must not hurt."""
        runs = [
            factoring_success_probability(4, 15, 2.0 ** (1 - m), 0.15, points=20001)
            for m in (2, 3, 4, 5)
        ]
        successes = [run["success"] for run in runs]
        assert all(0.3 < s < 0.55 for s in successes)
        assert successes[-1] > successes[0]
        assert all(run["factors"] == [3] for run in runs)


# ---------------------------------------------------------------------------
# Matched-register DV Shor
# ---------------------------------------------------------------------------


class TestDVShor:
    @pytest.mark.parametrize(("N", "a", "r"), [(15, 4, 2), (21, 8, 2), (15, 2, 4)])
    def test_reproduces_the_textbook_one_minus_one_over_r(self, N, a, r):
        """With r dividing 2**t the distribution is exactly uniform on r peaks."""
        result = dv_shor_success_probability(a, N, t=4)
        assert result["success"] == pytest.approx(1 - 1 / r, abs=1e-9)
        assert result["order"] == r

    def test_counts_qubits_that_grow_with_n(self):
        """The resource the CV-DV circuit does not pay: 3 modes + 1 qubit, always."""
        small = dv_shor_success_probability(4, 15, t=2)["qubits"]
        large = dv_shor_success_probability(6, 35, t=2)["qubits"]
        assert large > small


# ---------------------------------------------------------------------------
# Composite gates, and the two simulators agreeing
# ---------------------------------------------------------------------------


class TestCompositeGates:
    """V_alpha, V_{a,N,m} and U_{a,N,m} on the device.

    The load-bearing test here is
    :meth:`test_queued_gate_matches_its_own_decomposition`. The registered
    graph-decomposition rule is a *separate* code path from
    ``compute_decomposition``, and a rule that loops over
    ``compute_decomposition`` applying each op queues every gate twice,
    because constructing an ``Operation`` inside a queuing context already
    queues it. That produced a circuit which still had the right gate
    *types*, still ran, still preserved the norm, and still passed every
    structural check -- while displacing mode C by 2 instead of 1.
    """

    WIRES: ClassVar = ["q", "A", "B", "C"]
    DIMS: ClassVar = {"q": 2, "A": 96, "B": 48, "C": 64}
    DELTAS: ClassVar = (0.5, 0.5, 0.4)

    def peaks(self, x0, y0, z0):
        da, db, dc = self.DELTAS
        for mode, z, delta in (("A", x0, da), ("B", y0, db), ("C", z0, dc)):
            peak(float(z), mode, delta)

    @pytest.mark.parametrize("x0", [0, 1, 2, 3])
    def test_queued_gate_matches_its_own_decomposition(self, x0):
        """The device's circuit must be the decomposition, not two of it."""
        alpha = 4.0

        def queued():
            self.peaks(x0, 1, 0)
            VAlpha(alpha, self.WIRES)

        def expanded():
            self.peaks(x0, 1, 0)
            for op in VAlpha.compute_decomposition(
                alpha, wires=qml.wires.Wires(self.WIRES)
            ):
                qml.apply(op)

        assert np.abs(state_of(queued, self.DIMS) - state_of(expanded, self.DIMS)).max() < 1e-12

    @pytest.mark.parametrize("x0", [0, 1, 2, 3])
    def test_agrees_with_the_position_grid_reference(self, x0):
        """Two simulators, unrelated leading errors, same answer.

        The Fock side's error is truncation; the grid side's is aliasing.
        Agreement on all three modes *and* the qubit is the real check that
        :math:`V_\\alpha` is built correctly -- it is what caught the
        double-queuing bug above, which moved mode C by a whole unit.

        The tolerances are deliberately asymmetric. The qubit population
        agrees to 1e-4 because it is converged at this cutoff, while
        :math:`\\langle x \\rangle_A` converges only with the cutoff: it
        reads 0.1405, 0.1211, 0.1153, 0.1151 at ``A`` = 48, 64, 96, 128
        against the grid's 0.1151, which is why mode A is given 96 levels
        here and the tolerance is 5e-3 rather than machine precision.
        """
        from hyqbench.benchmarks.shor_reference import (
            Grid,
            ReferenceCircuit,
            gaussian_wavefunction,
        )

        alpha, y0 = 4.0, 1
        da, db, dc = self.DELTAS

        def queued():
            self.peaks(x0, y0, 0)
            VAlpha(alpha, self.WIRES)

        state = state_of(queued, self.DIMS)
        fock = {
            mode: quad_moments(state, axis, self.DIMS[mode])[0]
            for axis, mode in enumerate("ABC", start=1)
        }
        fock["q0"] = qubit_populations(state)[0]

        # Mode B gets a wider grid of its own: it ends at alpha*y0 = 4 with
        # its width multiplied to 4*db = 2, so a window that is ample for A
        # and C clips it -- and clipping on a grid aliases silently rather
        # than losing norm.
        g = Grid(128, 0.1)
        g_b = Grid(256, 0.1)
        reference = ReferenceCircuit(g, g_b, g)
        reference.set_product(
            gaussian_wavefunction(g, da, x0),
            gaussian_wavefunction(g_b, db, y0),
            gaussian_wavefunction(g, dc, 0),
        )
        reference.v_alpha(alpha)

        for mode in "ABC":
            assert fock[mode] == pytest.approx(reference.position_moments(mode)[0], abs=5e-3)
        assert fock["q0"] == pytest.approx(reference.qubit_populations()[0], abs=1e-4)

    def test_v_alpha_returns_the_qubit_near_zero(self):
        r"""The qubit is borrowed and returned: :math:`\ket 0 \to \ket 0`.

        Not exactly, and the shortfall is the point --- it is the product of
        the two LSB fidelities at the widths each extraction sees.
        """

        def queued():
            self.peaks(2, 1, 0)
            VAlpha(4.0, self.WIRES)

        p0, _ = qubit_populations(state_of(queued, self.DIMS))
        assert p0 > 0.5
        assert p0 < 1.0

    def test_v_one_skips_the_controlled_multiplication(self):
        """V_1 is the rewind step, so it must not touch mode B at all."""
        ops = VAlpha.compute_decomposition(1.0, wires=qml.wires.Wires(["q", "A", "B", "C"]))
        assert not any("B" in op.wires for op in ops)
        assert not any(isinstance(op, ControlledMultiply) for op in ops)

    @pytest.mark.parametrize(("a", "N", "m"), [(4, 15, 2), (8, 21, 2)])
    def test_modular_multiply_structure(self, a, N, m):
        """2m factors: m of V_{a^{2^i}}, then m rewinds."""
        ops = ModularMultiply.compute_decomposition(
            wires=qml.wires.Wires(["q", "A", "B", "C"]), a=a, N=N, m=m
        )
        assert len(ops) == 2 * m
        forward = [op for op in ops if isinstance(op, VAlpha)]
        assert [op.parameters[0] for op in forward] == [float(pow(a, 2**i, N)) for i in range(m)]
        assert sum(isinstance(op, qml.ops.op_math.Adjoint) for op in ops) == m

    @pytest.mark.parametrize(("a", "N", "m"), [(4, 15, 2), (8, 21, 2)])
    def test_modular_translate_is_a_conjugation(self, a, N, m):
        r""":math:`U = V^\dagger (e^{-iP}) V`, with the unit displacement on B."""
        ops = ModularTranslate.compute_decomposition(
            wires=qml.wires.Wires(["q", "A", "B", "C"]), a=a, N=N, m=m
        )
        assert len(ops) == 3
        assert isinstance(ops[0], qml.ops.op_math.Adjoint)
        assert isinstance(ops[1], hqml.Displacement)
        assert ops[1].wires == qml.wires.Wires(["B"])
        assert ops[1].parameters[0] == pytest.approx(1 / np.sqrt(2))
        assert isinstance(ops[2], ModularMultiply)

    def test_rejects_a_not_coprime_to_n(self):
        for cls in (ModularMultiply, ModularTranslate):
            with pytest.raises(ValueError, match="coprime"):
                cls(3, 15, 2, ["q", "A", "B", "C"])
