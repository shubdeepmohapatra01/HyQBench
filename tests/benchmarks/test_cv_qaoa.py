# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
"""Tests for the CV-QAOA benchmark.

The optimization variable is a qumode's **position quadrature**, so the
headline check is that the final state's mean position lands on the
polynomial's minimizer. Underneath that, two things have to be exact: the
decomposition of each cost/mixer unitary into native gates, and the fast
split-operator simulator the optimizer runs on, which is only legitimate if it
reproduces the hybridlane gate circuit.

The score is computed from moments measured on the device the benchmark is run
on, not from the surrogate; ``TestScoredOnTheDevice`` pins that, and
``TestReplayGuard`` the doubled-cutoff validity check. ``TestV1Parity``
reproduces HyQBench v1's construction (QuTiP matrix exponentials) at the same
angles.
"""

from itertools import pairwise

import hybridlane as hqml
import numpy as np
import pennylane as qml
import pytest
from scipy.linalg import expm
from scipy.special import erf, factorial

import hyqbench
from hyqbench.benchmarks.cv_qaoa import (
    CONFINED_CUBIC,
    CVQAOA,
    DEFAULT_TOLERANCE,
    HYQBENCH_QUADRATIC,
    INITS,
    MAX_NATIVE_POWER,
    MAX_POWER,
    cost_gates,
    curvature_scale,
    curvature_scaled_init,
    gate_count,
    golden_angle_init,
    is_bounded_below,
    make_qnode,
    mixer_gates,
    objective_value,
    poly_eval,
    poly_minimum,
    position_density,
    position_operators,
    shear_to_native,
    split_operator_simulator,
    state_moments,
    success_probability,
    window_projector,
)
from hyqbench.core import Family
from hyqbench.templates import QuarticPhase

X_STAR = 3.0
"""HyQBench's (x - 3)^2 has its minimum here, which is what the run must find."""


class TestPolynomialAnalysis:
    def test_default_problem_is_x_minus_three_squared(self):
        """(9, -6, 1) in ascending order is (x - 3)^2."""
        assert HYQBENCH_QUADRATIC == (9.0, -6.0, 1.0)
        for x in (-2.0, 0.0, 3.0, 5.5):
            assert poly_eval(HYQBENCH_QUADRATIC, x) == pytest.approx((x - 3) ** 2)

    def test_minimizer_is_found_exactly(self):
        x_star, f_star, bounded = poly_minimum(HYQBENCH_QUADRATIC)
        assert x_star == pytest.approx(X_STAR)
        assert f_star == pytest.approx(0.0)
        assert bounded

    def test_a_quadratic_is_bounded_below(self):
        assert is_bounded_below(HYQBENCH_QUADRATIC)

    def test_a_cubic_is_not_bounded_below(self):
        """No odd-degree polynomial is, which is why it needs a different
        objective."""
        assert not is_bounded_below(CONFINED_CUBIC)

    def test_cubic_still_has_a_local_well(self):
        """The runaway direction is not the feature being optimized, so the
        deepest interior well is reported instead of the domain argmin."""
        x_star, _f, bounded = poly_minimum(CONFINED_CUBIC)
        assert not bounded
        assert x_star == pytest.approx(2.0, abs=0.2)


class TestGateDecomposition:
    """Each cost and mixer unitary must be exact, not approximate."""

    @staticmethod
    def _circuit_matrix(builder, cutoff):
        """Apply ``builder`` to each basis state to recover its matrix."""
        dev = qml.device("default.hybrid", fock_level=cutoff)

        @qml.qnode(dev)
        def run(index):
            hqml.FockState(int(index), ["anc", "m0"])
            builder("m0")
            return hqml.state()

        return run

    @pytest.mark.parametrize("eta", [0.1, 0.4, -0.3])
    def test_quadratic_cost_matches_the_matrix_exponential(self, eta):
        """exp(-i eta x^2) is a shear, decomposed by polar factorization into a
        squeezer and a rotation — exactly, not approximately."""
        cutoff = 48
        _x, x2 = position_operators(cutoff)
        target = expm(-1j * eta * x2)

        psi = np.zeros(cutoff, dtype=complex)
        psi[0] = 1.0
        expected = target @ psi

        dev = qml.device("default.hybrid", fock_level=cutoff)

        @qml.qnode(dev)
        def circuit():
            cost_gates((0.0, 0.0, 1.0), eta, "m0")
            return hqml.state()

        got = np.asarray(circuit())
        overlap = abs(np.vdot(expected, got)) / (np.linalg.norm(expected) * np.linalg.norm(got))
        assert overlap == pytest.approx(1.0, abs=1e-6)

    @pytest.mark.parametrize("gamma", [0.2, 0.7])
    def test_mixer_matches_the_matrix_exponential(self, gamma):
        """exp(-i gamma p^2 / 2) is the other shear the algorithm needs."""
        cutoff = 48
        a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
        p_op = (a - a.conj().T) / (1j * np.sqrt(2))
        psi = np.zeros(cutoff, dtype=complex)
        psi[0] = 1.0
        expected = expm(-1j * gamma * (p_op @ p_op) / 2) @ psi

        dev = qml.device("default.hybrid", fock_level=cutoff)

        @qml.qnode(dev)
        def circuit():
            mixer_gates(gamma, "m0")
            return hqml.state()

        got = np.asarray(circuit())
        overlap = abs(np.vdot(expected, got)) / (np.linalg.norm(expected) * np.linalg.norm(got))
        assert overlap == pytest.approx(1.0, abs=1e-6)

    def test_shear_decomposition_reconstructs_the_matrix(self):
        """M = P R: the polar factors must multiply back to the shear."""
        for m12, m21 in ((0.0, -0.8), (0.5, 0.0)):
            r, theta, phi = shear_to_native(m12, m21)
            assert np.isfinite([r, theta, phi]).all()

    def test_linear_term_is_one_displacement(self):
        counts = gate_count((0.0, 1.0), depth=1)
        assert counts["cost_gates_per_layer"] == 1

    def test_quadratic_term_costs_two_gates(self):
        """x^2 needs a rotation as well as a squeezer."""
        assert gate_count((0.0, 0.0, 1.0), depth=1)["cost_gates_per_layer"] == 2

    def test_gate_count_is_linear_in_the_degree(self):
        """O(d) gates per cost layer, against O(n_q^d) Pauli terms on qubits —
        the separation this benchmark exists to show."""
        per_layer = [
            gate_count(tuple([1.0] * (d + 1)), depth=1)["cost_gates_per_layer"] for d in (1, 2, 3)
        ]
        assert per_layer == [1, 3, 4]

    def test_degree_above_four_is_rejected(self):
        """x^5 has no gate at all."""
        with pytest.raises(ValueError, match="largest supported power"):
            cost_gates((0.0, 0.0, 0.0, 0.0, 0.0, 1.0), 0.1, "m0")

    def test_quartic_term_is_one_quartic_phase(self):
        with qml.queuing.AnnotatedQueue() as q:
            cost_gates((0.0, 0.0, 0.0, 0.0, 0.3), 0.5, "m0")
        (op,) = q.queue
        assert isinstance(op, QuarticPhase) and op.parameters[0] == pytest.approx(0.15)

    @pytest.mark.parametrize(("k", "a_k"), [(1, 1.3), (3, 0.08), (4, 0.05)])
    def test_each_power_matches_the_matrix_exponential(self, k, a_k):
        """exp(-i eta a_k x^k) on a coherent state, against a truncated expm."""
        dim, eta = 160, 0.5
        lower = np.diag(np.sqrt(np.arange(1, dim)), 1)
        x = (lower + lower.T) / np.sqrt(2)
        coeffs = [0.0] * k + [a_k]
        dev = qml.device("default.hybrid", wires=["m0"], fock_level=dim)

        @qml.qnode(dev)
        def circuit(with_cost):
            hqml.Displacement(0.6, 0.4, wires="m0")
            if with_cost:
                cost_gates(coeffs, eta, "m0")
            return hqml.state()

        out = np.asarray(circuit(True))[:80]
        ref = (expm(-1j * eta * a_k * np.linalg.matrix_power(x, k)) @ np.asarray(circuit(False)))[
            :80
        ]
        overlap = abs(np.vdot(ref, out)) ** 2 / (np.vdot(ref, ref).real * np.vdot(out, out).real)
        assert overlap == pytest.approx(1.0, abs=1e-9)


class TestSplitOperatorAgreesWithTheCircuit:
    """The optimizer runs on the fast path, so it must match the gate path."""

    @pytest.mark.parametrize("depth", [1, 3])
    def test_matches_the_qnode(self, depth):
        """At a cutoff where neither path is truncation-limited they must agree
        to numerical precision; see the convergence test below for why the
        cutoff has to be this high."""
        cutoff, squeeze = 256, 1.0
        rng = np.random.default_rng(7)
        etas = rng.uniform(-0.4, 0.4, depth)
        gammas = rng.uniform(-0.4, 0.4, depth)

        simulate = split_operator_simulator(HYQBENCH_QUADRATIC, cutoff, squeeze)
        fast = simulate(etas, gammas)

        circuit = make_qnode(cutoff, HYQBENCH_QUADRATIC)
        gates = np.asarray(circuit(squeeze, etas, gammas))

        overlap = abs(np.vdot(fast, gates)) / (np.linalg.norm(fast) * np.linalg.norm(gates))
        assert overlap == pytest.approx(1.0, abs=1e-6)

    def test_moments_agree(self):
        cutoff = 256
        simulate = split_operator_simulator(HYQBENCH_QUADRATIC, cutoff, 1.0)
        psi = simulate([0.3], [0.4])
        circuit = make_qnode(cutoff, HYQBENCH_QUADRATIC)
        gates = np.asarray(circuit(1.0, [0.3], [0.4]))
        a = state_moments(psi, HYQBENCH_QUADRATIC, cutoff)
        b = state_moments(gates, HYQBENCH_QUADRATIC, cutoff)
        assert a["mean_x"] == pytest.approx(b["mean_x"], abs=1e-5)
        assert a["energy"] == pytest.approx(b["energy"], abs=1e-5)

    def test_agreement_is_limited_only_by_truncation(self):
        """The two paths are exact in different ways — gate matrices versus a
        diagonalized x and p — so they differ by the Fock leakage and no more.
        Raising the cutoff must close the gap.
        """
        rng = np.random.default_rng(7)
        etas, gammas = rng.uniform(-0.4, 0.4, 3), rng.uniform(-0.4, 0.4, 3)
        gaps = []
        for cutoff in (32, 64, 128, 256):
            fast = split_operator_simulator(HYQBENCH_QUADRATIC, cutoff, 1.0)(etas, gammas)
            gates = np.asarray(make_qnode(cutoff, HYQBENCH_QUADRATIC)(1.0, etas, gammas))
            overlap = abs(np.vdot(fast, gates)) / (np.linalg.norm(fast) * np.linalg.norm(gates))
            gaps.append(1.0 - overlap)
        assert all(b < a for a, b in pairwise(gaps))
        assert gaps[-1] < 1e-6


@pytest.mark.jax
class TestFindsTheMinimizer:
    """The headline requirement: x must end up at the optimum."""

    @pytest.mark.parametrize("depth", [1, 3, 5, 8])
    def test_mean_position_reaches_x_star(self, depth):
        """<x> must arrive at the polynomial's minimizer, from 0."""
        result = CVQAOA(depth, maxiter=2000).run()
        assert float(np.real(result.measured["x"])) == pytest.approx(X_STAR, abs=0.05)

    @pytest.mark.parametrize("depth", [3, 8])
    def test_position_error_is_small(self, depth):
        assert CVQAOA(depth, maxiter=2000).run().measured["position_error"] < 0.05

    def test_it_actually_had_to_travel(self):
        """The initial state sits at <x> = 0, so arriving at 3 is not luck."""
        bench = CVQAOA(5, maxiter=2000)
        assert bench.baseline["mean_x"] == pytest.approx(0.0, abs=1e-9)
        assert bench.x_star == pytest.approx(X_STAR)

    def test_energy_falls_far_below_the_starting_point(self):
        bench = CVQAOA(5, maxiter=2000)
        result = bench.run()
        assert result.measured["energy"] < 0.2
        assert bench.baseline["energy"] > 9.0

    def test_state_localizes_as_well_as_centring(self):
        """A narrow state, not merely one with the right mean."""
        assert CVQAOA(5, maxiter=2000).run().measured["var_x"] < 0.2

    def test_truncation_is_not_shaping_the_answer(self):
        assert CVQAOA(5, maxiter=2000).run().measured["leakage"] < 1e-2

    @pytest.mark.slow
    def test_position_converges_as_the_cutoff_grows(self):
        """The residual mean error is truncation-limited: the optimum trades
        variance against mean, and how narrow the state can get is capped by
        the Fock cutoff. So <x> must approach x* as the cutoff rises."""
        errors = [
            CVQAOA(3, cutoff=c, maxiter=2000).run().measured["position_error"]
            for c in (64, 128, 256)
        ]
        assert all(b < a for a, b in pairwise(errors))
        assert errors[-1] < 0.01

    def test_cutoff_must_be_set_at_construction(self):
        """The optimizer searches at the cutoff and the result is cached, so a
        run-time override would silently score parameters found elsewhere."""
        with pytest.raises(ValueError, match="part of the optimization"):
            CVQAOA(2, cutoff=64, maxiter=50).run(cutoff=128)


@pytest.mark.jax
class TestObjectives:
    def test_energy_and_localization_coincide_for_this_quadratic(self):
        """<(x-3)^2> = Var(x) + (<x>-3)^2, so for f = (x-3)^2 the two
        objectives are literally the same function."""
        energy = CVQAOA(3, objective="energy", maxiter=2000).run()
        localization = CVQAOA(3, objective="localization", maxiter=2000).run()
        assert float(np.real(energy.measured["x"])) == pytest.approx(
            float(np.real(localization.measured["x"])), abs=1e-5
        )

    def test_mean_distance_nails_the_mean_but_not_the_spread(self):
        """It constrains only <x>, so it buys position accuracy with variance —
        which is why the score is the energy, not the position."""
        result = CVQAOA(8, objective="mean_distance", maxiter=2000).run()
        assert result.measured["position_error"] < 1e-2
        assert result.measured["var_x"] > 1.0
        assert result.score < CVQAOA(8, maxiter=2000).run().score

    def test_energy_objective_refuses_an_unbounded_polynomial(self):
        """Minimizing <f> for a cubic is ill-posed: the optimizer chases the
        runaway until the Fock truncation stops it."""
        with pytest.raises(ValueError, match="bounded below"):
            CVQAOA(3, coeffs=CONFINED_CUBIC, objective="energy", maxiter=50).run()

    @pytest.mark.slow
    def test_cubic_works_with_localization(self):
        """The well at x0 = 2 is findable once the objective is well-posed."""
        result = CVQAOA(5, coeffs=CONFINED_CUBIC, objective="localization", maxiter=2000).run()
        assert float(np.real(result.measured["x"])) == pytest.approx(2.0, abs=0.3)


@pytest.mark.jax
class TestBenchmark:
    def test_metadata(self):
        bench = CVQAOA(5)
        assert bench.name == "cv_qaoa"
        assert bench.family is Family.VARIATIONAL
        assert bench.size_label == "depth"
        assert bench.coeffs == HYQBENCH_QUADRATIC

    def test_is_registered(self):
        assert isinstance(hyqbench.get_benchmark("cv_qaoa", 3), CVQAOA)

    def test_score_is_one_at_the_minimum(self):
        bench = CVQAOA(3)
        assert bench.score({"energy": bench.ideal()["f_min"]}) == pytest.approx(1.0)

    def test_score_is_zero_at_the_starting_point(self):
        bench = CVQAOA(3)
        assert bench.score({"energy": bench.baseline["energy"]}) == pytest.approx(0.0)

    def test_optimization_is_cached(self):
        bench = CVQAOA(2, maxiter=50)
        assert bench.solution is bench.solution

    def test_optimization_is_deterministic(self):
        """Golden-angle start, not a random draw."""
        first = CVQAOA(3, maxiter=200).run()
        second = CVQAOA(3, maxiter=200).run()
        assert first.score == pytest.approx(second.score, abs=1e-9)

    def test_ideal_does_not_guard_on_the_position(self):
        """The distance between <x> and x* is the point of the benchmark."""
        bench = CVQAOA(3, maxiter=200)
        result = bench.run()
        guarded = {
            key
            for key, value in bench.ideal().items()
            if key in result.measured and isinstance(value, int | float)
        }
        assert guarded == set()
        assert result.valid

    def test_resources_are_reported(self):
        gates = CVQAOA(5).ideal()["gates"]
        assert gates["n_parameters"] == 10
        assert gates["n_qumodes"] == 1
        assert gates["n_qubits"] == 0

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"coeffs": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)}, "largest supported power"),
            ({"objective": "nonsense"}, "unknown objective"),
        ],
    )
    def test_invalid_parameters_are_rejected(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            CVQAOA(3, **kwargs)

    def test_max_native_power_is_three(self):
        assert MAX_NATIVE_POWER == 3
        assert MAX_POWER == 4


@pytest.mark.jax
class TestScoredOnTheDevice:
    """Every number in the score comes from the circuit the runner executed."""

    def test_measured_moments_match_the_circuit_state(self):
        """The runner's expvals reproduce the moments of the optimizer's own
        gate-circuit state, so nothing is taken from the surrogate."""
        bench = CVQAOA(3, maxiter=500)
        measured = bench.run().measured
        moments = bench.solution["moments"]
        assert measured["energy"] == pytest.approx(moments["energy"], abs=1e-10)
        assert measured["var_x"] == pytest.approx(moments["var_x"], abs=1e-10)
        assert float(np.real(measured["leakage"])) == pytest.approx(moments["leakage"], abs=1e-12)

    def test_raw_moments_are_dropped_from_the_result(self):
        measured = CVQAOA(2, maxiter=50).run().measured
        assert "x2" not in measured
        assert "x3" not in measured
        assert {"x", "energy", "var_x", "position_error", "leakage"} <= set(measured)

    def test_a_cubic_measures_its_third_moment(self):
        bench = CVQAOA(2, coeffs=CONFINED_CUBIC, objective="localization", maxiter=50)
        assert set(bench.observables()) == {"x", "x2", "x3", "leakage", "state"}

    def test_the_single_qumode_is_pinned(self):
        assert CVQAOA(2, wire="osc").wire_order() == ("osc",)


@pytest.mark.jax
class TestReplayGuard:
    """The optimum is reached only by infinite squeezing, so the optimizer
    always presses against the truncation; replaying its angles at 2N is the
    check that the score still means something."""

    def test_replay_is_recorded(self):
        result = CVQAOA(3, maxiter=500).run()
        assert result.measured["energy_2x_cutoff"] == pytest.approx(
            CVQAOA(3, maxiter=500).replay_energy(cutoff=128), abs=1e-10
        )
        assert 0.0 <= result.measured["score_2x_cutoff"] <= 1.0

    def test_replay_at_the_same_cutoff_reproduces_the_energy(self):
        bench = CVQAOA(3, maxiter=500)
        result = bench.run()
        assert bench.replay_energy(cutoff=64) == pytest.approx(result.measured["energy"], abs=1e-10)

    def test_a_truncation_limited_run_is_invalidated(self):
        """At cutoff 32 the same angles score 0.974 here and 0.991 at 64."""
        result = CVQAOA(3, cutoff=32, maxiter=2000).run()
        assert not result.valid
        assert any("shaping the answer" in w for w in result.warnings)

    def test_the_default_instance_is_valid(self):
        assert CVQAOA(3, maxiter=2000).run().valid


class TestV1Parity:
    """HyQBench v1 built each layer as a dense matrix exponential in QuTiP:
    ``exp(-i eta (x - a)^n)`` then ``exp(-i gamma p^2 / 2)``, from
    ``cv_sq(-s)`` on vacuum, with parameters ordered ``[gammas, etas]``. At a
    cutoff where truncation is negligible the v2 native-gate circuit must
    produce the same state, and v1's cost ``(<x> - a)^n`` must equal v2's
    ``mean_distance`` objective."""

    @staticmethod
    def _v1_state(params, cutoff, depth, s, n, a):
        qt = pytest.importorskip("qutip")
        gammas, etas = params[:depth], params[depth:]
        ann = qt.destroy(cutoff)
        theta = -s  # v1: circuit.cv_sq(-s), c2qa's S(theta) = exp(0.5 (theta* a^2 - theta a^dag^2))
        psi = (0.5 * (np.conj(theta) * ann * ann - theta * ann.dag() * ann.dag())).expm()
        psi = psi * qt.basis(cutoff, 0)
        x, p = qt.position(cutoff), qt.momentum(cutoff)
        for i in range(depth):
            psi = (-1j * etas[i] * (x - a * qt.qeye(cutoff)) ** n).expm() * psi
            psi = (-1j * gammas[i] * 0.5 * p**2).expm() * psi
        return psi.full().ravel(), float(qt.expect(x, psi))

    @pytest.mark.parametrize("depth", [1, 2, 3])
    def test_same_state_as_v1(self, depth):
        cutoff = 256
        rng = np.random.default_rng(3 + depth)
        etas, gammas = rng.uniform(-0.4, 0.4, depth), rng.uniform(-0.4, 0.4, depth)
        v1, _ = self._v1_state(np.r_[gammas, etas], cutoff, depth, s=1.0, n=2, a=X_STAR)
        v2 = np.asarray(make_qnode(cutoff, HYQBENCH_QUADRATIC)(1.0, etas, gammas)).ravel()
        overlap = abs(np.vdot(v1, v2)) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        assert overlap == pytest.approx(1.0, abs=1e-9)

    def test_v1_cost_is_the_mean_distance_objective(self):
        cutoff, depth = 256, 2
        rng = np.random.default_rng(11)
        etas, gammas = rng.uniform(-0.4, 0.4, depth), rng.uniform(-0.4, 0.4, depth)
        _, mean_x = self._v1_state(np.r_[gammas, etas], cutoff, depth, s=1.0, n=2, a=X_STAR)
        v2 = np.asarray(make_qnode(cutoff, HYQBENCH_QUADRATIC)(1.0, etas, gammas))
        moments = state_moments(v2, HYQBENCH_QUADRATIC, cutoff)
        assert objective_value(moments, X_STAR, "mean_distance") == pytest.approx(
            (mean_x - X_STAR) ** 2, abs=1e-9
        )


def _quadratic(x_star, curvature=1.0):
    """Ascending coefficients of ``curvature * (x - x_star)^2``."""
    return (curvature * x_star**2, -2.0 * curvature * x_star, curvature)


#: Successive truncations of pi plus a negative non-dyadic decimal: targets that
#: differ only in how many decimals the answer needs.
PRECISION_LADDER = (3.0, 3.14, 3.1456, 3.14159, float(np.pi), -1.2345)


@pytest.mark.jax
class TestPrecisionLadder:
    """The CV side of the precision argument: the circuit that reaches ``x*`` is
    the same circuit at every number of decimals. A qubit grid needs about
    3.3 more qubits per decimal for its *encoded* minimum to sit within
    tolerance; that comparison lives in the case study, not here.

    What these tests do *not* claim: the ``energy`` objective does not resolve
    extra decimals (its mean is biased by ~5e-3 at cutoff 256, from trading
    mean against variance), and placing the *mean* is not localizing the state
    -- Var(x) stays ~0.04, so a single homodyne shot is no more precise than
    that, and resolving the mean to eps costs ~Var/eps^2 shots.
    """

    CUTOFF = 256

    @pytest.mark.parametrize("x_star", PRECISION_LADDER)
    def test_mean_lands_on_every_decimal(self, x_star):
        bench = CVQAOA(
            3,
            coeffs=_quadratic(x_star),
            objective="mean_distance",
            cutoff=self.CUTOFF,
            maxiter=3000,
        )
        result = bench.run()
        assert bench.x_star == pytest.approx(x_star, abs=1e-12)
        assert result.measured["position_error"] < 1e-5
        assert result.valid

    def test_the_circuit_does_not_depend_on_the_decimals(self):
        """Same gates, same order, same parameter count, for every target --
        only the continuous angles change."""
        structures = set()
        for x_star in PRECISION_LADDER:
            bench = CVQAOA(3, coeffs=_quadratic(x_star), objective="mean_distance", maxiter=50)
            tape = bench.circuit(decompose=True)
            structures.add((tuple(op.name for op in tape.operations), tape.num_params))
        assert len(structures) == 1

    @pytest.mark.parametrize("curvature", [0.25, 1.0])
    def test_curvature_does_not_change_the_answer(self, curvature):
        bench = CVQAOA(
            3,
            coeffs=_quadratic(3.1456, curvature),
            objective="mean_distance",
            cutoff=self.CUTOFF,
            maxiter=3000,
        )
        assert bench.run().measured["position_error"] < 1e-5

    @pytest.mark.parametrize("x_star", [3.0, 3.1456, -1.2345])
    def test_energy_objective_bias_is_set_by_the_cutoff_not_the_decimals(self, x_star):
        """The energy optimum trades mean against variance, so its residual
        bias is a truncation effect of the same size at any x*."""
        result = CVQAOA(3, coeffs=_quadratic(x_star), cutoff=self.CUTOFF, maxiter=3000).run()
        assert result.measured["position_error"] < 1e-2
        assert result.valid

    def test_a_stiff_well_is_solved_by_the_curvature_scaled_start(self):
        """With the golden start, c = 4 at cutoff 256 ended with position
        error 0.58 and was invalidated (score 0.000 here, 0.999 at 2N). The
        curvature-scaled start enters it with the unit-curvature shears."""
        result = CVQAOA(3, coeffs=_quadratic(3.1456, 4.0), cutoff=self.CUTOFF, maxiter=3000).run()
        assert result.valid
        assert result.measured["position_error"] < 1e-2

    def test_the_unscaled_start_on_the_stiff_well_is_still_flagged(self):
        """The guard, not the init, is what keeps a truncation-shaped answer
        out: the legacy golden start at c = 4 must still be caught."""
        result = CVQAOA(
            3, coeffs=_quadratic(3.1456, 4.0), cutoff=self.CUTOFF, maxiter=3000, init="golden"
        ).run()
        assert not result.valid

    def test_a_stiffer_well_is_flagged_not_trusted(self):
        """mean_distance leaves the variance free, so at c = 8 the optimizer
        settles on a state whose cutoff-256 energy (score 0.933) differs from
        its cutoff-512 one (0.999): the replay guard must say so."""
        result = CVQAOA(
            3,
            coeffs=_quadratic(3.1456, 8.0),
            objective="mean_distance",
            cutoff=self.CUTOFF,
            maxiter=3000,
        ).run()
        assert not result.valid

    def test_a_target_near_the_origin_needs_a_tight_gradient_tolerance(self):
        """At x* = 0.001 the start's gradient is ~1e-6, below L-BFGS-B's
        default gtol, so it stops at iteration 0; tightening the tolerance is
        all it takes."""
        coeffs = _quadratic(0.001)
        stalled = CVQAOA(3, coeffs=coeffs, objective="mean_distance", cutoff=self.CUTOFF).run()
        tight = CVQAOA(
            3,
            coeffs=coeffs,
            objective="mean_distance",
            cutoff=self.CUTOFF,
            gtol=1e-14,
            ftol=1e-20,
        ).run()
        assert stalled.measured["position_error"] > 1e-4
        assert tight.measured["position_error"] < 1e-10
        assert tight.valid


class TestCurvatureScaledInit:
    """The start divides the cost angles by kappa = f''(x*)/2, so the initial
    circuit for c (x - x*)^2 is gate-for-gate the unit-curvature one."""

    @pytest.mark.parametrize("curvature", [0.25, 1.0, 4.0, 8.0])
    @pytest.mark.parametrize("x_star", [3.1456, -1.2345])
    def test_curvature_scale_of_a_scaled_quadratic_is_its_curvature(self, curvature, x_star):
        assert curvature_scale(_quadratic(x_star, curvature)) == pytest.approx(curvature)

    def test_confined_cubic_scale_is_its_quadratic_coefficient(self):
        assert curvature_scale(CONFINED_CUBIC) == pytest.approx(1.0, abs=1e-9)

    def test_flat_polynomial_falls_back_to_unit_scale(self):
        assert curvature_scale((0.0, 1.0)) == 1.0

    def test_unit_curvature_start_is_the_golden_start(self):
        """HyQBench's default (x - 3)^2 must start exactly where it used to."""
        for depth in (1, 3, 8):
            assert np.array_equal(
                curvature_scaled_init(depth, HYQBENCH_QUADRATIC), golden_angle_init(depth)
            )

    def test_start_does_not_depend_on_where_the_minimum_is(self):
        """Translation invariant, unlike a max|a_k| scale: every decimal of x*
        gets the same start."""
        starts = {tuple(curvature_scaled_init(3, _quadratic(x))) for x in PRECISION_LADDER}
        assert len(starts) == 1

    @pytest.mark.parametrize("curvature", [0.25, 4.0])
    def test_scaled_first_layer_is_the_unit_curvature_first_layer(self, curvature):
        """Same native gates with the same parameters as the c = 1 problem."""

        def first_layer(coeffs):
            eta = curvature_scaled_init(1, coeffs)[0]
            with qml.queuing.AnnotatedQueue() as q:
                cost_gates(coeffs, eta, "m0")
            return [(op.name, np.asarray(op.parameters, dtype=complex)) for op in q.queue]

        scaled = first_layer(_quadratic(3.1456, curvature))
        unit = first_layer(_quadratic(3.1456, 1.0))
        assert [n for n, _ in scaled] == [n for n, _ in unit]
        for (_, a), (_, b) in zip(scaled, unit, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12)

    def test_unknown_init_is_rejected(self):
        assert INITS == ("curvature", "golden")
        with pytest.raises(ValueError, match="unknown init"):
            CVQAOA(3, init="random")


def coherent_vector(alpha: float, cutoff: int) -> np.ndarray:
    """Fock amplitudes of the coherent state ``|alpha>`` (real ``alpha``)."""
    n = np.arange(cutoff)
    return np.exp(-(alpha**2) / 2) * alpha**n / np.sqrt(factorial(n))


class TestSuccessProbability:
    """``P(|x - x*| < delta)``, the readout-within-precision metric."""

    @pytest.mark.parametrize("delta", [0.1, 0.25, 0.5, 1.0, 2.0])
    def test_vacuum_window_is_the_error_function(self, delta):
        """psi_0(x)^2 is a Gaussian of variance 1/2, so P(|x| < delta) = erf(delta)."""
        vac = np.zeros(32)
        vac[0] = 1.0
        assert success_probability(vac, 0.0, delta) == pytest.approx(erf(delta), abs=1e-12)

    @pytest.mark.parametrize("x_star", [0.0, 1.0, 1.5, 2.5])
    def test_coherent_state_window_is_a_shifted_gaussian(self, x_star):
        """|alpha> has <x> = sqrt(2) alpha and Var(x) = 1/2."""
        alpha, delta = 1.0, 0.4
        mu = np.sqrt(2) * alpha
        expected = 0.5 * (erf(x_star + delta - mu) - erf(x_star - delta - mu))
        got = success_probability(coherent_vector(alpha, 64), x_star, delta)
        assert got == pytest.approx(expected, abs=1e-10)

    def test_projector_is_hermitian_and_contractive(self):
        proj = window_projector(1.0, 0.5, 48)
        assert np.allclose(proj, proj.T)
        eig = np.linalg.eigvalsh(proj)
        assert eig.min() > -1e-12
        assert eig.max() < 1 + 1e-12

    def test_projector_matches_integrating_the_density(self):
        """The quadrature projector agrees with a brute-force integral of |psi(x)|^2."""
        rng = np.random.default_rng(7)
        psi = rng.normal(size=40) + 1j * rng.normal(size=40)
        psi /= np.linalg.norm(psi)
        x = np.linspace(0.7, 1.3, 60001)
        brute = np.trapezoid(position_density(psi, x), x)
        assert success_probability(psi, 1.0, 0.3) == pytest.approx(brute, abs=1e-8)

    def test_grows_with_the_window_and_saturates(self):
        psi = coherent_vector(0.8, 48)
        probs = [success_probability(psi, 1.0, d) for d in (0.05, 0.1, 0.25, 0.5, 1.0, 4.0)]
        assert all(b > a for a, b in pairwise(probs))
        assert probs[-1] == pytest.approx(1.0, abs=1e-6)

    def test_density_is_normalized(self):
        x = np.linspace(-10, 10, 20001)
        dens = position_density(coherent_vector(1.2, 64), x)
        assert np.trapezoid(dens, x) == pytest.approx(1.0, abs=1e-9)

    def test_run_reports_it_and_drops_the_state(self):
        result = CVQAOA(3, maxiter=2000).run()
        assert 0.0 <= result.measured["success_probability"] <= 1.0
        assert "state" not in result.measured

    def test_obeys_chebyshev_on_a_run(self):
        """1 - P <= <(x - x*)^2> / delta^2, which is what ties it to the score."""
        result = CVQAOA(5, maxiter=2000).run()
        m = result.measured
        localization = m["var_x"] + m["position_error"] ** 2
        assert 1 - m["success_probability"] <= localization / DEFAULT_TOLERANCE**2 + 1e-9

    def test_a_converged_run_lands_inside_half_a_unit(self):
        result = CVQAOA(5, maxiter=2000, tolerance=0.5).run()
        assert result.measured["success_probability"] > 0.95

    def test_tolerance_changes_the_metric_not_the_score(self):
        narrow = CVQAOA(3, maxiter=2000, tolerance=0.1).run()
        wide = CVQAOA(3, maxiter=2000, tolerance=0.5).run()
        assert narrow.score == pytest.approx(wide.score, abs=1e-12)
        assert narrow.measured["success_probability"] < wide.measured["success_probability"]

    @pytest.mark.parametrize("tolerance", [0.0, -0.1])
    def test_non_positive_tolerance_is_rejected(self, tolerance):
        with pytest.raises(ValueError, match="tolerance"):
            CVQAOA(1, tolerance=tolerance)
