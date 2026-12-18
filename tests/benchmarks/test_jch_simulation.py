# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
"""Tests for the Jaynes-Cummings-Hubbard simulation benchmark.

Correctness rests on independent legs rather than one comparison:

1. **Excitation-number conservation.** Exact, cutoff-independent, valid at any
   lattice size and any coefficients, including far off resonance.
2. **The sector reference against QuTiP.** The score compares against exact
   diagonalization restricted to one excitation sector; that shortcut is checked
   against an independent full-space construction.
3. **Closed-form physics.** Vacuum Rabi oscillation, the detuned Rabi formula and
   the sqrt(n + 1) photon ladder on one site, and the self-trapping transition of
   the Jaynes-Cummings dimer (Schmidt et al., PRB 82, 100507 (2010)).
4. **Regimes where Trotterization is exact**, where the circuit must reproduce a
   closed form to numerical precision.
"""

from itertools import pairwise

import numpy as np
import pennylane as qml
import pytest

import hyqbench
from hyqbench.benchmarks.jch_simulation import (
    JCHSimulation,
    exact_observables,
    exact_time_series,
    jch_trotter_step,
    sector_basis,
    sector_hamiltonian,
)
from hyqbench.core import Family

# (J, omega_r, omega_q, g) covering resonant, detuned, and single-term regimes.
REGIMES = [
    pytest.param(0.3, 0.7, 0.7, 0.5, id="resonant"),
    pytest.param(0.3, 0.1, 10.0, 1.0, id="detuned-x100"),
    pytest.param(0.4, 5.0, -3.0, 0.8, id="negative-detuning"),
    pytest.param(0.3, 1.0, 1.0, 5.0, id="ultrastrong-coupling"),
    pytest.param(2.0, 0.0, 0.0, 0.0, id="hopping-only"),
    pytest.param(0.0, 0.0, 0.0, 0.5, id="jaynes-cummings-only"),
    pytest.param(0.0, 0.7, 0.9, 0.0, id="local-terms-only"),
]


def excited_population(series, k=0):
    """P_e of qubit ``k`` from PennyLane's Z, which is +1 in the ground state."""
    return (1.0 - np.asarray(series[f"z{k}"])) / 2.0


class TestExcitationConservation:
    """The invariant the whole benchmark is built on."""

    @pytest.mark.parametrize(("J", "omega_r", "omega_q", "g"), REGIMES)
    def test_conserved_in_every_regime(self, J, omega_r, omega_q, g):
        """N is conserved for any coefficients, resonant or not."""
        result = JCHSimulation(
            2, J=J, omega_r=omega_r, omega_q=omega_q, g=g, time=2.0, steps=10
        ).run(metrics=[])
        assert float(np.real(result.measured["n_total"])) == pytest.approx(1.0, abs=1e-9)
        assert result.valid

    @pytest.mark.parametrize("steps", [1, 3, 20])
    def test_conserved_at_any_step_size(self, steps):
        """Conservation is blind to Trotter error, which is why it cannot be the score."""
        result = JCHSimulation(2, steps=steps).run(metrics=[])
        assert float(np.real(result.measured["n_total"])) == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.parametrize(
        ("excitations", "photons", "expected"),
        [
            ((1, 0), None, 1),
            ((1, 1), None, 2),
            (None, (1, 0), 2),
            ((0, 0), (1, 0), 1),
            ((0, 0), (2, 0), 2),
            ((0, 1), (1, 1), 3),
        ],
    )
    def test_conserved_for_every_initial_state(self, excitations, photons, expected):
        bench = JCHSimulation(2, excitations=excitations, photons=photons, time=1.5, steps=8)
        assert bench.n_excitations == expected
        measured = float(np.real(bench.run(metrics=[]).measured["n_total"]))
        assert measured == pytest.approx(float(expected), abs=1e-9)

    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    def test_conserved_at_every_lattice_size(self, n):
        result = JCHSimulation(n, time=2.0, steps=10).run(metrics=[])
        assert float(np.real(result.measured["n_total"])) == pytest.approx(1.0, abs=1e-9)

    def test_ground_state_carries_no_excitation(self):
        """|0> is the ground state with Z = +1, so the total must read 0 there."""
        bench = JCHSimulation(2, excitations=(0, 0), steps=5)
        assert bench.n_excitations == 0
        measured = float(np.real(bench.run(metrics=[]).measured["n_total"]))
        assert measured == pytest.approx(0.0, abs=1e-9)


class TestStandardConvention:
    """omega_q is the qubit splitting with |e> above |g>; resonance is omega_q = omega_r."""

    def test_excited_state_lies_above_the_ground_state(self):
        basis = sector_basis(1, 1, 2)
        h = sector_hamiltonian(basis, 1, 0.0, 0.0, 1.3, 0.0)
        energy = {state: h[i, i].real for i, state in enumerate(basis)}
        assert energy[((1,), (0,))] == pytest.approx(+0.65)  # |e, 0>: +omega_q / 2
        assert energy[((0,), (1,))] == pytest.approx(-0.65)  # |g, 1>: -omega_q / 2, omega_r = 0
        assert energy[((1,), (0,))] - energy[((0,), (1,))] == pytest.approx(1.3)

    def test_resonance_gives_full_vacuum_rabi_oscillation(self):
        """P_e = cos^2(g t) only at omega_q = omega_r."""
        g = 0.5
        e = JCHSimulation(1, omega_r=0.7, omega_q=0.7, g=g, time=6.0, steps=300).exact_trajectory()
        assert excited_population(e) == pytest.approx(np.cos(g * e["time"]) ** 2, abs=1e-12)

    @pytest.mark.parametrize("detuning", [0.3, -0.6, 1.5])
    def test_detuned_rabi_formula(self, detuning):
        """P_e = 1 - (g/Omega)^2 sin^2(Omega t), Omega = sqrt(g^2 + Delta^2/4)."""
        g, wr = 0.5, 0.7
        e = JCHSimulation(
            1, omega_r=wr, omega_q=wr + detuning, g=g, time=6.0, steps=300
        ).exact_trajectory()
        omega = np.sqrt(g**2 + detuning**2 / 4)
        expected = 1 - (g / omega) ** 2 * np.sin(omega * e["time"]) ** 2
        assert excited_population(e) == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize("n", [1, 2, 4])
    def test_photon_ladder_rabi_frequency(self, n):
        """With n photons and an excited qubit, P_e = cos^2(g sqrt(n + 1) t)."""
        g = 0.5
        e = JCHSimulation(1, g=g, time=4.0, steps=200, photons=(n,)).exact_trajectory()
        expected = np.cos(g * np.sqrt(n + 1) * e["time"]) ** 2
        assert excited_population(e) == pytest.approx(expected, abs=1e-12)

    def test_a_common_frequency_shift_changes_nothing(self):
        """Shifting omega_r and omega_q together adds delta * N, a constant in the sector."""
        a = JCHSimulation(2, omega_r=0.7, omega_q=0.9)
        b = JCHSimulation(2, omega_r=3.7, omega_q=3.9)
        ea, eb = a.exact_trajectory(), b.exact_trajectory()
        for key in ("n0", "n1", "z0", "z1"):
            assert eb[key] == pytest.approx(ea[key], abs=1e-12)
        # ... and in the circuit too, since delta * N commutes with every gate
        assert b.run(metrics=[]).score == pytest.approx(a.run(metrics=[]).score, abs=1e-10)

    def test_the_old_sign_moved_the_resonance(self):
        """v1's +omega_q Z / 2 resonates at omega_q = -omega_r; ours does not."""
        g = 0.5
        e = JCHSimulation(1, omega_r=0.7, omega_q=-0.7, g=g, time=6.0, steps=300).exact_trajectory()
        assert excited_population(e).min() > 0.2


class TestSectorReference:
    """The score's reference, checked against an independent full-space one."""

    @pytest.mark.parametrize(("J", "omega_r", "omega_q", "g"), REGIMES)
    def test_matches_qutip_full_space(self, J, omega_r, omega_q, g):
        qt = pytest.importorskip("qutip")
        cutoff, T = 4, 2.0
        got = exact_observables(2, (1, 0), (0, 0), cutoff, J, omega_r, omega_q, g, T)

        i2, ic = qt.qeye(2), qt.qeye(cutoff)
        k0, k1 = qt.basis(2, 0), qt.basis(2, 1)  # |g>, |e>
        pauli_z = k0 * k0.dag() - k1 * k1.dag()  # PennyLane's Z
        sigma_z = -pauli_z  # |e><e| - |g><g|
        sp, sm = k1 * k0.dag(), k0 * k1.dag()
        a = qt.destroy(cutoff)
        ad, num = a.dag(), a.dag() * a

        def op(q0=i2, q1=i2, c0=ic, c1=ic):
            return qt.tensor(q0, q1, c0, c1)

        h = (
            J * (op(c0=ad, c1=a) + op(c0=a, c1=ad))
            + omega_r * (op(c0=num) + op(c1=num))
            + (omega_q / 2) * (op(q0=sigma_z) + op(q1=sigma_z))
            + g * (op(q0=sp, c0=a) + op(q0=sm, c0=ad) + op(q1=sp, c1=a) + op(q1=sm, c1=ad))
        )
        psi = (-1j * h * T).expm() * qt.tensor(k1, k0, qt.basis(cutoff, 0), qt.basis(cutoff, 0))

        assert got["n0"] == pytest.approx(qt.expect(op(c0=num), psi), abs=1e-9)
        assert got["n1"] == pytest.approx(qt.expect(op(c1=num), psi), abs=1e-9)
        assert got["z0"] == pytest.approx(qt.expect(op(q0=pauli_z), psi), abs=1e-9)
        assert got["z1"] == pytest.approx(qt.expect(op(q1=pauli_z), psi), abs=1e-9)

    @pytest.mark.parametrize(("n", "expected"), [(1, 2), (2, 4), (3, 6), (4, 8)])
    def test_single_excitation_sector_is_linear_in_size(self, n, expected):
        """2n, against 2^n d^n for the full space: the reason this scales."""
        assert len(sector_basis(n, 1, 8)) == expected

    def test_sector_is_independent_of_the_cutoff(self):
        assert len(sector_basis(3, 1, 2)) == len(sector_basis(3, 1, 64))

    def test_hamiltonian_is_hermitian(self):
        basis = sector_basis(3, 2, 4)
        h = sector_hamiltonian(basis, 3, 0.3, 0.7, 0.9, 0.5)
        assert np.allclose(h, h.conj().T)

    def test_oversized_sector_is_refused(self):
        with pytest.raises(ValueError, match="above the"):
            exact_observables(8, (1,) * 8, (6,) * 8, 16, 0.3, 0.7, 0.9, 0.5, 1.0)

    def test_initial_state_must_fit_the_cutoff(self):
        with pytest.raises(ValueError, match="does not fit"):
            exact_observables(1, (0,), (5,), 4, 0.3, 0.7, 0.9, 0.5, 1.0)

    def test_time_series_matches_single_times(self):
        times = np.array([0.0, 0.7, 2.1, 5.0])
        series = exact_time_series(3, (0, 0, 0), (2, 0, 0), 3, 0.3, 1.0, 1.0, 0.6, times)
        for i, t in enumerate(times):
            single = exact_observables(3, (0, 0, 0), (2, 0, 0), 3, 0.3, 1.0, 1.0, 0.6, t)
            for key in ("n0", "n1", "n2", "z0", "z1", "z2"):
                assert series[key][i] == pytest.approx(single[key], abs=1e-12)


class TestSelfTrapping:
    """The Jaynes-Cummings dimer's delocalization-localization transition.

    N photons start in cavity 0 with both qubits in the ground state. Weak
    coupling lets them tunnel freely, so the time-averaged imbalance
    (n0 - n1)/N is near 0; strong coupling makes the Jaynes-Cummings ladder
    anharmonic enough to trap them, and the qubit in the *other* cavity then
    stays in its ground state (Schmidt et al., PRB 82, 100507 (2010)).
    Averaged over t <= 20/J, a few bare tunnelling periods.
    """

    J = 1.0
    TIMES = np.linspace(0.0, 20.0, 2001)

    def _series(self, n_photons, g):
        return exact_time_series(
            2, (0, 0), (n_photons, 0), n_photons + 1, self.J, 1.0, 1.0, g, self.TIMES
        )

    def _imbalance(self, n_photons, g):
        s = self._series(n_photons, g)
        return float(np.mean((s["n0"] - s["n1"]) / n_photons))

    def test_weak_coupling_delocalizes(self):
        assert abs(self._imbalance(6, 1.0)) < 0.1

    def test_strong_coupling_self_traps(self):
        assert self._imbalance(6, 16.0) > 0.8

    def test_trapping_freezes_the_far_qubit(self):
        """Spatial localization forces energetic localization on the empty side."""
        free = float(np.mean(excited_population(self._series(6, 1.0), k=1)))
        trapped = float(np.mean(excited_population(self._series(6, 16.0), k=1)))
        assert free > 0.3
        assert trapped < 0.1

    def test_transition_sharpens_with_photon_number(self):
        """With more photons the switch from free to trapped is abrupt."""
        assert abs(self._imbalance(8, 6.0)) < 0.1
        assert self._imbalance(8, 8.0) > 0.7

    @pytest.mark.parametrize(("g", "trapped"), [(1.0, False), (8.0, True)])
    def test_the_circuit_reproduces_the_imbalance(self, g, trapped):
        """The Trotterized circuit, at a step small against g sqrt(N), lands on the reference."""
        bench = JCHSimulation(
            2, J=self.J, g=g, excitations=(0, 0), photons=(4, 0), time=1.5, steps=600
        )
        n0, n1 = bench.qnode(lambda: (qml.expval(_n("m0")), qml.expval(_n("m1"))))()
        exact = bench.exact()
        got = (float(n0) - float(n1)) / 4
        want = (exact["n0"] - exact["n1"]) / 4
        assert got == pytest.approx(want, abs=0.02)
        # free photons have crossed over by t = 1.5 (-0.36); trapped ones stay above 0.64
        assert (got > 0.5) is trapped


def _n(wire):
    import hybridlane as hqml

    return hqml.N(wire)


class TestExactTrotterRegimes:
    """Where the product formula has no error, the circuit must be exact."""

    def test_single_coupling_term_is_exact(self):
        """Only the JC term: vacuum Rabi gives <Z> = -cos(2 g T) in one step."""
        g, T = 0.7, 1.3
        bench = JCHSimulation(1, J=0.0, omega_r=0.0, omega_q=0.0, g=g, time=T, steps=1)
        measured = float(np.real(bench.run(metrics=[]).measured["z0"]))
        assert measured == pytest.approx(-np.cos(2 * g * T), abs=1e-9)

    def test_diagonal_terms_only_are_exact(self):
        bench = JCHSimulation(2, J=0.0, omega_r=0.7, omega_q=0.9, g=0.0, steps=1)
        assert bench.run(metrics=[]).score == pytest.approx(1.0, abs=1e-9)

    def test_resonant_single_site_is_exact(self):
        """On resonance the frequency terms are omega * N, which commutes with the coupling."""
        bench = JCHSimulation(1, time=4.0, steps=4)
        assert bench.run(metrics=[]).score == pytest.approx(1.0, abs=1e-9)

    def test_hopping_only_is_exact_for_one_photon(self):
        for steps in (1, 20):
            result = JCHSimulation(
                2, J=1.1, omega_r=0.0, omega_q=0.0, g=0.0,
                excitations=(0, 0), photons=(1, 0), steps=steps,
            ).run(metrics=[])  # fmt: skip
            assert result.score == pytest.approx(1.0, abs=1e-9)


class TestTrajectoryScore:
    """The score is the worst normalized deviation over every site and every step."""

    @pytest.fixture(scope="class")
    def run(self):
        bench = JCHSimulation(2)
        return bench, bench.run(metrics=[])

    def test_score_is_one_minus_the_worst_deviation_anywhere(self, run):
        bench, result = run
        traj, exact = bench.trajectory(), bench.exact_trajectory()
        worst = 0.0
        for k in range(bench.size):
            worst = max(worst, np.max(np.abs(traj[f"n{k}"] - exact[f"n{k}"])) / 1)
            worst = max(worst, np.max(np.abs(traj[f"z{k}"] - exact[f"z{k}"])) / 2)
        assert result.score == pytest.approx(1 - worst, abs=1e-10)
        assert result.measured["max_deviation"] == pytest.approx(worst, abs=1e-10)

    def test_trajectory_score_is_never_above_the_final_time_score(self, run):
        _, result = run
        assert result.score <= result.measured["final_score"] + 1e-12

    def test_on_resonance_the_worst_step_is_not_the_last(self, run):
        """Exactly the case a final-time score would overrate."""
        bench, result = run
        assert result.measured["worst_step"] < bench.steps
        assert result.score < result.measured["final_score"]

    def test_per_step_values_are_dropped_from_the_result(self, run):
        _, result = run
        assert not any("@" in key for key in result.measured)
        assert {"n0", "n1", "z0", "z1", "n_total", "worst_time"} <= set(result.measured)

    def test_one_stage_per_step(self):
        bench = JCHSimulation(3, steps=7)
        stages = {bench.stage_of(k) for k in bench.observables()}
        assert stages == {None, *range(7)}

    def test_stage_zero_is_the_initial_state(self):
        bench = JCHSimulation(2, excitations=(0, 0), photons=(2, 0), time=1.0, steps=4)
        result = bench.run(metrics=[])
        assert result.valid
        assert bench.trajectory()["n0"][0] == pytest.approx(2.0, abs=1e-9)

    def test_score_stays_in_the_unit_interval_when_badly_trotterized(self):
        result = JCHSimulation(2, J=1.5, g=2.0, time=20.0, steps=2).run(metrics=[])
        assert 0.0 <= result.score <= 1.0
        assert result.score < 0.8


class TestTrotterConvergence:
    def test_error_shrinks_as_steps_grow(self):
        errors = [1.0 - JCHSimulation(2, steps=s).run(metrics=[]).score for s in (5, 10, 20, 40)]
        assert all(b < a for a, b in pairwise(errors))

    def test_error_is_roughly_first_order(self):
        """Halving tau should roughly halve the error; allow a loose factor."""
        coarse = 1.0 - JCHSimulation(2, steps=20).run(metrics=[]).score
        fine = 1.0 - JCHSimulation(2, steps=40).run(metrics=[]).score
        assert 1.5 < coarse / fine < 3.0


class TestCutoffIsExact:
    def test_score_is_identical_across_cutoffs(self):
        bench = JCHSimulation(2, steps=10)
        scores = [bench.run(cutoff=c, metrics=[]).score for c in (2, 4, 8)]
        assert all(s == pytest.approx(scores[0], abs=1e-12) for s in scores)

    @pytest.mark.parametrize(
        ("excitations", "photons", "expected"),
        [((1, 0), None, 2), ((1, 1), None, 3), ((0, 0), (2, 0), 3)],
    )
    def test_resolved_cutoff_is_n_plus_one(self, excitations, photons, expected):
        assert (
            JCHSimulation(2, excitations=excitations, photons=photons).resolve_cutoff() == expected
        )

    def test_too_small_a_cutoff_is_refused_up_front(self):
        with pytest.raises(ValueError, match="at least 3 Fock levels"):
            JCHSimulation(2, excitations=(1, 1), steps=10).run(cutoff=2)

    def test_conservation_alone_would_not_have_caught_it(self):
        """A truncated beamsplitter conserves N while getting the dynamics wrong."""
        from hyqbench.core.runner import _execute_group

        bench = JCHSimulation(2, excitations=(1, 1), steps=40)
        truth = bench.exact()
        keys = [k for k in bench.observables() if "@" not in k]
        measured = _execute_group(bench, keys, "default.hybrid", 2, None, None)
        total = sum(float(np.real(measured[f"n{k}"])) for k in range(2))
        total += sum((1 - float(np.real(measured[f"z{k}"]))) / 2 for k in range(2))
        assert total == pytest.approx(2.0, abs=1e-9)
        assert abs(float(np.real(measured["n0"])) - truth["n0"]) > 1e-3


class TestParameterization:
    def test_metadata(self):
        bench = JCHSimulation(3)
        assert bench.name == "jch_simulation"
        assert bench.family is Family.SIMULATION
        assert bench.size_label == "n_sites"
        assert bench.qumode_wires == ["m0", "m1", "m2"]
        assert bench.qubit_wires == ["q0", "q1", "q2"]

    def test_is_registered(self):
        assert isinstance(hyqbench.get_benchmark("jch_simulation", 2), JCHSimulation)

    def test_defaults_are_resonant(self):
        p = JCHSimulation(2).params
        assert p["omega_q"] == p["omega_r"]

    def test_tau_is_time_over_steps(self):
        assert JCHSimulation(2, time=3.0, steps=12).tau == pytest.approx(0.25)

    def test_every_coefficient_changes_the_dynamics(self):
        base = JCHSimulation(2, steps=20).exact()
        for knob, value in [
            ("J", 1.7),
            ("omega_r", 2.3),
            ("omega_q", 3.1),
            ("g", 1.9),
            ("time", 3.3),
        ]:
            altered = JCHSimulation(2, steps=20, **{knob: value}).exact()  # ty:ignore[invalid-argument-type]
            assert altered["n0"] != pytest.approx(base["n0"], abs=1e-6), knob

    def test_gate_parameters_follow_the_documented_conventions(self):
        """Beamsplitter 2 J tau, Rotation omega_r tau, RZ -omega_q tau, JC g tau."""
        J, omega_r, omega_q, g, tau = 0.3, 0.7, 0.9, 0.5, 0.11
        with qml.queuing.AnnotatedQueue() as q:
            jch_trotter_step(J, omega_r, omega_q, g, tau, ["m0", "m1"], ["q0", "q1"])
        params = {type(op).__name__: op.parameters for op in q.queue}
        assert params["Beamsplitter"][0] == pytest.approx(2 * J * tau)
        assert params["Rotation"][0] == pytest.approx(omega_r * tau)
        assert params["RZ"][0] == pytest.approx(-omega_q * tau)
        assert params["JaynesCummings"][0] == pytest.approx(g * tau)

    def test_brick_wall_hopping_order(self):
        with qml.queuing.AnnotatedQueue() as q:
            jch_trotter_step(0.3, 0.0, 0.0, 0.0, 0.1, ["m0", "m1", "m2"], ["q0", "q1", "q2"])
        bonds = [tuple(op.wires) for op in q.queue if type(op).__name__ == "Beamsplitter"]
        assert bonds == [("m0", "m1"), ("m1", "m2")]

    def test_one_site_has_no_hopping(self):
        with qml.queuing.AnnotatedQueue() as q:
            jch_trotter_step(0.3, 0.7, 0.9, 0.5, 0.1, ["m0"], ["q0"])
        assert not any(type(op).__name__ == "Beamsplitter" for op in q.queue)

    def test_photon_preparation_comes_first(self):
        ops = [
            type(o).__name__
            for o in JCHSimulation(2, excitations=(0, 0), photons=(1, 0)).circuit().operations
        ]
        assert ops[0] == "FockState"

    def test_mismatched_qubit_count_is_rejected(self):
        with pytest.raises(ValueError, match="one qubit per cavity"):
            jch_trotter_step(0.3, 0.7, 0.9, 0.5, 0.1, ["m0", "m1"], ["q0"])

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"steps": 0}, "at least 1"),
            ({"excitations": (1,)}, "expected 2"),
            ({"photons": (1, 2, 3)}, "expected 2"),
            ({"excitations": (2, 0)}, "must be 0 or 1"),
            ({"photons": (-1, 0)}, "non-negative"),
        ],
    )
    def test_invalid_parameters_are_rejected(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            JCHSimulation(2, **kwargs)

    def test_ideal_guards_only_the_conservation_law(self):
        bench = JCHSimulation(2)
        result = bench.run(metrics=[])
        guarded = {k for k, v in bench.ideal().items() if k in result.measured}
        assert guarded == {"n_total"}


class TestDeviceParameterization:
    @pytest.mark.bq
    @pytest.mark.integration
    def test_agrees_with_bosonic_qiskit(self):
        from hyqbench.core import BQ_DEVICE

        analytic = JCHSimulation(2, steps=10).run(cutoff=4, metrics=[])
        bq = JCHSimulation(2, steps=10).run(device=BQ_DEVICE, cutoff=4, metrics=[])
        assert bq.score == pytest.approx(analytic.score, abs=1e-6)


class TestWhichQuantityIsConserved:
    """Total excitation is conserved; photon number on its own is not."""

    @staticmethod
    def _photons(g):
        return JCHSimulation(
            3, excitations=(0, 0, 0), photons=(2, 0, 0), time=5.0, steps=50, g=g, J=0.3
        ).exact_trajectory()["n_photons"]

    def test_photon_number_is_conserved_only_when_uncoupled(self):
        assert np.ptp(self._photons(0.0)) < 1e-9

    def test_the_fluctuation_grows_with_the_coupling(self):
        spreads = [np.ptp(self._photons(g)) for g in (0.0, 0.05, 0.2, 0.6)]
        assert all(b > a for a, b in pairwise(spreads))
