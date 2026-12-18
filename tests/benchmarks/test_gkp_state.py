"""Tests for the GKP benchmark (Singh et al., arXiv:2504.19992, Sec. 4.3).

Checked here: the closed-form unentangling angles, the exact finite-energy
codeword the score is measured against, the gate's structure, and the three
physical claims the protocol makes -- the preparation qubit ends unentangled
(purity), the GKP stabilizers are high, and the state is close to the exact
codeword (fidelity).
"""

from itertools import pairwise

import numpy as np
import pytest

import hyqbench
from hyqbench.benchmarks.gkp_state import (
    CD_AMPLITUDE,
    SQRT_PI,
    GKPState,
    HybridGKPState,
    finite_energy_gkp,
    matched_delta,
    unentangling_angles,
)
from hyqbench.core import Family

SIZES = (1, 2, 3, 4, 5)


@pytest.fixture(scope="module")
def runs():
    """One run per size, shared by the physics tests."""
    return {n: hyqbench.get_benchmark("gkp_state", n).run(metrics=[]) for n in SIZES}


def _cos_quadrature(amps, which):
    dim = amps.size
    a = np.diag(np.sqrt(np.arange(1, dim)), 1)
    q = (a + a.T) / np.sqrt(2) if which == "x" else (a - a.T) / (1j * np.sqrt(2))
    evals, evecs = np.linalg.eigh(q)
    c = evecs.conj().T @ amps
    return float(np.sum(np.abs(c) ** 2 * np.cos(2 * SQRT_PI * evals)))


class TestUnentanglingAngles:
    def test_exact_in_the_first_two_rounds(self):
        """Round 1 takes |+-> to |g> on peaks +-1 (pi/2); round 2 the outer peaks (pi/4)."""
        theta = unentangling_angles(2)
        assert theta[0] == pytest.approx(np.pi / 2, abs=1e-12)
        assert theta[1] == pytest.approx(np.pi / 4, abs=1e-12)

    def test_round_three_is_the_weighted_fit(self):
        """Peaks +-3 want pi/6 per unit n, peaks +-1 want 0.340; weights 1:3 give 0.4777."""
        assert unentangling_angles(3)[2] == pytest.approx(0.4777, abs=1e-4)

    def test_angles_shrink_round_by_round(self):
        theta = unentangling_angles(10)
        assert all(b < a for a, b in pairwise(theta))

    def test_hybridlane_template_schedule_is_not_used(self):
        """The template's pi/4 in round 1 leaves the qubit at purity 0.75."""
        assert unentangling_angles(1)[0] != pytest.approx(np.pi / 4)


class TestFiniteEnergyGKP:
    @pytest.mark.parametrize("delta", [0.4, 0.3, 0.2])
    @pytest.mark.parametrize("logical", [0, 1])
    def test_normalized_and_inside_the_truncation(self, delta, logical):
        amps = finite_energy_gkp(delta, logical, 256)
        assert np.linalg.norm(amps) == pytest.approx(1.0)
        assert np.sum(amps[-16:] ** 2) < 1e-8

    @pytest.mark.parametrize("delta", [0.4, 0.3, 0.2])
    def test_stabilizers_are_symmetric_and_near_exp_minus_pi_delta_sq(self, delta):
        """Both stabilizers approach exp(-pi Delta^2).

        Not exactly equal at finite Delta: |0> is a 2 sqrt(pi) comb in x but a
        sqrt(pi) comb in p, so the finite-energy corrections differ (0.606 vs
        0.589 at Delta = 0.4, within 1e-3 by Delta = 0.3).
        """
        amps = finite_energy_gkp(delta, 0, 256).astype(complex)
        sx, sp = _cos_quadrature(amps, "x"), _cos_quadrature(amps, "p")
        assert sx == pytest.approx(sp, abs=0.02)
        assert sx == pytest.approx(np.exp(-np.pi * delta**2), abs=0.02)

    def test_logical_states_are_orthogonal_to_leading_order(self):
        zero, one = finite_energy_gkp(0.25, 0, 256), finite_energy_gkp(0.25, 1, 256)
        assert abs(zero @ one) < 1e-3

    def test_rejects_a_non_binary_logical(self):
        with pytest.raises(ValueError, match="logical"):
            finite_energy_gkp(0.3, 2, 64)


class TestGate:
    def test_wire_signature(self):
        op = HybridGKPState(0.3, 3, wires=["q", "m"])
        assert op.num_wires == 2

    @pytest.mark.parametrize("n_cd", [1, 3, 5])
    def test_gcr_decomposition_counts(self, n_cd):
        ops = HybridGKPState.compute_decomposition(
            0.3, wires=["q", "m"], n_cd=n_cd, thetas=unentangling_angles(n_cd)
        )
        names = [type(op).__name__ for op in ops]
        bases = [type(op.base).__name__ for op in ops if hasattr(op, "base")]
        assert names.count("Squeezing") == 1
        assert names.count("ConditionalXDisplacement") == n_cd
        assert bases.count("GaussianControlledRotation") == n_cd

    def test_no_squeezing_at_delta_one(self):
        ops = HybridGKPState.compute_decomposition(
            1.0, wires=["q", "m"], n_cd=1, thetas=(np.pi / 2,)
        )
        assert "Squeezing" not in [type(op).__name__ for op in ops]

    def test_rejects_wrong_number_of_angles(self):
        with pytest.raises(ValueError, match="angles"):
            HybridGKPState(0.3, 3, thetas=(0.1, 0.2), wires=["q", "m"])

    def test_entangling_amplitude_puts_peaks_sqrt_pi_apart(self):
        """XCD(a) shifts x by +-sqrt(2) a; with a = sqrt(pi/2) that is +-sqrt(pi)."""
        assert np.sqrt(2) * CD_AMPLITUDE == pytest.approx(SQRT_PI)


class TestBenchmarkSpec:
    def test_registered(self):
        assert "gkp_state" in hyqbench.list_benchmarks()
        assert GKPState.family is Family.STATE_PREP

    def test_squeezing_is_matched_to_depth_by_default(self):
        """n Delta^2 = 1/(2 pi): the binomial envelope then matches exp(-Delta^2 n)."""
        bench = GKPState(4)
        assert bench.delta == pytest.approx(matched_delta(4))
        assert 4 * bench.delta**2 == pytest.approx(1 / (2 * np.pi))

    def test_matching_rule_beats_the_paper_constant(self):
        """At the same depth, 1/(2 pi) gives a closer codeword than n Delta^2 = 0.32."""
        ours = GKPState(4).run(metrics=[]).score
        paper = GKPState(4, delta=float(np.sqrt(0.32 / 4))).run(metrics=[]).score
        assert ours > paper + 0.03

    def test_logical_follows_round_parity(self):
        assert GKPState(2).logical == 0
        assert GKPState(3).logical == 1

    @pytest.mark.parametrize(
        "kwargs, match",
        [({"delta": 0.0}, "delta"), ({"delta": 1.5}, "delta"), ({"ancilla": "q"}, "ancilla")],
    )
    def test_rejects_bad_parameters(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            GKPState(3, **kwargs)

    def test_density_matrix_is_not_kept_in_the_result(self, runs):
        assert "rho" not in runs[3].measured


class TestPurity:
    """The gadget's purpose: the preparation qubit ends unentangled."""

    @pytest.mark.parametrize("n_cd", SIZES)
    def test_qubit_ends_nearly_pure(self, runs, n_cd):
        assert runs[n_cd].measured["qubit_purity"] > 0.985

    @pytest.mark.parametrize("n_cd", SIZES)
    def test_qubit_ends_in_g(self, runs, n_cd):
        assert runs[n_cd].measured["p_g"] > 0.99


class TestStabilizers:
    """Re<S_x> = <cos 2 sqrt(pi) x> is set by the peak width; Re<S_p> by how many peaks.

    The x one therefore reaches the exact codeword's value at every size, while
    the p one is capped by the peak count (exactly 1/2 for the two peaks of a
    single round) and climbs towards it as rounds are added.
    """

    @pytest.mark.parametrize("n_cd", SIZES)
    def test_x_stabilizer_reaches_the_exact_codeword_level(self, runs, n_cd):
        r = runs[n_cd]
        assert r.measured["stabilizer_x"] > r.ideal["target_stabilizer"] - 0.01

    def test_p_stabilizer_of_two_peaks_is_one_half(self, runs):
        assert runs[1].measured["stabilizer_p"] == pytest.approx(0.5, abs=1e-3)

    @pytest.mark.parametrize("key", ["stabilizer_x", "stabilizer_p"])
    def test_rise_with_size(self, runs, key):
        values = [runs[n].measured[key] for n in SIZES]
        assert all(b > a for a, b in pairwise(values))


class TestFidelity:
    @pytest.mark.parametrize("n_cd", SIZES)
    def test_score_is_the_fidelity(self, runs, n_cd):
        r = runs[n_cd]
        assert r.score == r.measured["fidelity"]
        assert 0.0 <= r.score <= 1.0

    @pytest.mark.parametrize("n_cd", SIZES)
    def test_close_to_the_exact_codeword(self, runs, n_cd):
        assert runs[n_cd].score > 0.97

    def test_fidelity_to_the_wrong_codeword_is_small(self):
        """Peaks on the other sublattice: an n_cd = 2 state is |0>, nearly orthogonal to |1>."""
        bench = GKPState(2)
        from hyqbench.core import MetricContext

        rho = MetricContext(bench).density_matrix("m")
        one = finite_energy_gkp(bench.delta, 1, rho.shape[0])
        assert float(np.real(one @ rho @ one)) < 0.05

    def test_runs_end_to_end_with_metrics(self):
        r = GKPState(3).run()
        assert r.valid
        for key in ("hybrid_gates", "qumode_purity", "wigner_negativity", "truncation_cost"):
            assert key in r.metrics
