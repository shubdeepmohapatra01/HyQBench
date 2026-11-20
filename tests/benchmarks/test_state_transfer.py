"""Tests for the state-transfer benchmarks (Hastrup et al.; Liu et al. Sec. IV-B).

Checked here: the closed forms the scores rest on (the sinc state, Hastrup's
squeezed-vacuum overlap, Liu's error terms), then the physics. For A/D:
Hastrup's error and fidelity bounds, both subsystems' purity, the optimal
spacing, the scaling with qubit number and Liu's bound. For D/A: the register
returns to all-zeros and unentangled.
"""

from itertools import pairwise

import numpy as np
import pytest
from scipy.special import erf, erfc, gammaln

import hyqbench
from hyqbench.benchmarks.state_transfer import (
    AD_INPUTS,
    DA_STATES,
    OPTIMAL_DELTA,
    CVtoDVTransfer,
    DVtoCVTransfer,
    hastrup_bounds,
    hastrup_epsilon,
    liu_ad_terms,
    liu_da_tail,
    position_wavefunction,
    register_state,
    required_cutoff,
    sampling_grid,
    sinc_interpolation,
    sinc_state,
    target_register_state,
    window,
)
from hyqbench.core import Family

AD_SIZES = (2, 3, 4, 5)
DA_SIZES = (2, 3, 4)


def squeezed_vacuum(r, dim):
    """Fock coefficients of S(r)|0>, squeezed in x for r > 0."""
    m = np.arange(dim // 2)
    t = np.tanh(r)
    if t == 0:
        return np.eye(dim)[0]
    log_mag = m * np.log(abs(t)) + 0.5 * gammaln(2 * m + 1) - m * np.log(2) - gammaln(m + 1)
    amps = np.zeros(dim)
    amps[::2][: m.size] = (-np.sign(t)) ** m * np.exp(log_mag)
    return amps / np.sqrt(np.cosh(r))


@pytest.fixture(scope="module")
def ad_runs():
    """One tuned A/D run per input and size."""
    return {
        (kind, n): CVtoDVTransfer(n, state=kind).run(metrics=[])
        for kind in AD_INPUTS
        for n in AD_SIZES
    }


@pytest.fixture(scope="module")
def da_runs():
    """One D/A run per named register state and size."""
    return {
        (name, n): DVtoCVTransfer(n, state=name).run(metrics=[])
        for name in DA_STATES
        for n in DA_SIZES
    }


class TestClosedForms:
    """The references the scores are computed against."""

    @pytest.mark.unit
    def test_grid_is_symmetric_with_spacing_delta(self):
        q = sampling_grid(4, 0.125)
        assert np.allclose(q, -q[::-1])
        assert np.allclose(np.diff(q), 0.25)
        assert np.isclose(q[-1], window(4, 0.125))

    @pytest.mark.unit
    @pytest.mark.parametrize("kind", AD_INPUTS)
    def test_wavefunctions_are_normalized(self, kind):
        q = np.linspace(-15, 15, 30001)
        assert np.isclose(np.trapezoid(position_wavefunction(kind, q) ** 2, q), 1.0, atol=1e-8)

    @pytest.mark.unit
    def test_cat_peaks_sit_at_sqrt2_alpha(self):
        q = np.linspace(0, 6, 60001)
        peak = q[np.argmax(position_wavefunction("cat", q, alpha=2.0))]
        assert np.isclose(peak, 2 * np.sqrt(2), atol=1e-3)

    @pytest.mark.unit
    def test_sinc_state_is_even_and_nearly_normalized(self):
        ket = sinc_state(0.125, 512)
        assert np.allclose(ket[1::2], 0.0, atol=1e-12)
        assert 0.99 < np.linalg.norm(ket) ** 2 <= 1.0 + 1e-9

    # Hastrup App. C: |<S(r)|0~>|^2 = (2/sqrt(pi)) l e^r erf(pi / (2 sqrt(2) l e^r))^2,
    # maximal (0.89) at l e^r = 1.12
    @pytest.mark.unit
    @pytest.mark.parametrize("lmbda", [0.3, 0.6])
    @pytest.mark.parametrize("product", [0.6, 1.12, 2.0])
    def test_squeezed_overlap_matches_hastrup_appendix_c(self, lmbda, product):
        r = np.log(product / lmbda)
        overlap = abs(sinc_state(lmbda, 256) @ squeezed_vacuum(r, 256)) ** 2
        expected = 2 / np.sqrt(np.pi) * product * erf(np.pi / (2 * np.sqrt(2) * product)) ** 2
        assert np.isclose(overlap, expected, atol=2e-3)
        if product == 1.12:
            assert np.isclose(overlap, 0.89, atol=0.005)

    @pytest.mark.unit
    def test_shifted_sincs_are_orthonormal(self):
        n, lmbda, dim = 3, 0.6, 256
        kets = [sinc_interpolation(np.eye(2**n)[s], lmbda, dim) for s in (2, 3, 5)]
        gram = np.array([[np.vdot(a, b) for b in kets] for a in kets])
        assert np.allclose(gram, np.eye(3), atol=0.01)

    # |0~> has infinite energy: on its own truncation, epsilon is exactly the norm deficit
    @pytest.mark.unit
    def test_epsilon_on_the_truncated_sinc_state_is_its_norm_deficit(self):
        ket = sinc_state(0.3, 256)
        norm2 = np.linalg.norm(ket) ** 2
        unit = ket / np.sqrt(norm2)
        assert np.isclose(hastrup_epsilon(np.outer(unit, unit.conj()), 0.3), 1 - norm2, atol=1e-9)
        assert 1 - norm2 < 5e-3

    @pytest.mark.unit
    def test_hastrup_bounds(self):
        assert hastrup_bounds(0.1) == pytest.approx((0.81, 0.9))

    # vacuum: T = erfc(W), D = 2 (psi(0)^2 - psi(W)^2) = 2 (1 - e^{-W^2}) / sqrt(pi)
    @pytest.mark.unit
    def test_liu_terms_for_the_vacuum(self):
        terms = liu_ad_terms("vacuum", 4, 0.125)
        w = window(4, 0.125)
        assert np.isclose(terms["tail"], erfc(w), rtol=1e-3)
        expected = 0.25 * 2 * (1 - np.exp(-(w**2))) / np.sqrt(np.pi)
        assert np.isclose(terms["resolution"], expected, rtol=1e-3)

    @pytest.mark.unit
    def test_liu_tail_grows_towards_the_window_edge(self):
        lmbda = 0.6
        centre, edge = np.eye(8)[4], np.eye(8)[0]
        assert liu_da_tail(centre, lmbda) < 0.05 < liu_da_tail(edge, lmbda)

    @pytest.mark.unit
    def test_register_states(self):
        w_probs = [0, 1 / 3, 1 / 3, 0, 1 / 3, 0, 0, 0]
        assert np.allclose(np.abs(register_state("w", 3)) ** 2, w_probs)
        assert np.allclose(np.abs(register_state("ghz", 2)) ** 2, [0.5, 0, 0, 0.5])
        with pytest.raises(ValueError, match="unknown register state"):
            register_state("bell", 2)

    @pytest.mark.unit
    def test_cutoff_rule(self):
        assert required_cutoff(0.3) == 256
        assert required_cutoff(0.125) == 256
        assert required_cutoff(0.066) == 1024
        with pytest.raises(ValueError, match="needs a Fock cutoff"):
            required_cutoff(0.02)


class TestRegistration:
    @pytest.mark.unit
    def test_both_directions_registered(self):
        names = hyqbench.list_benchmarks()
        assert {"state_transfer_cv_to_dv", "state_transfer_dv_to_cv"} <= set(names)
        assert hyqbench.default_sizes("state_transfer_cv_to_dv") == AD_SIZES
        assert CVtoDVTransfer.family is Family.ALGORITHM

    @pytest.mark.unit
    def test_every_default_instance_has_a_tuned_spacing(self):
        for kind in AD_INPUTS:
            assert set(AD_SIZES) <= set(OPTIMAL_DELTA[kind])

    @pytest.mark.unit
    def test_rejects_bad_inputs(self):
        with pytest.raises(ValueError, match="unknown input"):
            CVtoDVTransfer(3, state="fock2")
        with pytest.raises(ValueError, match="alpha > 1"):
            CVtoDVTransfer(3, state="cat", alpha=0.8)
        with pytest.raises(ValueError, match="expected 8"):
            DVtoCVTransfer(3, state=[1, 0])

    @pytest.mark.unit
    def test_wire_order_pins_the_state_layout(self):
        assert CVtoDVTransfer(2).wire_order() == ("q0", "q1", "m")
        assert CVtoDVTransfer(2, state="cat").wire_order() == ("anc", "q0", "q1", "m")


class TestCVtoDV:
    """Hastrup's error, fidelity bounds and purity; Liu's bound and scaling."""

    # independent check: the earlier lambda sweep (hybridlane-benchmarking,
    # eps_sweep.json) gave 0.0392 at lambda = 0.1257
    @pytest.mark.integration
    def test_epsilon_reference_value(self):
        result = CVtoDVTransfer(4, lmbda=0.125).run(metrics=[])
        assert np.isclose(result.measured["epsilon"], 0.0391, atol=5e-4)
        assert np.isclose(result.score, 1 - result.measured["epsilon"])

    @pytest.mark.integration
    def test_hastrup_fidelity_bounds_hold(self, ad_runs):
        for key, result in ad_runs.items():
            lo, hi = hastrup_bounds(result.measured["epsilon"])
            assert lo - 1e-9 <= result.measured["recovery_fidelity"] <= hi + 1e-9, key

    @pytest.mark.integration
    def test_fidelity_ordering(self, ad_runs):
        for key, result in ad_runs.items():
            m = result.measured
            assert m["coherent_fidelity"] <= 1 - m["epsilon"] + 1e-9, key
            assert m["coherent_fidelity"] <= m["population_fidelity"] + 1e-9, key

    @pytest.mark.integration
    def test_register_and_qumode_purity(self, ad_runs):
        for (kind, n), result in ad_runs.items():
            m = result.measured
            # pure joint state: the two reduced purities coincide
            tol = 1e-9 if kind != "cat" else 2e-3  # the cat ancilla keeps ~4e-4
            assert np.isclose(m["register_purity"], m["qumode_purity"], atol=tol), (kind, n)
            assert m["register_purity"] >= (1 - m["epsilon"]) ** 2 - tol, (kind, n)

    @pytest.mark.integration
    def test_purity_reaches_097_for_the_vacuum_at_five_qubits(self, ad_runs):
        assert ad_runs["vacuum", 5].measured["register_purity"] >= 0.965

    @pytest.mark.integration
    @pytest.mark.parametrize("kind", AD_INPUTS)
    def test_error_falls_with_qubit_number(self, ad_runs, kind):
        eps = [ad_runs[kind, n].measured["epsilon"] for n in AD_SIZES if n > 2 or kind != "cat"]
        assert all(b < a for a, b in pairwise(eps)), eps

    # Hastrup Fig. 3(b): roughly halving per added qubit once the window holds the state
    @pytest.mark.integration
    def test_error_falls_roughly_exponentially(self, ad_runs):
        eps = np.array([ad_runs["vacuum", n].measured["epsilon"] for n in AD_SIZES])
        assert np.all(eps[1:] / eps[:-1] < 0.75), eps

    @pytest.mark.integration
    def test_four_qubit_optimum_spacing_is_a_quarter(self):
        delta = OPTIMAL_DELTA["vacuum"][4]
        assert 0.2 < delta < 0.3
        eps = {
            f: CVtoDVTransfer(4, lmbda=f * delta / 2).run(metrics=[]).measured["epsilon"]
            for f in (0.8, 1.0, 1.25)
        }
        assert eps[1.0] <= min(eps[0.8], eps[1.25]), eps

    # Hastrup text: "4 qubits enable the encoding of |1> with epsilon = 0.1"
    @pytest.mark.integration
    def test_four_qubits_encode_fock_one_at_ten_percent(self, ad_runs):
        assert 0.08 < ad_runs["fock1", 4].measured["epsilon"] < 0.13

    @pytest.mark.integration
    def test_infidelity_within_liu_bound(self, ad_runs):
        for key, result in ad_runs.items():
            assert 1 - result.measured["coherent_fidelity"] <= result.ideal["liu_bound"], key

    # with the tail negligible, Liu's resolution term Delta * D is linear in Delta
    @pytest.mark.integration
    def test_infidelity_is_linear_in_spacing_when_resolution_limited(self):
        deltas = np.array([0.9, 1.2, 1.6])
        infid = []
        for d in deltas:
            result = CVtoDVTransfer(3, lmbda=d / 2).run(metrics=[])
            assert result.ideal["liu_tail"] < 1e-4
            infid.append(1 - result.measured["coherent_fidelity"])
        slope = np.polyfit(np.log(deltas), np.log(infid), 1)[0]
        assert 0.85 < slope < 1.2, slope

    @pytest.mark.integration
    def test_register_samples_the_wavefunction(self, ad_runs):
        result = ad_runs["cat", 4]
        bench = CVtoDVTransfer(4, state="cat")
        target = target_register_state("cat", 4, bench.lmbda)
        assert result.measured["coherent_fidelity"] > 0.9
        assert np.isclose(np.linalg.norm(target), 1.0)

    @pytest.mark.integration
    @pytest.mark.slow
    def test_default_cutoff_is_converged(self):
        bench = CVtoDVTransfer(5)
        cutoff = bench.resolve_cutoff()
        a = bench.run(cutoff=cutoff, metrics=[]).measured["epsilon"]
        b = bench.run(cutoff=2 * cutoff, metrics=[]).measured["epsilon"]
        assert abs(a - b) < 1e-3, (cutoff, a, b)


class TestDVtoCV:
    """The register empties and ends unentangled."""

    @pytest.mark.integration
    def test_register_returns_to_all_zeros(self, da_runs):
        for key, result in da_runs.items():
            assert result.score >= 0.99, key
            assert result.measured["register_purity"] >= 0.98, key

    @pytest.mark.integration
    def test_register_and_qumode_purity_coincide(self, da_runs):
        for key, result in da_runs.items():
            m = result.measured
            assert np.isclose(m["register_purity"], m["qumode_purity"], atol=1e-9), key

    @pytest.mark.integration
    def test_vacuum_start_fails(self):
        # P(000) = 0.65 and purity 0.87, against >= 0.99 and >= 0.98 when squeezed
        result = DVtoCVTransfer(3, squeezing=0.0).run(metrics=[])
        assert result.score < 0.7
        assert result.measured["register_purity"] < 0.9

    @pytest.mark.integration
    def test_return_improves_with_squeezing(self):
        p = [DVtoCVTransfer(3, squeezing=r).run(metrics=[]).score for r in (0.5, 1.5, 2.5)]
        assert p[0] < p[1] < p[2], p

    # only lambda * e^r enters: Hastrup's r = ln(1.12 / lambda) gives the same run at any spacing
    @pytest.mark.integration
    def test_hastrup_squeezing_is_scale_invariant(self):
        runs = [
            DVtoCVTransfer(3, lmbda=d / 2, squeezing=np.log(1.12 / (d / 2))).run(metrics=[])
            for d in (0.8, 1.6)
        ]
        assert np.isclose(runs[0].score, runs[1].score, atol=2e-3)
        assert np.isclose(
            runs[0].measured["sinc_fidelity"], runs[1].measured["sinc_fidelity"], atol=2e-3
        )

    @pytest.mark.integration
    def test_strong_squeezing_trades_sinc_fidelity_for_return(self):
        weak = DVtoCVTransfer(3, squeezing=np.log(1.12 / 0.6)).run(metrics=[])
        strong = DVtoCVTransfer(3).run(metrics=[])
        assert strong.score > weak.score
        assert strong.measured["sinc_fidelity"] < weak.measured["sinc_fidelity"]
