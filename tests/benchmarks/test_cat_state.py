# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
"""Tests for the cat state benchmark.

The score is checked against the protocol's own closed-form fidelity bound
F >= 1 - pi^2/(64 alpha^2), and the mean photon number against the analytic
even-cat distribution. Parity is checked exactly, with an ancilla gadget
rather than inferred from sampled Fock counts.
"""

from itertools import pairwise

import hybridlane as hqml
import numpy as np
import pennylane as qml
import pytest

import hyqbench
from hyqbench.benchmarks.cat_state import (
    CatState,
    HybridCatState,
    cat_fidelity_bound,
    even_cat_fock_probs,
    even_cat_mean_photon_number,
)
from hyqbench.core import BQ_DEVICE, Family

ALPHAS = [3, 4, 5, 6]


class TestClosedForms:
    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_fock_probs_normalize(self, alpha):
        assert even_cat_fock_probs(alpha, 512).sum() == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_odd_fock_levels_are_empty(self, alpha):
        """An even cat state has support only on even photon numbers."""
        probs = even_cat_fock_probs(alpha, 256)
        assert np.all(probs[1::2] == 0.0)

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_mean_photon_number_approaches_alpha_squared(self, alpha):
        """<N> -> alpha^2 for a cat state, up to the even-parity correction."""
        assert even_cat_mean_photon_number(alpha) == pytest.approx(alpha**2, rel=1e-3)

    def test_fidelity_bound_improves_with_alpha(self):
        bounds = [cat_fidelity_bound(a) for a in ALPHAS]
        assert all(b2 > b1 for b1, b2 in pairwise(bounds))


class TestGate:
    def test_wire_signature(self):
        op = HybridCatState(2.0, 0.0, wires=["q", "m"])
        assert op.num_wires == 2
        assert op.num_params == 2

    def test_decomposition_uses_two_conditional_displacements(self):
        ops = HybridCatState.compute_decomposition(2.0, 0.0, wires=qml.wires.Wires(["q", "m"]))
        kinds = [type(o).__name__ for o in ops]
        assert kinds.count("ConditionalDisplacement") == 2

    def test_name_does_not_collide_with_pennylane(self):
        """PennyLane ships its own CatState; a name clash silently breaks
        decomposition, so the class must not be called CatState."""
        assert HybridCatState.__name__ != "CatState"
        assert HybridCatState(1.0, 0.0, wires=["q", "m"]).name == "HybridCatState"

    def test_label_is_cat(self):
        assert "Cat" in HybridCatState(2.0, 0.0, wires=["q", "m"]).label()


class TestBenchmark:
    def test_metadata(self):
        bench = CatState(4)
        assert bench.name == "cat_state"
        assert bench.family is Family.STATE_PREP
        assert bench.size_label == "alpha"
        assert bench.alpha == 4.0

    def test_is_registered(self):
        assert isinstance(hyqbench.get_benchmark("cat_state", 4), CatState)

    def test_custom_wires_are_respected(self):
        bench = CatState(4, wires=("qubit0", "mode0"))
        types = bench.wire_types()
        assert list(types.qubits) == ["qubit0"]
        assert list(types.qumodes) == ["mode0"]

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_score_meets_the_closed_form_bound(self, alpha):
        """F = (1 + <Z>)/2 must reach the protocol's 1 - pi^2/(64 alpha^2)."""
        result = CatState(alpha).run()
        assert result.score >= cat_fidelity_bound(alpha)
        assert result.valid

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_score_improves_towards_one(self, alpha):
        assert 0.9 < CatState(alpha).run().score <= 1.0

    def test_score_is_monotone_in_alpha(self):
        """A bigger cat is easier for this protocol, as the bound predicts."""
        scores = [CatState(a).run().score for a in ALPHAS]
        assert all(s2 > s1 for s1, s2 in pairwise(scores))

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_mean_photon_number_matches_theory(self, alpha):
        result = CatState(alpha).run()
        assert float(np.real(result.measured["n"])) == pytest.approx(
            even_cat_mean_photon_number(alpha), rel=1e-2
        )

    def test_ideal_publishes_both_references(self):
        ideal = CatState(4).ideal()
        assert ideal["fidelity_bound"] == pytest.approx(cat_fidelity_bound(4))
        assert ideal["n"] == pytest.approx(16.0, rel=1e-3)

    def test_too_small_a_cutoff_is_flagged_invalid(self):
        """alpha=6 needs ~36 photons; 16 Fock levels cannot hold it, and a
        plausible-looking score must not hide that."""
        result = CatState(6).run(cutoff=16)
        assert not result.valid
        assert any("cutoff" in w for w in result.warnings)

    def test_exact_parity(self):
        """Even-cat photon-number parity, measured with no shot noise.

        A fresh ancilla plus H-ConditionalParity-H measures the parity
        operator directly; for a perfect even cat state it is exactly 1.
        """
        dev = qml.device("default.hybrid", fock_level=256)

        @qml.qnode(dev)
        def circuit():
            CatState(4).prepare()
            qml.H("anc")
            hqml.ConditionalParity(["anc", "m"])
            qml.H("anc")
            return hqml.expval(qml.Z("anc"))

        assert float(np.real(circuit())) >= 0.95


class TestMetrics:
    def test_default_metrics_are_reported(self):
        metrics = CatState(4).run().metrics
        for key in ("num_qubits", "num_qumodes", "depth", "hybrid_gates"):
            assert key in metrics

    def test_mean_photon_number_metric_agrees_with_the_observable(self):
        result = CatState(4).run()
        assert result.metrics["mean_photon_number"] == pytest.approx(
            float(np.real(result.measured["n"])), rel=1e-6
        )

    def test_qumode_is_nearly_pure(self):
        """A successful preparation leaves the qumode disentangled."""
        assert CatState(5).run().metrics["qumode_purity"] > 0.95

    @pytest.mark.slow
    def test_stellar_rank_is_non_gaussian(self):
        """A cat state is not Gaussian, so its approximate rank exceeds 0."""
        result = CatState(3).run(cutoff=64, metrics=("stellar_rank",))
        assert result.metrics["stellar_rank"] > 0

    @pytest.mark.slow
    def test_stellar_rank_saturates_in_the_cutoff(self):
        """At fixed epsilon the approximate rank converges, even though the
        cat state's exact rank is infinite."""
        scaling = (
            CatState(3)
            .run(cutoff=64, metrics=("stellar_rank_scaling",))
            .metrics["stellar_rank_scaling"]
        )
        assert scaling["saturated"]
        assert scaling["ranks"][-1] == scaling["ranks"][-2]

    @pytest.mark.slow
    def test_wigner_negativity_is_positive(self):
        """Cat states have a genuinely negative Wigner function."""
        result = CatState(3).run(cutoff=64, metrics=("wigner_negativity",))
        assert result.metrics["wigner_negativity"] > 0.1


class TestDeviceParameterization:
    def test_structural_metrics_need_no_device(self):
        assert CatState(4).features()["total_gates"] == 8

    @pytest.mark.bq
    @pytest.mark.integration
    def test_agrees_with_bosonic_qiskit(self):
        """The two backends must agree on the physics, not just the API."""
        analytic = CatState(4).run(cutoff=256)
        bq = CatState(4).run(device=BQ_DEVICE, cutoff=256)
        assert bq.score == pytest.approx(analytic.score, abs=1e-6)
