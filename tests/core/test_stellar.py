# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
"""Tests for the stellar-rank estimator.

The estimator is checked against closed-form values from the literature rather
than against itself: Fock states have known exact rank, and the stellar
fidelity of |1> has a known closed form.
"""

import numpy as np
import pytest
from scipy.special import gammaln

from hyqbench.core.metrics.stellar import (
    stellar_fidelity,
    stellar_profile,
    stellar_rank,
    trim,
)

#: f*_0(|1>) = 3*sqrt(3)/(4e), from Hahn et al., arXiv:2410.23721.
F0_FOCK1 = 3 * np.sqrt(3) / (4 * np.e)


def fock(n, dim=16):
    psi = np.zeros(dim, dtype=complex)
    psi[n] = 1.0
    return psi


class TestKnownRanks:
    @pytest.mark.parametrize("n", [0, 1, 2, 3])
    def test_fock_state_rank_is_its_photon_number(self, n):
        """The Fock state |n> has stellar rank exactly n."""
        rank, converged = stellar_rank(fock(n), epsilon=0.01)
        assert converged
        assert rank == n

    def test_vacuum_is_gaussian(self):
        """Gaussian states have rank 0, and vacuum is the simplest one."""
        assert stellar_rank(fock(0), epsilon=1e-6)[0] == 0

    def test_coherent_state_is_gaussian(self):
        """A displaced vacuum is still Gaussian, so still rank 0."""
        dim, alpha = 24, 1.2
        n = np.arange(dim)
        psi = np.exp(-(alpha**2) / 2 + n * np.log(alpha) - 0.5 * gammaln(n + 1))
        psi = psi.astype(complex) / np.linalg.norm(psi)
        assert stellar_rank(psi, epsilon=1e-3)[0] == 0


class TestStellarFidelity:
    def test_f0_of_fock1_matches_closed_form(self):
        """f*_0(|1>) = 3*sqrt(3)/(4e) ~ 0.4779 (Hahn et al., arXiv:2410.23721)."""
        f, _params = stellar_fidelity(fock(1), 0, n_starts=8)
        assert f == pytest.approx(F0_FOCK1, abs=2e-3)

    def test_epsilon_above_the_closed_form_threshold_drops_the_rank(self):
        """|1> has approximate rank 0 once eps exceeds 1 - 3*sqrt(3)/(4e)."""
        threshold = 1 - F0_FOCK1
        assert stellar_rank(fock(1), epsilon=threshold + 0.05)[0] == 0
        assert stellar_rank(fock(1), epsilon=threshold - 0.05)[0] == 1

    def test_profile_is_non_decreasing(self):
        """A wider photon-number projector cannot do worse."""
        profile = stellar_profile(fock(2), 5)
        assert np.all(np.diff(profile) >= -1e-9)

    def test_profile_reaches_one_at_the_true_rank(self):
        profile = stellar_profile(fock(2), 4)
        assert profile[2] == pytest.approx(1.0, abs=1e-3)

    def test_fidelity_never_exceeds_one(self):
        for n in (0, 1, 2):
            f, _ = stellar_fidelity(fock(n), 3)
            assert f <= 1.0 + 1e-12

    def test_is_deterministic(self):
        """A golden-angle start schedule, not random restarts, so runs repeat."""
        first = stellar_fidelity(fock(2), 1)[0]
        second = stellar_fidelity(fock(2), 1)[0]
        assert first == second


class TestTrim:
    def test_drops_empty_tail(self):
        psi = fock(1, dim=256)
        assert trim(psi).shape[0] < 256

    def test_keeps_normalization(self):
        psi = fock(3, dim=128)
        assert np.linalg.norm(trim(psi)) == pytest.approx(1.0)

    def test_preserves_the_rank_it_trims_for(self):
        """Trimming is an optimization; it must not change the answer."""
        psi = fock(2, dim=128)
        assert stellar_rank(psi, epsilon=0.01)[0] == 2

    def test_never_trims_below_the_support(self):
        psi = np.zeros(64, dtype=complex)
        psi[10] = 1.0
        assert trim(psi).shape[0] > 10
