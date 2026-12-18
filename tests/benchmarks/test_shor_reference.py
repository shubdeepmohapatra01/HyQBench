# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Tests for the position-space reference simulator.

This simulator exists to check the hybridlane circuit, so it has to be
checked against something else in turn: here, the closed-form action the
paper specifies for each gate, plus the exact error model its own
imperfection implies. The sharpest tests are the ones that predict the
*deviation* rather than tolerating it --- at peak width :math:`\Delta` an LSB
extraction has fidelity :math:`k = (1 + e^{-\pi^2\Delta^2/4})/2`, so after
:math:`V_\alpha` mode B sits at :math:`k\alpha y + (1-k)y`, and that is what
gets asserted.
"""

import numpy as np
import pytest

from hyqbench.benchmarks.shor import lsb_kickback, pseudomodular_power
from hyqbench.benchmarks.shor_reference import (
    Grid,
    ReferenceCircuit,
    comb_wavefunction,
    gaussian_wavefunction,
)


def wide_grid(n=256, dx=0.05):
    """A grid spanning ~13 units, enough for the small register tests."""
    return Grid(n, dx)


class TestGrid:
    def test_conjugate_spacing(self):
        g = Grid(128, 0.05)
        assert g.dx * g.dp == pytest.approx(2 * np.pi / g.n)
        assert g.span == pytest.approx(128 * 0.05)

    def test_rejects_odd_size(self):
        with pytest.raises(ValueError, match="even"):
            Grid(127, 0.05)

    def test_dft_is_unitary(self):
        g = Grid(64, 0.1)
        assert np.abs(g.dft @ g.dft.conj().T - np.eye(64)).max() < 1e-12

    @pytest.mark.parametrize("gate", ["multiply", "translate", "rotation"])
    def test_gates_are_unitary(self, gate):
        g = Grid(128, 0.08)
        matrix = {
            "multiply": lambda: g.multiply(2.0),
            "translate": lambda: g.translate(1.0),
            "rotation": lambda: g.rotation(np.pi / 2),
        }[gate]()
        assert np.abs(matrix @ matrix.conj().T - np.eye(128)).max() < 1e-9


class TestWavefunctions:
    @pytest.mark.parametrize("delta", [0.1, 0.3, 0.5])
    @pytest.mark.parametrize("center", [0.0, 1.0, 2.0])
    def test_gaussian_has_the_paper_s_moments(self, delta, center):
        r"""Variance :math:`\Delta^2/2`, as in Section 2.1."""
        g = wide_grid()
        psi = gaussian_wavefunction(g, delta, center)
        density = np.abs(psi) ** 2
        mean = density @ g.x
        var = density @ (g.x - mean) ** 2
        assert mean == pytest.approx(center, abs=1e-9)
        assert var == pytest.approx(delta**2 / 2, rel=1e-6)

    def test_comb_peaks_on_the_integers(self):
        """The paper's convention: spacing 1, not the usual sqrt(2 pi)."""
        g = wide_grid()
        psi = np.abs(comb_wavefunction(g, kappa=0.3, delta=0.1)) ** 2
        local_max = (psi > np.roll(psi, 1)) & (psi > np.roll(psi, -1))
        peaks = g.x[local_max & (psi > 0.01 * psi.max())]
        assert peaks == pytest.approx(np.round(peaks), abs=1e-9)

    def test_comb_spacing_scales(self):
        """Mode B's N-spaced comb is M_N applied to the integer one."""
        g = Grid(512, 0.05)
        psi = np.abs(comb_wavefunction(g, kappa=0.3, delta=0.1, spacing=3.0)) ** 2
        local_max = (psi > np.roll(psi, 1)) & (psi > np.roll(psi, -1))
        peaks = np.sort(g.x[local_max & (psi > 0.01 * psi.max())])
        assert np.diff(peaks) == pytest.approx(3.0, abs=1e-6)

    def test_window_restricts_support(self):
        r"""The paper's :math:`\Pi_{[-1/2,\,2R-1/2]}` projection."""
        g = wide_grid()
        psi = comb_wavefunction(g, 0.5, 0.2, center=2.0, window=(-0.5, 3.5))
        assert np.all(np.abs(psi[(g.x < -0.5) | (g.x > 3.5)]) == 0)
        assert np.sum(np.abs(psi) ** 2) == pytest.approx(1.0)


class TestReferenceCircuit:
    @staticmethod
    def build(x0, y0, z0, delta_a=0.1, delta_b=0.3, delta_c=0.05):
        g = wide_grid()
        circuit = ReferenceCircuit(g, g, g)
        circuit.set_product(
            gaussian_wavefunction(g, delta_a, x0),
            gaussian_wavefunction(g, delta_b, y0),
            gaussian_wavefunction(g, delta_c, z0),
        )
        return circuit

    def test_product_state_is_normalized(self):
        assert self.build(1, 1, 0).norm() == pytest.approx(1.0)

    @pytest.mark.parametrize("z", [0, 1, 2, 3])
    def test_extract_lsb_matches_the_closed_form_fidelity(self, z):
        delta = 0.1
        circuit = self.build(z, 1, 0, delta_a=delta)
        circuit.extract_lsb("A")
        expected = (1 + (1 if z % 2 else -1) * lsb_kickback(delta)) / 2
        assert circuit.qubit_populations()[1] == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize("x0", [0, 1, 2, 3])
    def test_v_alpha_register_map(self, x0):
        r"""Eq. 15, with the deviation predicted rather than tolerated.

        The wrong branch of each LSB extraction takes the other value, so
        mode B ends at :math:`k\alpha y + (1-k)y` for kickback fidelity
        :math:`k` -- an exact prediction, and a much sharper test than
        asserting :math:`\alpha^{x_0} y` to a loose tolerance.
        """
        alpha, y0, delta_a = 4.0, 1.0, 0.1
        circuit = self.build(x0, y0, 0, delta_a=delta_a)
        circuit.v_alpha(alpha)

        k = (1 + lsb_kickback(delta_a)) / 2
        right, wrong = x0 % 2, 1 - x0 % 2
        assert circuit.position_moments("B")[0] == pytest.approx(
            k * alpha**right * y0 + (1 - k) * alpha**wrong * y0, rel=5e-3
        )
        assert circuit.position_moments("A")[0] == pytest.approx(
            k * (x0 - right) / 2 + (1 - k) * (x0 - wrong) / 2, abs=5e-3
        )

    def test_v_alpha_adjoint_inverts(self):
        circuit = self.build(2, 1, 0)
        before = circuit.state.copy()
        circuit.v_alpha(4.0)
        circuit.v_alpha_adjoint(4.0)
        assert np.abs(circuit.state - before).max() < 1e-8

    @pytest.mark.parametrize("x0", [0, 1, 2, 3])
    def test_v_anm_multiplies_by_the_pseudomodular_power(self, x0):
        """The whole point of V_{a,N,m}, at the squeezing where it is clean."""
        a, N, m, y0 = 4, 15, 2, 1.0
        circuit = self.build(x0, y0, 0, delta_a=0.08, delta_b=0.2, delta_c=0.02)
        circuit.v_anm(a, N, m)
        expected = pseudomodular_power(a, N, m, x0) * y0
        assert circuit.position_moments("B")[0] == pytest.approx(expected, rel=0.12)
        # Modes A and C are restored, which is what the V_1^dagger tail is for.
        # The tolerance is loose on purpose: eight LSB extractions at
        # delta = 0.08 leak ~1% each into the wrong branch, and a wrong bit
        # in mode A is amplified by the tail's M_2 doublings, so a drift of
        # ~0.2 in <x> is the error model working as predicted, not a fault.
        assert circuit.position_moments("A")[0] == pytest.approx(x0, abs=0.3)
        assert circuit.position_moments("C")[0] == pytest.approx(0.0, abs=0.3)

    def test_edge_weight_catches_a_too_small_window(self):
        """The guard: grid gates stay unitary, so the norm never reveals this."""
        narrow = Grid(64, 0.05)  # spans only +-1.6
        circuit = ReferenceCircuit(narrow, narrow, narrow)
        circuit.set_product(
            gaussian_wavefunction(narrow, 0.3, 1.4),
            gaussian_wavefunction(narrow, 0.3, 0.0),
            gaussian_wavefunction(narrow, 0.3, 0.0),
        )
        assert circuit.norm() == pytest.approx(1.0)
        assert circuit.edge_weight("A") > 1e-3

    def test_momentum_density_resolves_off_grid(self):
        """Reading p(w) off the density matrix decouples dw from the span."""
        circuit = self.build(1, 1, 0)
        w = np.linspace(-0.2, 0.2, 401)
        density = circuit.momentum_density_at(w)
        assert np.trapezoid(density, w) == pytest.approx(1.0, rel=1e-9)
        assert density.argmax() == pytest.approx(200, abs=2)
