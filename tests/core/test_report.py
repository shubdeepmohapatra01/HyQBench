# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
"""Tests for the report and plotting layer."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hyqbench
from hyqbench.core.report import (
    radar_plot,
    summary_table,
    to_csv,
    to_json,
    wigner_plot,
)


@pytest.fixture
def results():
    return hyqbench.run_suite([hyqbench.get_benchmark("cat_state", a) for a in (3, 4)])


class TestSerialization:
    def test_json_round_trips(self, results):
        import json

        payload = json.loads(to_json(results))
        assert len(payload) == 2
        assert payload[0]["spec"]["name"] == "cat_state"

    def test_csv_has_one_row_per_run(self, results):
        lines = [row for row in to_csv(results).splitlines() if row.strip()]
        assert len(lines) == 3  # header + 2 runs

    def test_csv_flattens_nested_metrics(self):
        results = hyqbench.run_suite(
            [hyqbench.get_benchmark("cat_state", 4)], metrics=("connectivity",)
        )
        assert "connectivity.qubit_qumode" in to_csv(results).splitlines()[0]

    def test_summary_table_flags_invalid_runs(self):
        bad = [hyqbench.get_benchmark("cat_state", 6).run(cutoff=16)]
        table = summary_table(bad)
        assert "NO" in table
        assert "flagged invalid" in table

    def test_summary_table_handles_no_results(self):
        assert "No results" in summary_table([])


class TestRadarPlot:
    def test_draws_one_series_per_result(self, results):
        ax = radar_plot(results, keys=("depth", "total_gates", "hybrid_gates"))
        assert len(ax.lines) == 2
        plt.close("all")

    def test_excludes_invalid_runs_by_default(self):
        mixed = [
            hyqbench.get_benchmark("cat_state", 4).run(),
            hyqbench.get_benchmark("cat_state", 6).run(cutoff=16),
        ]
        ax = radar_plot(mixed, keys=("depth", "total_gates"))
        assert len(ax.lines) == 1
        plt.close("all")

    def test_refuses_when_nothing_is_valid(self):
        bad = [hyqbench.get_benchmark("cat_state", 6).run(cutoff=16)]
        with pytest.raises(ValueError, match="No valid results"):
            radar_plot(bad, keys=("depth",))


class TestWignerPlot:
    @pytest.mark.parametrize("name,size", [("cat_state", 3), ("gkp_state", 3)])
    def test_colour_limits_are_symmetric_about_zero(self, name, size):
        """W = 0 must land on the diverging colormap's neutral midpoint, or a
        small positive region reads as negative."""
        bench = hyqbench.get_benchmark(name, size)
        ax = wigner_plot(bench, cutoff=64)
        low, high = ax.collections[0].get_clim()
        assert low == pytest.approx(-high)
        plt.close("all")

    @pytest.mark.parametrize("name,size", [("cat_state", 3), ("gkp_state", 3)])
    def test_state_has_negative_regions(self, name, size):
        """Both benchmarks prepare non-classical states, so W must go negative."""
        bench = hyqbench.get_benchmark(name, size)
        ax = wigner_plot(bench, cutoff=64)
        assert float(np.min(ax.collections[0].get_array())) < 0
        plt.close("all")

    def test_accepts_an_existing_axes(self):
        _fig, ax = plt.subplots()
        bench = hyqbench.get_benchmark("cat_state", 3)
        assert wigner_plot(bench, cutoff=32, ax=ax, colorbar=False) is ax
        plt.close("all")

    def test_axes_are_labelled_for_phase_space(self):
        ax = wigner_plot(hyqbench.get_benchmark("cat_state", 3), cutoff=32)
        assert ax.get_xlabel() == "x"
        assert ax.get_ylabel() == "p"
        plt.close("all")


def _plotted(ax, points):
    """Return (axis, W) as drawn: pcolormesh with nearest shading pads half a cell."""
    w = np.asarray(ax.collections[0].get_array()).reshape(points, points)
    lo, hi = ax.get_xlim()
    cell = (hi - lo) / points
    return lo + cell * (np.arange(points) + 0.5), w


class TestWignerAxes:
    """`axes="alpha"` plots against (Re alpha, Im alpha); the default is (x, p)."""

    POINTS = 301

    def _lobe(self, axes):
        bench = hyqbench.get_benchmark("cat_state", 3)
        ax = wigner_plot(bench, cutoff=64, points=self.POINTS, axes=axes, colorbar=False)
        axis, w = _plotted(ax, self.POINTS)
        row = w[np.argmin(np.abs(axis))]  # the p = 0 (Im alpha = 0) row
        # Skip the central fringes: a cat's W(0) = 1/pi is twice a lobe's peak.
        right = axis > 1.5
        plt.close("all")
        return float(axis[right][np.argmax(row[right])])

    def test_cat_lobes_sit_at_alpha_in_alpha_axes(self):
        assert self._lobe("alpha") == pytest.approx(3.0, abs=0.1)

    def test_cat_lobes_sit_at_sqrt2_alpha_in_quadrature_axes(self):
        """hybridlane's x = (a + a^dag)/sqrt(2), so |alpha> is centred at sqrt(2) alpha."""
        assert self._lobe("quadrature") == pytest.approx(3.0 * np.sqrt(2), abs=0.1)

    @pytest.mark.parametrize("axes", ["quadrature", "alpha"])
    def test_plotted_density_integrates_to_one(self, axes):
        bench = hyqbench.get_benchmark("cat_state", 3)
        ax = wigner_plot(bench, cutoff=64, points=self.POINTS, axes=axes, colorbar=False)
        axis, w = _plotted(ax, self.POINTS)
        plt.close("all")
        assert float(np.sum(w) * (axis[1] - axis[0]) ** 2) == pytest.approx(1.0, abs=1e-3)

    def test_alpha_axes_match_qutip_g2(self):
        """QuTiP's g = 2 convention is exactly the (Re alpha, Im alpha) plane."""
        qutip = pytest.importorskip("qutip")
        from hyqbench.core import MetricContext

        bench = hyqbench.get_benchmark("cat_state", 2)
        ax = wigner_plot(bench, cutoff=64, points=self.POINTS, axes="alpha", colorbar=False)
        axis, w = _plotted(ax, self.POINTS)
        plt.close("all")
        ctx = MetricContext(bench, cutoff=64)
        rho = ctx.density_matrix(next(iter(ctx.qumode_wires)))
        ref = np.asarray(qutip.wigner(qutip.Qobj(rho), axis, axis, g=2))
        assert np.max(np.abs(w - ref)) < 1e-3 * np.max(np.abs(ref))

    def test_labels_follow_the_axes(self):
        ax = wigner_plot(hyqbench.get_benchmark("cat_state", 3), cutoff=32, axes="alpha")
        assert "Re" in ax.get_xlabel()
        assert "Im" in ax.get_ylabel()
        plt.close("all")

    def test_unknown_axes_is_rejected(self):
        with pytest.raises(ValueError, match="axes must be one of"):
            wigner_plot(hyqbench.get_benchmark("cat_state", 3), cutoff=32, axes="polar")


class TestDrawMpl:
    """Benchmark.draw_mpl wraps hybridlane.draw_mpl at three expansion levels."""

    @staticmethod
    def _labels(ax):
        return " ".join(t.get_text() for t in ax.texts)

    @pytest.mark.parametrize("name,size", [("cat_state", 3), ("gkp_state", 2)])
    @pytest.mark.parametrize("expansion", [0, 1, None])
    def test_returns_a_figure(self, name, size, expansion):
        fig, ax = hyqbench.get_benchmark(name, size).draw_mpl(expansion=expansion)
        assert ax.figure is fig
        assert self._labels(ax)
        plt.close("all")

    def test_logical_level_shows_the_protocol_as_one_gate(self):
        _fig, ax = hyqbench.get_benchmark("gkp_state", 2).draw_mpl(expansion=0)
        assert "GKP" in self._labels(ax)
        plt.close("all")

    def test_one_expansion_shows_the_rounds(self):
        """One step down: squeezing, then xCD and the unentangling gadget per round."""
        _fig, ax = hyqbench.get_benchmark("gkp_state", 2).draw_mpl(expansion=1)
        labels = self._labels(ax)
        assert labels.count("xCD") == 2
        assert labels.count("GaussianControlledRotation") == 2
        plt.close("all")
