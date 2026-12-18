"""Metrics restored from HyQBench v1 (arXiv:2603.04398, Table 2 and Sec. 6).

v1 reported truncation cost, max gates per layer and entangling gates split
by sector. These tests pin their definitions on the cat state, whose circuit
is small enough to count by hand: one qubit, one qumode, six single-qubit
rotations and two conditional displacements, all in series.
"""

import pytest

import hyqbench
from hyqbench.core.metrics import get_metric_class, list_metrics, structural_metrics

NEW = ("truncation_cost", "max_gates_per_layer", "entangling_by_sector")


def _metrics(alpha, names, **kwargs):
    return hyqbench.get_benchmark("cat_state", alpha).run(metrics=names, **kwargs).metrics


class TestRegistration:
    def test_all_three_are_registered(self):
        for name in NEW:
            assert name in list_metrics()

    def test_structural_ones_need_no_simulation(self):
        assert {"max_gates_per_layer", "entangling_by_sector"} <= set(structural_metrics())

    def test_truncation_cost_needs_the_state(self):
        assert "density_matrix" in get_metric_class("truncation_cost").spec.needs


class TestStructural:
    def test_cat_state_is_fully_serial(self):
        """One qubit and one qumode share every gate, so no layer holds two."""
        assert _metrics(3, ["max_gates_per_layer"])["max_gates_per_layer"] == 1

    def test_cat_state_entangles_only_across_sectors(self):
        """Both multi-wire gates are conditional displacements (qubit-qumode)."""
        by_sector = _metrics(3, ["entangling_by_sector"])["entangling_by_sector"]
        assert by_sector == {"qubit_qubit": 0, "qubit_qumode": 2, "qumode_qumode": 0}

    def test_sector_split_sums_to_the_total(self):
        m = _metrics(3, ["entangling_by_sector", "entangling_gates"])
        assert sum(m["entangling_by_sector"].values()) == m["entangling_gates"]


class TestTruncationCost:
    def test_negligible_when_the_cutoff_is_generous(self):
        """<N> = alpha^2 = 9 sits far below a 256-level truncation."""
        assert _metrics(3, ["truncation_cost"])["truncation_cost"] < 1e-8

    def test_large_when_the_cutoff_starves_the_state(self):
        """<N> = 16 against a 16-level truncation leaves weight at the ceiling."""
        cost = _metrics(4, ["truncation_cost"], cutoff=16)["truncation_cost"]
        assert cost > 0.1

    def test_falls_as_the_cutoff_grows(self):
        costs = [
            _metrics(4, ["truncation_cost"], cutoff=c)["truncation_cost"] for c in (16, 32, 64)
        ]
        assert costs[0] > costs[1] > costs[2]

    @pytest.mark.parametrize("n_tail", [1, 5, 10])
    def test_bounded(self, n_tail):
        cls = get_metric_class("truncation_cost")
        assert cls(n_tail=n_tail).n_tail == n_tail
        cost = _metrics(4, ["truncation_cost"], cutoff=16)["truncation_cost"]
        assert 0.0 <= cost <= 1.0
