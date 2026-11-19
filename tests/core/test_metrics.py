# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
"""Tests for the metric interface and the structural metrics."""

import pytest

import hyqbench
from hyqbench.core import MetricContext
from hyqbench.core.metrics import (
    Metric,
    MetricSpec,
    compute,
    get_metric_class,
    list_metrics,
    register_metric,
    structural_metrics,
)


@pytest.fixture
def bench():
    return hyqbench.get_benchmark("cat_state", size=4)


class TestMetricRegistry:
    def test_builtin_metrics_are_registered(self):
        names = list_metrics()
        for expected in ("num_qubits", "depth", "wigner_negativity", "stellar_rank"):
            assert expected in names

    def test_structural_metrics_need_no_simulation(self):
        """Anything in this set must be computable from the tape alone."""
        for name in structural_metrics():
            assert get_metric_class(name).spec.needs <= {"tape"}

    def test_cv_metrics_declare_their_need(self):
        assert "density_matrix" in get_metric_class("wigner_negativity").spec.needs

    def test_duplicate_metric_name_is_rejected(self):
        with pytest.raises(ValueError, match="already registered"):

            @register_metric
            class Clashing(Metric):
                spec = MetricSpec(name="depth")

                def compute(self, ctx):  # noqa: ARG002
                    return 0

    def test_a_third_party_metric_can_be_registered_and_used(self, bench):
        """The interface is open: anyone can add a metric without edits here."""

        @register_metric
        class GatesPerQumode(Metric):
            spec = MetricSpec(name="_test_gates_per_qumode", needs=frozenset({"tape"}))

            def compute(self, ctx):
                return len(ctx.native_tape.operations) / max(len(ctx.qumode_wires), 1)

        assert compute(bench, ["_test_gates_per_qumode"])["_test_gates_per_qumode"] == 8.0


class TestStructuralMetrics:
    def test_counts_the_decomposed_circuit_not_the_logical_one(self, bench):
        """The logical tape is one custom gate; the report must show its expansion."""
        assert len(bench.circuit().operations) == 1
        assert bench.features()["total_gates"] == 8

    def test_register_sizes(self, bench):
        features = bench.features()
        assert features["num_qubits"] == 1
        assert features["num_qumodes"] == 1

    def test_hybrid_gates_are_the_conditional_displacements(self, bench):
        assert bench.features()["hybrid_gates"] == 2

    def test_hybrid_ratio_is_a_fraction(self, bench):
        ratio = compute(bench, ["hybrid_ratio"])["hybrid_ratio"]
        assert ratio == pytest.approx(2 / 8)

    def test_connectivity_is_split_by_sector(self, bench):
        conn = compute(bench, ["connectivity"])["connectivity"]
        assert conn["qubit_qumode"] == 1
        assert conn["qumode_qumode"] == 0

    def test_defaults_cost_no_simulation(self, bench):
        """A structural-only pass must never touch the device."""
        ctx = MetricContext(bench)
        compute(bench, structural_metrics(), ctx=ctx)
        assert "state" not in ctx.__dict__
        assert ctx._dm_cache == {}
