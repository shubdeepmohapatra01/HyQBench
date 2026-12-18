"""Tests for the ECD-VQE knapsack benchmark (Sandia instances, stored parameters).

The parameters were optimized on Bosonic Qiskit in the Sandia study; the
benchmark re-evaluates them on hybridlane's own simulator. So the checks are:
the QUBO and its encoding reproduce the study's optima, the stored parameters
reproduce the study's energies, and the score separates a solved instance from
an unsolved one.
"""

from pathlib import Path

import numpy as np
import pytest

import hyqbench
from hyqbench.benchmarks.ecd_vqe import (
    CONFINEMENT_PENALTY,
    DEFAULT_INSTANCE,
    INSTANCES,
    ECDKnapsackVQE,
)
from hyqbench.benchmarks.ecd_vqe_params import PARAMS, STORED_CONFINEMENT, STORED_ENERGY

DATA = Path(__file__).resolve().parents[2] / "data" / "ecd_vqe"

# The study's documented optima: (H_opt, target |q, m0, m1>, items)
SANDIA_OPTIMA = {
    "knapsack3": (-7.0, (0, 1, 0), (1, 0, 0)),
    "knapsack4a": (-10.0, (1, 3, 2), (1, 1, 0, 1)),
    "knapsack4b": (-9.0, (1, 1, 1), (1, 0, 0, 1)),
}
NAMES = tuple(INSTANCES)


def bench(name):
    return ECDKnapsackVQE(INSTANCES[name].n_items, instance=name)


@pytest.fixture(scope="module")
def runs():
    return {name: bench(name).run(metrics=[]) for name in NAMES}


class TestProblem:
    @pytest.mark.unit
    @pytest.mark.parametrize("name", NAMES)
    def test_brute_force_optimum_matches_the_study(self, name):
        h_opt, target, items = SANDIA_OPTIMA[name]
        opt = INSTANCES[name].optimum
        assert opt["h_opt"] == h_opt and opt["target"] == target and opt["items"] == items

    @pytest.mark.unit
    @pytest.mark.parametrize("name", NAMES)
    def test_optimum_fills_capacity_with_its_slack(self, name):
        inst = INSTANCES[name]
        opt = inst.optimum
        _, y = inst.decode(*opt["target"])
        slack = sum(2**j * b for j, b in enumerate(y))
        assert opt["weight"] + slack == inst.capacity
        assert opt["h_opt"] == -opt["value"]

    @pytest.mark.unit
    def test_decoding_layout(self):
        inst = INSTANCES["knapsack4b"]  # 3 item bits on m0, 1 on the qubit, 3 slack bits on m1
        x, y = inst.decode(1, 0b101, 0b011)
        assert x == [1, 0, 1, 1] and y == [1, 1, 0]

    @pytest.mark.unit
    @pytest.mark.parametrize("name", NAMES)
    def test_cost_diagonal(self, name):
        inst = INSTANCES[name]
        h, in_window, feasible = inst.cost_diagonal(16)
        p0, p1 = inst.window
        assert in_window.sum() == 2 * p0 * p1
        for q, n0, n1 in [(0, 0, 0), (1, p0 - 1, p1 - 1), inst.optimum["target"]]:
            assert h[q, n0, n1] == pytest.approx(float(inst.qubo(*inst.decode(q, n0, n1))))
        # outside the window: no QUBO cost, only the confinement penalty
        assert h[0, p0, 0] == pytest.approx(CONFINEMENT_PENALTY)
        assert np.all(h[~in_window] > 0)
        assert np.all(~feasible[~in_window])


class TestStoredParameters:
    @pytest.mark.unit
    @pytest.mark.parametrize("name", NAMES)
    def test_embedded_parameters_match_the_data_files(self, name):
        stored = np.load(DATA / f"{name}.npz")
        assert np.array_equal(np.asarray(PARAMS[name]).ravel(), stored["params"])
        assert STORED_ENERGY[name] == float(stored["energy"])

    @pytest.mark.integration
    @pytest.mark.parametrize("name", NAMES)
    def test_reproduces_the_stored_energy(self, runs, name):
        m = runs[name].measured
        assert m["energy"] == pytest.approx(STORED_ENERGY[name], abs=1e-6)
        assert m["confinement"] == pytest.approx(STORED_CONFINEMENT[name], abs=1e-6)

    @pytest.mark.integration
    def test_scores(self, runs):
        assert runs["knapsack3"].score == pytest.approx(0.9837, abs=1e-3)
        assert runs["knapsack4b"].score == pytest.approx(0.9960, abs=1e-3)
        assert runs["knapsack4a"].score == pytest.approx(0.4394, abs=1e-3)

    @pytest.mark.integration
    @pytest.mark.parametrize("name", NAMES)
    def test_consistency(self, runs, name):
        m, opt = runs[name].measured, INSTANCES[name].optimum
        assert m["energy"] >= opt["h_opt"]
        assert m["p_optimal"] <= m["p_optimal_items"] <= m["p_feasible"] <= m["confinement"] <= 1.0
        assert m["energy_ratio"] == pytest.approx(m["energy"] / opt["h_opt"])

    # knapsack4a finds the right items but not the right slack
    @pytest.mark.integration
    def test_knapsack4a_fails_on_the_slack_not_the_items(self, runs):
        m = runs["knapsack4a"].measured
        assert m["p_optimal"] < 0.5 < 0.9 < m["p_optimal_items"]

    @pytest.mark.integration
    def test_random_parameters_score_poorly(self):
        rng = np.random.default_rng(0)
        params = rng.uniform(0, 1, size=(4, 8))
        result = ECDKnapsackVQE(3, params=params).run(metrics=[])
        assert result.score < 0.3

    @pytest.mark.integration
    def test_stored_cutoff_is_converged(self):
        b = bench("knapsack4a")  # the most excited instance
        low = b.run(cutoff=64, metrics=[]).measured["energy"]
        high = b.run(cutoff=96, metrics=[]).measured["energy"]
        assert abs(low - high) < 1e-6


class TestBenchmark:
    @pytest.mark.unit
    def test_registered(self):
        assert "ecd_vqe_knapsack" in hyqbench.list_benchmarks()
        assert hyqbench.default_sizes("ecd_vqe_knapsack") == (3, 4)

    @pytest.mark.unit
    def test_default_instances(self):
        assert ECDKnapsackVQE(3).problem.name == DEFAULT_INSTANCE[3] == "knapsack3"
        assert ECDKnapsackVQE(4).problem.name == "knapsack4b"
        assert ECDKnapsackVQE(4).n_layers == 7

    @pytest.mark.unit
    def test_rejects_bad_inputs(self):
        with pytest.raises(ValueError, match="unknown instance"):
            ECDKnapsackVQE(3, instance="knapsack9")
        with pytest.raises(ValueError, match="has 3 items"):
            ECDKnapsackVQE(4, instance="knapsack3")
        with pytest.raises(ValueError, match="rows of 8"):
            ECDKnapsackVQE(3, params=[[0.0] * 7])

    @pytest.mark.unit
    def test_wire_order_is_pinned(self):
        assert ECDKnapsackVQE(3).wire_order() == ("q", "m0", "m1")
