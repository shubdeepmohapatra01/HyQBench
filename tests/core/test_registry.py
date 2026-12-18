# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
"""Tests for the benchmark registry."""

import pytest

import hyqbench
from hyqbench.core import Family, registry
from hyqbench.core.registry import register


class TestRegistry:
    def test_every_benchmark_is_listed(self):
        assert "cat_state" in hyqbench.list_benchmarks()

    def test_registered_class_knows_its_name(self):
        assert hyqbench.get_benchmark_class("cat_state").name == "cat_state"

    def test_get_benchmark_builds_an_instance(self):
        bench = hyqbench.get_benchmark("cat_state", size=4)
        assert bench.size == 4
        assert bench.spec.instance_id == "cat_state-alpha4"

    def test_unknown_name_lists_the_known_ones(self):
        with pytest.raises(KeyError, match="cat_state"):
            hyqbench.get_benchmark_class("does_not_exist")

    def test_filtering_by_family(self):
        prep = hyqbench.list_benchmarks(Family.STATE_PREP)
        assert "cat_state" in prep
        assert set(prep) <= set(hyqbench.list_benchmarks())

    def test_duplicate_name_is_rejected(self):
        """A silent re-registration would shadow a benchmark; it must raise."""
        with pytest.raises(ValueError, match="already registered"):

            @register("cat_state")
            class Clashing(hyqbench.Benchmark):
                family = Family.STATE_PREP

                def prepare(self): ...
                def observables(self):
                    return {}

                def score(self, measured):  # noqa: ARG002
                    return 0.0

    def test_iter_instances_covers_default_sizes(self):
        names = ("cat_state",)
        instances = list(hyqbench.iter_instances(names))
        assert [b.size for b in instances] == list(hyqbench.default_sizes("cat_state"))

    def test_registry_view_is_read_only(self):
        with pytest.raises(TypeError):
            registry()["x"] = None  # ty:ignore[invalid-assignment]


class TestBenchmarkInterface:
    def test_size_must_be_positive(self):
        with pytest.raises(ValueError, match="positive"):
            hyqbench.get_benchmark("cat_state", size=0)

    def test_circuit_is_measurement_free(self):
        """Metrics append their own measurements, so prepare() must add none."""
        tape = hyqbench.get_benchmark("cat_state", size=4).circuit()
        assert tape.measurements == []
        assert len(tape.operations) > 0

    def test_observables_return_thunks_not_measurements(self):
        """Thunks keep measurement construction inside the QNode's queue."""
        obs = hyqbench.get_benchmark("cat_state", size=4).observables()
        assert all(callable(v) for v in obs.values())

    def test_wire_types_are_classified(self):
        bench = hyqbench.get_benchmark("cat_state", size=4)
        types = bench.wire_types()
        assert list(types.qubits) == ["q"]
        assert list(types.qumodes) == ["m"]

    def test_check_hook_is_a_no_op_by_default(self):
        assert hyqbench.get_benchmark("cat_state", size=4).run().valid

    def test_runner_calls_the_check_hook(self):
        """A benchmark's own validity check runs after scoring and can invalidate."""
        from hyqbench.benchmarks import CatState

        class Suspicious(CatState):
            def check(self, result):
                result.warn(f"checked at cutoff {result.cutoff}", invalidates=True)

        result = Suspicious(4).run()
        assert not result.valid
        assert result.warnings[-1] == f"checked at cutoff {result.cutoff}"


class TestCircuitAccess:
    """A benchmark must hand back a circuit the user can keep working on."""

    def test_circuit_is_a_pennylane_tape(self):
        import pennylane as qml

        tape = hyqbench.get_benchmark("cat_state", size=4).circuit()
        assert isinstance(tape, qml.tape.QuantumScript)

    def test_logical_circuit_keeps_custom_gates_intact(self):
        tape = hyqbench.get_benchmark("cat_state", size=4).circuit()
        assert [type(o).__name__ for o in tape.operations] == ["HybridCatState"]

    def test_decomposed_circuit_expands_to_native_gates(self):
        tape = hyqbench.get_benchmark("cat_state", size=4).circuit(decompose=True)
        assert len(tape.operations) == 8
        assert "ConditionalDisplacement" in [type(o).__name__ for o in tape.operations]

    def test_tape_can_be_reused_with_the_users_own_measurements(self):
        import hybridlane as hqml
        import pennylane as qml

        bench = hyqbench.get_benchmark("cat_state", size=4)
        tape = bench.circuit()
        user_tape = qml.tape.QuantumScript(tape.operations, [hqml.expval(hqml.N("m"))])
        dev = qml.device("default.hybrid", fock_level=64)
        (value,) = qml.execute([user_tape], dev)
        assert float(value) == pytest.approx(16.0, rel=1e-2)

    def test_prepare_composes_into_a_users_own_qnode(self):
        """The benchmark's prep must be usable as a prefix of a bigger circuit."""
        import hybridlane as hqml
        import numpy as np
        import pennylane as qml

        bench = hyqbench.get_benchmark("cat_state", size=4)
        dev = qml.device("default.hybrid", fock_level=64)

        @qml.qnode(dev)
        def extended():
            bench.prepare()
            hqml.Rotation(np.pi / 4, "m")
            return hqml.expval(hqml.N("m"))

        assert float(np.real(extended())) == pytest.approx(16.0, rel=1e-2)

    def test_qnode_returns_the_benchmarks_own_observables(self):
        values = hyqbench.get_benchmark("cat_state", size=4).qnode()()
        assert len(values) == 2

    def test_qnode_accepts_custom_measurements(self):
        import hybridlane as hqml

        bench = hyqbench.get_benchmark("cat_state", size=4)
        value = bench.qnode(lambda: hqml.expval(hqml.N("m")))()
        assert float(value) == pytest.approx(16.0, rel=1e-2)

    def test_draw_renders_both_forms(self):
        bench = hyqbench.get_benchmark("cat_state", size=4)
        assert "Cat" in bench.draw()
        assert "CD" in bench.draw(decompose=True)
