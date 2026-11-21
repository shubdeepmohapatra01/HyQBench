"""Tests for the two hybrid CV-DV QFT benchmarks (Liu et al. Sec. V-B2).

Both variants are checked against independent QuTiP implementations of the
same protocol: ``QFTAppend`` against the reference notebook that validated the
earlier ``HybridQFT`` benchmark, ``QFTZFix`` against Xingxin's notebook, whose
per-input metrics are stored in ``data/qft/zfix/reference``. Then the physics:
the phase fix is necessary, the two fixes agree where they should, more
ancillas help with shrinking gains, and the transform is the forward QFT.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest

import hyqbench
from hyqbench.benchmarks.qft import (
    KETS,
    QFTAppend,
    QFTZFix,
    dft_matrix,
    population_fidelity,
    product_state,
    reciprocal_lambda,
    reduced_density_matrix,
    required_fock_level,
    state_fidelity,
)

DATA = Path(__file__).resolve().parents[2] / "data" / "qft"

# The earlier HybridQFT's reference QuTiP notebook: n = 1, a = 1, two appended
# qubits, Delta = 2 (lmbda = 1), r = 1, cutoff 256, input |0>. It ran the
# inverse QFT, so its data density matrix is the conjugate of ours.
APPEND_REFERENCE = {
    "data_fidelity": 0.960673575516934,
    "register_fidelity": 0.6300071431064831,
    "ancilla_return": 0.7299770016669723,
    "p_zeros_after_da": 0.9480367536130044,
    "qumode_purity_after_da": 0.9022717449402542,
    "qumode_purity_final": 0.5031827635113808,
}
APPEND_REFERENCE_RHO = np.array(
    [[0.49999997, 0.46067358 - 0.05624296j], [0.46067358 + 0.05624296j, 0.50000003]]
)

ZFIX_CASES = sorted(p.parent.name for p in (DATA / "zfix" / "reference").glob("*/metrics.json"))


def zfix_reference(case):
    return json.loads((DATA / "zfix" / "reference" / case / "metrics.json").read_text())


@pytest.fixture(scope="module")
def append_reference_run():
    bench = QFTAppend(1, state="0")
    return bench, bench.run(cutoff=256, metrics=())


class TestClosedForms:
    @pytest.mark.unit
    @pytest.mark.parametrize("n_total", [2, 3, 5])
    def test_spacing_product_is_the_dft_kernel(self, n_total):
        assert 4 * 0.7 * reciprocal_lambda(n_total, 0.7) == pytest.approx(2 * np.pi / 2**n_total)

    @pytest.mark.unit
    def test_dft_matches_pennylane_qft(self):
        assert np.allclose(dft_matrix(3), qml.matrix(qml.QFT(wires=range(3))))
        assert np.allclose(dft_matrix(3, -1), dft_matrix(3).conj().T)

    @pytest.mark.unit
    def test_single_qubit_dft_is_hadamard(self):
        assert np.allclose(dft_matrix(1), qml.matrix(qml.H(0)))

    @pytest.mark.unit
    def test_cutoff_rule(self):
        assert required_fock_level(2, 1.0) == 64
        assert required_fock_level(4, 1.0) == 512
        levels = [required_fock_level(n, 1.0) for n in (2, 3, 4, 5)]
        assert all(b >= a for a, b in pairwise(levels))
        # the V_j displacement pi / (4 lambda) diverges as lambda -> 0
        assert required_fock_level(3, 0.04) >= 1024

    @pytest.mark.unit
    def test_product_state_and_population_fidelity(self):
        assert np.allclose(product_state("+i"), np.kron([1, 1], [1, 1j]) / 2)
        assert set(KETS) == {"0", "1", "+", "-", "i"}
        rho = np.diag([0.5, 0.5])
        assert population_fidelity(rho, np.array([1, 1]) / np.sqrt(2)) == pytest.approx(1.0)
        assert state_fidelity(rho, np.array([1, 1]) / np.sqrt(2)) == pytest.approx(0.5)

    @pytest.mark.unit
    def test_reduced_density_matrix_keeps_order(self):
        psi = np.kron(np.kron([1, 0], [0, 1]), [1, 1] / np.sqrt(2))
        rho = np.outer(psi, psi.conj())
        assert np.allclose(reduced_density_matrix(rho, 3, [1, 0]), np.diag([0, 0, 1, 0]))


class TestLayout:
    @pytest.mark.unit
    def test_register_widths(self):
        assert QFTAppend(2, n_ancilla=1).n_total == 5
        assert QFTZFix(2, n_ancilla=3).n_total == 5

    @pytest.mark.unit
    def test_append_output_blocks(self):
        b = QFTAppend(2, n_ancilla=2)
        assert b.data_wires == ["q2", "q3"] and b.append_wires == ["q4", "q5"]
        assert b.plus_block_wires == ["q0", "q1"]
        assert b.output_wires == ["q2", "q3"]
        assert b.ancilla_return_wires == ["q4", "q5"]

    @pytest.mark.unit
    def test_zfix_output_blocks(self):
        b = QFTZFix(2, n_ancilla=2)
        assert b.data_wires == ["q2", "q3"] and b.append_wires == []
        assert b.output_wires == ["q0", "q1"]
        assert b.ancilla_return_wires == ["q2", "q3"]
        assert b.lsb_wire == "q3"

    @pytest.mark.unit
    def test_register_target(self):
        b = QFTAppend(1, state="+")
        plus = np.ones(4) / 2
        expected = np.kron(np.kron(plus, [1, 0]), [1, 0])
        assert np.allclose(b.register_target, expected)

    @pytest.mark.unit
    def test_registered(self):
        assert {"qft_append", "qft_zfix"} <= set(hyqbench.list_benchmarks())
        assert hyqbench.default_sizes("qft_zfix") == (1, 2, 3)

    @pytest.mark.unit
    def test_rejects_bad_inputs(self):
        with pytest.raises(ValueError, match="one label per data qubit"):
            QFTZFix(2, state="0")
        with pytest.raises(ValueError, match="unknown state labels"):
            QFTZFix(1, state="x")
        with pytest.raises(ValueError, match="lmbda must be positive"):
            QFTAppend(1, lmbda=0.0)


class TestCircuit:
    @pytest.mark.integration
    @pytest.mark.parametrize("cls", [QFTAppend, QFTZFix])
    def test_staged_pipeline_is_the_same_circuit(self, cls):
        bench = cls(1, state="i")
        final = bench.stages(cutoff=128)[-1]["rho_register"]
        direct = bench.run(cutoff=128, metrics=()).measured["register"]
        assert np.allclose(final, direct, atol=1e-12)

    @pytest.mark.unit
    def test_zfix_adds_exactly_two_z_gates(self):
        ops = lambda b: [op.name for op in b.circuit().operations]  # noqa: E731
        with_z, without = ops(QFTZFix(1)), ops(QFTZFix(1, phase_fix=False))
        assert with_z.count("PauliZ") - without.count("PauliZ") == 2

    @pytest.mark.unit
    def test_stage_names_follow_the_reference(self):
        names = [name for name, _ in QFTZFix(1).stage_steps()]
        assert names[0] == "Input" and names[-1] == "After output phase"
        assert len(names) == 10


class TestAppendReference:
    """QFTAppend against the reference QuTiP notebook, to its printed digits."""

    @pytest.mark.integration
    @pytest.mark.parametrize("key", ["data_fidelity", "register_fidelity", "ancilla_return"])
    def test_fidelities(self, append_reference_run, key):
        _, result = append_reference_run
        assert result.measured[key] == pytest.approx(APPEND_REFERENCE[key], abs=1e-10)

    @pytest.mark.integration
    def test_data_density_matrix_is_the_conjugate(self, append_reference_run):
        bench, result = append_reference_run
        rho = bench.data_density_matrix(result.measured["register"])
        assert np.allclose(rho, APPEND_REFERENCE_RHO.conj(), atol=1e-8)

    @pytest.mark.integration
    def test_stages(self):
        rows = {row["name"]: row for row in QFTAppend(1, state="0").stages(cutoff=256)}

        def purity(r):
            return float(np.real(np.trace(r @ r)))

        ref = APPEND_REFERENCE
        assert rows["After D/A"]["populations"][0] == pytest.approx(
            ref["p_zeros_after_da"], abs=1e-10
        )
        assert purity(rows["After D/A"]["rho_qumode"]) == pytest.approx(
            ref["qumode_purity_after_da"], abs=1e-10
        )
        assert purity(rows["After output phase"]["rho_qumode"]) == pytest.approx(
            ref["qumode_purity_final"], abs=1e-10
        )

    @pytest.mark.integration
    def test_stored_input_dependence(self):
        audit = json.loads((DATA / "append" / "qft_fidelity_audit.json").read_text())
        stored = {row["label"]: row["f_data"] for row in audit["input_dependence"]}
        for label, state in (("|0>", "0"), ("|+>", "+")):
            got = QFTAppend(1, state=state).run(metrics=()).measured["data_fidelity"]
            assert got == pytest.approx(stored[label], abs=1e-6), label


class TestZFixReference:
    """QFTZFix against Xingxin's QuTiP notebook (data/qft/zfix/reference)."""

    @pytest.mark.integration
    @pytest.mark.parametrize("case", ZFIX_CASES)
    def test_matches_reference(self, case):
        ref = zfix_reference(case)
        bench = QFTZFix(ref["n_data"], n_ancilla=ref["n_anc"], state=ref["input_label"])
        assert bench.lmbda == ref["lambda"] and bench.params["squeezing"] == ref["r"]
        m = bench.run(cutoff=ref["cutoff"], metrics=()).measured
        assert m["data_fidelity"] == pytest.approx(ref["data_state_fidelity"], abs=1e-7)
        assert m["register_fidelity"] == pytest.approx(ref["full_state_fidelity"], abs=1e-7)
        pops = np.real(np.diag(m["register"]))
        assert np.allclose(pops, ref["full_populations"], atol=1e-7)

    @pytest.mark.unit
    def test_reference_cases_are_present(self):
        assert len(ZFIX_CASES) == 5


class TestPhysics:
    @pytest.mark.integration
    def test_the_z_fix_is_necessary(self):
        fixed = QFTZFix(1, state="+").run(metrics=()).score
        broken = QFTZFix(1, state="+", phase_fix=False).run(metrics=()).score
        assert fixed > 0.79 and broken < 0.25

    @pytest.mark.integration
    def test_both_fixes_agree_on_plus_and_append_wins_on_zero(self):
        plus = [cls(1, state="+").run(metrics=()).score for cls in (QFTAppend, QFTZFix)]
        zero = [cls(1, state="0").run(metrics=()).score for cls in (QFTAppend, QFTZFix)]
        assert plus[0] == pytest.approx(plus[1], abs=1e-3)
        assert zero[0] > 0.99 and zero[1] == pytest.approx(0.960, abs=1e-3)

    # Liu Theorem 4: 1 - O(1/2^a) on top of an a-independent squeezing floor
    @pytest.mark.integration
    def test_more_ancillas_help_with_shrinking_gains(self):
        f = [QFTZFix(1, n_ancilla=a).run(metrics=()).score for a in (1, 2, 3)]
        gains = np.diff(f)
        assert np.all(gains > 0) and gains[1] < gains[0] / 2, f

    @pytest.mark.integration
    def test_realizes_the_forward_qft(self):
        # F^-1 psi = F psi(-x): the input must not be symmetric under x -> -x mod 2^n
        bench = QFTZFix(2, state="0i")
        m = bench.run(metrics=()).measured
        rho = bench.data_density_matrix(m["register"])
        forward = state_fidelity(rho, dft_matrix(2) @ product_state("0i"))
        inverse = state_fidelity(rho, dft_matrix(2, -1) @ product_state("0i"))
        assert forward == pytest.approx(m["data_fidelity"]) and forward > inverse + 0.3

    @pytest.mark.integration
    @pytest.mark.parametrize("cls", [QFTAppend, QFTZFix])
    def test_default_cutoff_is_converged(self, cls):
        bench = cls(1)
        cut = bench.resolve_cutoff()
        a = bench.run(cutoff=cut, metrics=()).score
        b = bench.run(cutoff=2 * cut, metrics=()).score
        assert abs(a - b) < 1e-4, (cut, a, b)

    @pytest.mark.integration
    def test_computational_inputs_transform_to_uniform_magnitudes(self):
        for state in ("00", "01", "10", "11"):
            m = QFTZFix(2, state=state).run(metrics=()).measured
            assert m["data_population_fidelity"] > 0.99, state
