r"""Pieces shared by the two hybrid CV-DV QFT benchmarks (QFT Protocol 2).

Both variants Fourier-transform an :math:`n`-qubit state by routing it through
a qumode (Liu *et al.*, Sec. V-B2, Fig. 7):

.. code-block:: text

    prepare   |+>^a (x) |psi>_n (x) [variant block]     qumode -> S(r)|0>
      ->  T, then D/A transfer at lambda             (one template, adjoint)
      ->  D(-lambda)                                  recentre the input grid
      ->  F^dagger                                    oscillator evolution
      ->  D(+lambda')                                 recentre the output grid
      ->  A/D transfer at lambda', then T^dagger     (one template)

with :math:`\lambda' = \pi/(2^{N+1}\lambda)`, i.e. :math:`4\lambda\lambda' =
2\pi/2^N`, which turns the continuous Fourier transform into the discrete one
on the :math:`2^N`-point grid :math:`q_s = \lambda(2s - (2^N - 1))`. Both are
parameterized by the transfer template's :math:`\lambda`; Liu's spacing is
:math:`\Delta = 2\lambda`.

The realized kernel is :math:`K_{us} \propto \omega^{(u-m)(s-m)}`, with
:math:`\omega = e^{2\pi i/2^N}` and :math:`m = 2^{N-1}`, which equals
:math:`Z_\mathrm{LSB}\,F_{2^N}\,Z_\mathrm{LSB}`. The variants differ only in
how that residual :math:`(-1)^s` is removed:

* :class:`~hyqbench.benchmarks.qft.QFTAppend` appends two qubits in
  :math:`|0\rangle` as the least significant bits, so :math:`s` is always even;
* :class:`~hyqbench.benchmarks.qft.QFTZFix` applies one Z to the least
  significant wire before the transfer and after it.

**Conventions.** :class:`hybridlane.Fourier` rotates :math:`x \to +p` and
realizes the inverse transform, so the pipeline uses its adjoint and both
variants realize the forward QFT :math:`e^{+2\pi i xy/2^n}/\sqrt{2^n}`
(PennyLane's and Liu's Eq. 55 convention). Wires are named positionally,
``q0`` the most significant, because the role blocks move across the
transform.

**Figures of merit.** The score is ``data_fidelity``, the fidelity of the
output data block with :math:`U_\mathrm{QFT}|\psi\rangle`. Also reported:

* ``register_fidelity``: the whole register against its ideal output, which
  also demands that every spectator block returns;
* ``data_population_fidelity`` and ``register_population_fidelity``: squared
  Bhattacharyya overlaps of the populations, phase-blind;
* ``data_purity``: how unentangled the answer is;
* ``ancilla_return``: :math:`P(|0\rangle^a)` on the ancillas' output wires.

Reference:
    Liu, Martyn, Sinanan-Singh, Smith, Girvin and Chuang, *Toward Mixed
    Analog-Digital Quantum Signal Processing: Quantum AD/DA Conversion and the
    Fourier Transform*, IEEE Trans. Signal Process. **73** (2025),
    arXiv:2408.14729, Sec. V-B2, Fig. 7 and Theorem 4. The displacement signs
    of Steps 4 and 6 are corrected to :math:`(-\lambda, +\lambda')`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

import hybridlane as hqml
import numpy as np
import pennylane as qml

from ...core import Benchmark, Family
from ...core.scoring import clamp01, real
from ...templates import StateTransferCVtoDV
from ...templates.state_transfer import _basis_transform_ops, _cv_to_dv_ops

DEFAULT_ANCILLAS = 1
r"""Ancillas :math:`|+\rangle^{\otimes a}` prepended to periodize the grid."""

DEFAULT_LAMBDA = 1.0
r"""Input coupling :math:`\lambda`, i.e. :math:`\Delta = 2`, the reference value."""

DEFAULT_SQUEEZING = 1.0
r"""Squeezing :math:`r` of the start state standing in for the sinc state."""

KETS: dict[str, tuple[complex, complex]] = {
    "0": (1, 0),
    "1": (0, 1),
    "+": (1, 1),
    "-": (1, -1),
    "i": (1, 1j),
}
"""Single-qubit data inputs by label, as unnormalized amplitude pairs."""


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


def reciprocal_lambda(n_total: int, lmbda: float) -> float:
    r"""Return :math:`\lambda' = \pi/(2^{N+1}\lambda)`, so :math:`4\lambda\lambda' = 2\pi/2^N`."""
    return np.pi / (2 ** (n_total + 1) * lmbda)


def dft_matrix(n_qubits: int, sign: int = 1) -> np.ndarray:
    r"""Return the :math:`2^n`-point Fourier matrix :math:`e^{\pm 2\pi i xy/2^n}/\sqrt{2^n}`.

    ``sign=+1`` is the forward QFT both benchmarks realize; ``-1`` its inverse.
    """
    dim = 2**n_qubits
    idx = np.arange(dim)
    return np.exp(sign * 2j * np.pi * np.outer(idx, idx) / dim) / np.sqrt(dim)


def required_fock_level(n_total: int, lmbda: float) -> int:
    r"""Return a power-of-two Fock cutoff wide enough for both transfers.

    Three position scales compete: the outermost grid point
    :math:`\lambda(2^N - 1)`, the largest :math:`W_j` displacement
    :math:`2^{N-1}\lambda`, and the largest :math:`V_j` displacement
    :math:`\pi/(4\lambda)`, which diverges as :math:`\lambda \to 0`. A grid
    point needs about :math:`1.25 x^2` photons, a displacement of the whole
    state about :math:`2 x^2`. The floor of 64 matters only at :math:`N = 2`,
    where 32 levels leave the data fidelity :math:`2\times10^{-3}` low.
    """
    x_max = lmbda * (2**n_total - 1)
    x_displacement = max(2**n_total * lmbda / 2.0, np.pi / (4.0 * lmbda))
    photons = int(max(1.25 * x_max**2, 2.0 * x_displacement**2)) + 16
    return 1 << max(6, (photons - 1).bit_length())


def product_state(labels: str) -> np.ndarray:
    """Return the normalized product state for labels drawn from :data:`KETS`, MSB first."""
    vec = np.ones(1, dtype=complex)
    for ch in labels:
        vec = np.kron(vec, np.array(KETS[ch], dtype=complex))
    return vec / np.linalg.norm(vec)


def reduced_density_matrix(rho: Any, n_total: int, keep: Sequence[int]) -> np.ndarray:
    """Partial-trace an ``n_total``-qubit density matrix down to the qubits ``keep``, in order."""
    kept = list(keep)
    tensor = np.asarray(rho).reshape([2] * (2 * n_total))
    row = list(range(n_total))
    col = list(range(n_total, 2 * n_total))
    for i in range(n_total):
        if i not in kept:
            col[i] = row[i]
    out = [row[i] for i in kept] + [col[i] for i in kept]
    dim = 2 ** len(kept)
    return np.einsum(tensor, row + col, out).reshape(dim, dim)


def state_fidelity(rho: Any, target: np.ndarray) -> float:
    r"""Return :math:`\langle\phi|\rho|\phi\rangle` for a pure target."""
    vec = np.asarray(target, dtype=complex)
    return clamp01(real(vec.conj() @ np.asarray(rho) @ vec))


def population_fidelity(rho: Any, target: np.ndarray) -> float:
    r"""Return :math:`(\sum_i \sqrt{p_i q_i})^2`, :math:`p` from ``rho``, :math:`q = |\phi|^2`."""
    p = np.clip(np.real(np.diag(np.asarray(rho))), 0.0, None)
    q = np.abs(np.asarray(target)) ** 2
    return clamp01(float(np.sum(np.sqrt(p * q)) ** 2))


# ---------------------------------------------------------------------------
# Shared benchmark
# ---------------------------------------------------------------------------


class HybridQFTBase(Benchmark):
    r"""The QFT Protocol 2 pipeline; subclasses fix the phase-removal block.

    Size is the number of data qubits. Subclasses set the register layout
    through :attr:`n_append` and the hooks :meth:`_phase_in` and
    :meth:`_phase_out`.
    """

    family = Family.ALGORITHM
    size_label = "n_data"
    reference = (
        "Liu et al., arXiv:2408.14729, Sec. V-B2, Fig. 7 and Theorem 4 "
        "(QFT Protocol 2, hybrid non-Abelian QSP)."
    )
    default_cutoff = 512
    default_metrics = (
        "num_qubits",
        "num_qumodes",
        "qubit_gates",
        "hybrid_gates",
        "total_gates",
        "depth",
        "mean_photon_number",
        "cutoff_stability",
    )
    n_append: ClassVar[int] = 0
    r"""Qubits in :math:`|0\rangle` appended below the data."""

    def __init__(
        self,
        size: int,
        *,
        n_ancilla: int = DEFAULT_ANCILLAS,
        state: str | Sequence[complex] | None = None,
        lmbda: float = DEFAULT_LAMBDA,
        squeezing: float = DEFAULT_SQUEEZING,
        qumode: Any = "m",
    ) -> None:
        r"""Build the benchmark on ``size`` data qubits.

        Args:
            size: Number of data qubits transformed.
            n_ancilla: Ancillas :math:`|+\rangle^{\otimes a}`, the paper's :math:`a`.
            state: Data input, either one label per qubit from :data:`KETS`
                (``"01"``, ``"+i"``) or an amplitude vector of length
                :math:`2^n`, MSB first. Defaults to :math:`|+\rangle^{\otimes n}`.
            lmbda: Input coupling :math:`\lambda`, with :math:`\Delta = 2\lambda`.
            squeezing: Squeezing :math:`r` of the qumode's start state.
            qumode: Wire label for the qumode.
        """
        if state is None:
            state = "+" * int(size)
        super().__init__(
            size,
            n_ancilla=int(n_ancilla),
            state=state if isinstance(state, str) else tuple(complex(a) for a in state),
            lmbda=float(lmbda),
            squeezing=float(squeezing),
            qumode=qumode,
        )

    def validate(self) -> None:
        """Reject bad sizes, counts, spacings and inputs."""
        super().validate()
        p = self._params
        if self._size < 1:
            raise ValueError(f"size must be at least 1, got {self._size}")
        if p["n_ancilla"] < 0:
            raise ValueError(f"n_ancilla must be non-negative, got {p['n_ancilla']}")
        if p["lmbda"] <= 0:
            raise ValueError(f"lmbda must be positive, got {p['lmbda']}")
        state = p["state"]
        if isinstance(state, str):
            if len(state) != self._size:
                raise ValueError(f"state {state!r} needs one label per data qubit ({self._size})")
            bad = sorted(set(state) - set(KETS))
            if bad:
                raise ValueError(f"unknown state labels {bad}; use {sorted(KETS)}")
        elif len(state) != 2**self._size:
            raise ValueError(f"state has length {len(state)}, expected {2**self._size}")

    # -- layout --------------------------------------------------------------

    @property
    def n_ancilla(self) -> int:
        """The number of ancillas :math:`a`."""
        return self.params["n_ancilla"]

    @property
    def n_total(self) -> int:
        r"""The register width :math:`N = a + n + n_\mathrm{append}`."""
        return self.n_ancilla + self.size + self.n_append

    @property
    def qubit_wires(self) -> list[Any]:
        """Every qubit wire, most significant first."""
        return [f"q{i}" for i in range(self.n_total)]

    @property
    def ancilla_wires(self) -> list[Any]:
        r"""Wires prepared in :math:`|+\rangle` on input: the first :math:`a`."""
        return self.qubit_wires[: self.n_ancilla]

    @property
    def data_wires(self) -> list[Any]:
        """Wires carrying the input state: the :math:`n` after the ancillas."""
        a = self.n_ancilla
        return self.qubit_wires[a : a + self.size]

    @property
    def append_wires(self) -> list[Any]:
        r"""Wires appended in :math:`|0\rangle` on input: the last :math:`n_\mathrm{append}`."""
        return self.qubit_wires[self.n_ancilla + self.size :]

    @property
    def output_wires(self) -> list[Any]:
        r"""Wires holding :math:`U|\psi\rangle` on output.

        The output register is
        :math:`|+\rangle^{p}\otimes U|\psi\rangle\otimes|0\rangle^{a}` with
        :math:`p` appended qubits, so the answer sits on ``q[p : p+n]``.
        """
        p = self.n_append
        return self.qubit_wires[p : p + self.size]

    @property
    def plus_block_wires(self) -> list[Any]:
        r"""Wires that return to :math:`|+\rangle` on output: the first :math:`p`."""
        return self.qubit_wires[: self.n_append]

    @property
    def ancilla_return_wires(self) -> list[Any]:
        r"""Wires that return to :math:`|0\rangle` on output: the last :math:`a`."""
        return self.qubit_wires[self.n_append + self.size :]

    @property
    def lsb_wire(self) -> Any:
        """The least significant qubit, the wire of weight :math:`2^0`."""
        return self.qubit_wires[-1]

    # -- parameters ----------------------------------------------------------

    @property
    def lmbda(self) -> float:
        r"""Input coupling :math:`\lambda`."""
        return self.params["lmbda"]

    @property
    def lmbda_prime(self) -> float:
        r"""Output coupling :math:`\lambda' = \pi/(2^{N+1}\lambda)`."""
        return reciprocal_lambda(self.n_total, self.lmbda)

    @property
    def amplitudes(self) -> np.ndarray:
        """The normalized data input, MSB first."""
        state = self.params["state"]
        if isinstance(state, str):
            return product_state(state)
        vec = np.asarray(state, dtype=complex)
        return vec / np.linalg.norm(vec)

    @property
    def target(self) -> np.ndarray:
        r"""The exact output :math:`U_\mathrm{QFT}|\psi\rangle`."""
        return dft_matrix(self.size) @ self.amplitudes

    @property
    def register_target(self) -> np.ndarray:
        r"""The ideal register output :math:`|+\rangle^p\otimes U|\psi\rangle\otimes|0\rangle^a`."""
        vec = np.ones(1, dtype=complex)
        for _ in self.plus_block_wires:
            vec = np.kron(vec, np.array([1.0, 1.0]) / np.sqrt(2.0))
        vec = np.kron(vec, self.target)
        for _ in self.ancilla_return_wires:
            vec = np.kron(vec, np.array([1.0, 0.0]))
        return vec

    # -- circuit -------------------------------------------------------------

    def _phase_in(self) -> None:
        """Variant hook: the phase fix before the transfer."""

    def _phase_out(self) -> None:
        """Variant hook: the phase fix after the transfer."""

    def _prepare_register(self) -> None:
        r"""Ancillas to :math:`|+\rangle`, data to the input; appended wires stay at zero."""
        for w in self.ancilla_wires:
            qml.H(w)
        state = self.params["state"]
        if isinstance(state, str):
            for ch, w in zip(state, self.data_wires, strict=True):
                if ch in "1-":
                    qml.X(w)
                if ch in "+-i":
                    qml.H(w)
                if ch == "i":
                    qml.S(w)
        else:
            qml.MottonenStatePreparation(self.amplitudes, wires=self.data_wires)

    def _squeeze(self) -> None:
        r"""The start state :math:`S(r)|0\rangle` standing in for the sinc state."""
        hqml.Squeezing(self.params["squeezing"], 0.0, wires=self.params["qumode"])

    def _transfer_wires(self) -> list[Any]:
        return [*self.qubit_wires, self.params["qumode"]]

    def _split_transfer(self, lmbda: float) -> tuple[list, list]:
        r"""Return the A/D template's gates as ``(transfer, T^dagger)``."""
        ops = _cv_to_dv_ops(self.n_total, lmbda, self._transfer_wires())
        k = len(_basis_transform_ops(self.qubit_wires))
        return ops[:-k], ops[-k:]

    def _displace(self, shift: float) -> None:
        r"""Translate the position by ``shift``, i.e. :math:`D(\mathrm{shift}/\sqrt 2)`."""
        if shift:
            hqml.Displacement(
                abs(shift) / np.sqrt(2.0), 0.0 if shift > 0 else np.pi, wires=self.params["qumode"]
            )

    def _fourier(self) -> None:
        r"""Oscillator evolution :math:`F^\dagger`, realizing the forward QFT."""
        qml.adjoint(hqml.Fourier)(self.params["qumode"])

    def prepare(self) -> None:
        """Queue the whole pipeline, with each transfer as one template gate."""
        self._prepare_register()
        self._phase_in()
        self._squeeze()
        qml.adjoint(StateTransferCVtoDV(self.n_total, self.lmbda, wires=self._transfer_wires()))
        self._displace(-self.lmbda)
        self._fourier()
        self._displace(self.lmbda_prime)
        StateTransferCVtoDV(self.n_total, self.lmbda_prime, wires=self._transfer_wires())
        self._phase_out()

    def stage_steps(self) -> list[tuple[str, Callable[[], None]]]:
        r"""Return the pipeline as named steps, with :math:`T` split out of each transfer.

        The names follow the reference QuTiP notebook's stages. Running all
        the steps in order is the same circuit as :meth:`prepare`.
        """
        dv_core, dv_basis = self._split_transfer(self.lmbda)
        ad_core, ad_basis = self._split_transfer(self.lmbda_prime)

        def forward(ops: list) -> Callable[[], None]:
            return lambda: [qml.apply(op) for op in ops]

        def backward(ops: list) -> Callable[[], None]:
            return lambda: [qml.adjoint(op) for op in reversed(ops)]

        def start() -> None:
            self._prepare_register()
            self._squeeze()

        return [
            ("Input", start),
            ("After input phase", self._phase_in),
            ("After T", backward(dv_basis)),
            ("After D/A", backward(dv_core)),
            ("After first displacement", lambda: self._displace(-self.lmbda)),
            ("After F", self._fourier),
            ("After second displacement", lambda: self._displace(self.lmbda_prime)),
            ("After A/D", forward(ad_core)),
            ("After T dagger", forward(ad_basis)),
            ("After output phase", self._phase_out),
        ]

    def stages(
        self, *, device: str | None = None, cutoff: int | None = None
    ) -> list[dict[str, Any]]:
        """Return the register and qumode states after each of :meth:`stage_steps`.

        One circuit per prefix. Each row has the stage ``name``, the register
        density matrix ``rho_register``, the qumode density matrix
        ``rho_qumode`` and the register ``populations``.
        """
        from ...core.device import DEFAULT_DEVICE, graph_decomposition, make_device

        resolved = cutoff if cutoff is not None else self.resolve_cutoff()
        dev = make_device(device or DEFAULT_DEVICE, cutoff=resolved)
        qumode = self.params["qumode"]
        steps = self.stage_steps()
        rows: list[dict[str, Any]] = []
        with graph_decomposition():
            for cut, (name, _) in enumerate(steps):

                def qfunc(cut: int = cut) -> Any:
                    for w in self.qubit_wires:  # give every wire a type up front
                        qml.RZ(0.0, wires=w)
                    hqml.Rotation(0.0, wires=qumode)
                    for _, step in steps[: cut + 1]:
                        step()
                    return (
                        hqml.density_matrix(wires=self.qubit_wires),
                        hqml.density_matrix(wires=[qumode]),
                    )

                rho_q, rho_m = (np.asarray(x) for x in qml.QNode(qfunc, dev)())
                rows.append(
                    {
                        "name": name,
                        "rho_register": rho_q,
                        "rho_qumode": rho_m,
                        "populations": np.clip(np.real(np.diag(rho_q)), 0.0, None),
                    }
                )
        return rows

    # -- measurement and scoring --------------------------------------------

    def observables(self) -> Mapping[str, Any]:
        """The full register's density matrix; every block is a partial trace of it."""
        return {"register": lambda: hqml.density_matrix(wires=self.qubit_wires)}

    def data_density_matrix(self, register: Any) -> np.ndarray:
        """Reduce a register density matrix to the output data block."""
        idx = [self.qubit_wires.index(w) for w in self.output_wires]
        return reduced_density_matrix(register, self.n_total, idx)

    def derived(self, measured: Mapping[str, Any]) -> dict[str, Any]:
        """Block fidelities, population overlaps, data purity and ancilla return."""
        rho = np.asarray(measured["register"])
        rho_data = self.data_density_matrix(rho)
        anc = [self.qubit_wires.index(w) for w in self.ancilla_return_wires]
        rho_anc = reduced_density_matrix(rho, self.n_total, anc) if anc else np.ones((1, 1))
        return {
            "data_fidelity": state_fidelity(rho_data, self.target),
            "register_fidelity": state_fidelity(rho, self.register_target),
            "data_population_fidelity": population_fidelity(rho_data, self.target),
            "register_population_fidelity": population_fidelity(rho, self.register_target),
            "data_purity": real(np.trace(rho_data @ rho_data)),
            "ancilla_return": clamp01(real(rho_anc[0, 0])),
        }

    def score(self, measured: Mapping[str, Any]) -> float:
        r"""Return the data block's fidelity with :math:`U_\mathrm{QFT}|\psi\rangle`."""
        return clamp01(measured["data_fidelity"])

    def resolve_cutoff(self) -> int:
        """Return :func:`required_fock_level` for this register and spacing."""
        return required_fock_level(self.n_total, self.lmbda)

    def ideal(self) -> dict[str, Any]:
        """The grids and the target, for reference."""
        return {
            "n_total": self.n_total,
            "lmbda": self.lmbda,
            "lmbda_prime": self.lmbda_prime,
            "spacing_product": 4 * self.lmbda * self.lmbda_prime,
            "target": self.target.tolist(),
        }
