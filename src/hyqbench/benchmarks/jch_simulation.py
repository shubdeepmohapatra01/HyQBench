# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Jaynes-Cummings-Hubbard Hamiltonian simulation by Trotterization.

Simulates :math:`n` cavities (qumodes), each coupled to its own qubit, with
photon hopping between neighbours:

.. math::

    H = J \sum_i (a_i^\dagger a_{i+1} + \text{h.c.})
      + \omega_r \sum_i n_i
      + \frac{\omega_q}{2} \sum_i \sigma^z_i
      + g \sum_i (\sigma^+_i a_i + \sigma^-_i a_i^\dagger)

**Sign convention.** :math:`\sigma^z = |e\rangle\langle e| - |g\rangle\langle g|`,
so :math:`\omega_q` is the qubit splitting with the excited state *above* the
ground state and resonance is :math:`\omega_q = \omega_r`, as in the textbooks.
The qubit's ground state is :math:`|g\rangle = |0\rangle`, where PennyLane's
:math:`Z = +1`, so :math:`\sigma^z = -Z`. (HyQBench v1 wrote
:math:`+\omega_q Z`, which puts :math:`|e\rangle` below :math:`|g\rangle` and moves
the resonance to :math:`\omega_q = -\omega_r`.)

**How this is scored, and why not by state fidelity.** Every term of :math:`H`
commutes with the total excitation number

.. math::

    \hat{N} = \sum_i n_i + \sum_i \frac{1 - Z_i}{2},

at any detuning, because the coupling exchanges one photon for one qubit
excitation. Dynamics from an :math:`N`-excitation state never leaves that
sector, whose dimension is independent of the Fock cutoff (:math:`2n` for one
excitation, against :math:`2^n d^n` for the full space), so the exact answer is
cheap. The score compares local observables, per-site :math:`\langle n_i\rangle`
and :math:`\langle Z_i\rangle`, with that answer:

- they all commute, so one readout setting measures them on hardware, whereas
  a fidelity needs tomography of every qubit and qumode;
- a local error stays local, whereas a fidelity decays roughly as
  :math:`(1 - \epsilon)^n` and so measures the lattice size as much as the
  simulation.

The error is taken over the whole trajectory: the circuit is measured after
every Trotter step (:meth:`JCHSimulation.stage_of`), so an oscillation that
happens to line up at the final time cannot hide a bad step size.

Conservation of :math:`\hat N` is checked on every run, as a structural
invariant. It is not a truncation guard: a truncated beamsplitter conserves
:math:`\hat N` while reflecting amplitude at the boundary. The truncation
guarantee is :meth:`JCHSimulation.check_cutoff`, the analytic :math:`d \ge N + 1`.

This is first-order Trotterization, exact only as :math:`\tau \to 0`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from functools import cached_property, lru_cache
from typing import Any

import hybridlane as hqml
import numpy as np
import pennylane as qml

from ..core import Benchmark, Family, register
from ..core.scoring import clamp01, real

MAX_SECTOR_DIM = 20000
"""Refuse to build a reference bigger than this; raise rather than hang."""

# ---------------------------------------------------------------------------
# Exact reference, restricted to one excitation sector
# ---------------------------------------------------------------------------


def _capped_compositions(total: int, parts: int, cap: int) -> itertools.chain[tuple[int, ...]]:
    """Yield every length-``parts`` tuple of integers in ``[0, cap]`` summing to ``total``."""
    if parts <= 0:
        return iter([()] if total == 0 else [])  # ty:ignore[invalid-return-type]
    if parts == 1:
        return iter([(total,)] if 0 <= total <= cap else [])  # ty:ignore[invalid-return-type]
    return itertools.chain.from_iterable(
        ((first, *rest) for rest in _capped_compositions(total - first, parts - 1, cap))
        for first in range(min(total, cap) + 1)
    )


def _count_capped_compositions(total: int, parts: int, cap: int) -> int:
    """Count the compositions :func:`_capped_compositions` would yield, by inclusion-exclusion."""
    if parts <= 0:
        return 1 if total == 0 else 0
    if total < 0:
        return 0
    count = 0
    for j in range(parts + 1):
        shifted = total - j * (cap + 1)
        if shifted < 0:
            break
        count += (-1) ** j * math.comb(parts, j) * math.comb(shifted + parts - 1, parts - 1)
    return count


def sector_dimension(n_sites: int, n_excitations: int, cutoff: int) -> int:
    """Return the dimension of the ``n_excitations`` sector, without building it.

    Summed over how many qubits carry an excitation, the rest distributed over
    the cavities. For a single excitation this is :math:`2n`.
    """
    return sum(
        math.comb(n_sites, k) * _count_capped_compositions(n_excitations - k, n_sites, cutoff - 1)
        for k in range(min(n_sites, n_excitations) + 1)
    )


@lru_cache(maxsize=256)
def sector_basis(
    n_sites: int, n_excitations: int, cutoff: int
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Enumerate the sector's product states as ``(qubit_occupations, photon_occupations)``."""
    states = []
    for qubits in itertools.product((0, 1), repeat=n_sites):
        remaining = n_excitations - sum(qubits)
        if remaining < 0:
            continue
        for photons in _capped_compositions(remaining, n_sites, cutoff - 1):
            states.append((qubits, photons))
    return tuple(states)


def sector_hamiltonian(
    basis: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    n_sites: int,
    J: float,
    omega_r: float,
    omega_q: float,
    g: float,
) -> np.ndarray:
    r"""Build :math:`H` as a dense matrix in the given excitation sector.

    Qubit occupation 1 is :math:`|e\rangle`, with energy :math:`+\omega_q/2`;
    occupation 0 is :math:`|g\rangle`, with :math:`-\omega_q/2`.
    """
    index = {state: i for i, state in enumerate(basis)}
    h = np.zeros((len(basis), len(basis)), dtype=complex)

    for (qubits, photons), col in index.items():
        h[col, col] += omega_r * sum(photons)
        h[col, col] += (omega_q / 2) * sum(1 if q == 1 else -1 for q in qubits)

        for k in range(n_sites - 1):
            # J a_k^dag a_{k+1}: move a photon from site k+1 to site k
            if photons[k + 1] > 0:
                moved = list(photons)
                moved[k + 1] -= 1
                moved[k] += 1
                row = index.get((qubits, tuple(moved)))
                if row is not None:
                    h[row, col] += J * np.sqrt(photons[k] + 1) * np.sqrt(photons[k + 1])
            # J a_k a_{k+1}^dag: the reverse hop
            if photons[k] > 0:
                moved = list(photons)
                moved[k] -= 1
                moved[k + 1] += 1
                row = index.get((qubits, tuple(moved)))
                if row is not None:
                    h[row, col] += J * np.sqrt(photons[k + 1] + 1) * np.sqrt(photons[k])

        for k in range(n_sites):
            # g sigma^+_k a_k: absorb a photon, exciting the qubit
            if qubits[k] == 0 and photons[k] > 0:
                q2, p2 = list(qubits), list(photons)
                q2[k], p2[k] = 1, p2[k] - 1
                row = index.get((tuple(q2), tuple(p2)))
                if row is not None:
                    h[row, col] += g * np.sqrt(photons[k])
            # g sigma^-_k a_k^dag: emit a photon, relaxing the qubit
            if qubits[k] == 1:
                q2, p2 = list(qubits), list(photons)
                q2[k], p2[k] = 0, p2[k] + 1
                row = index.get((tuple(q2), tuple(p2)))
                if row is not None:
                    h[row, col] += g * np.sqrt(photons[k] + 1)
    return h


def exact_time_series(
    n_sites: int,
    qubit_occupations: Sequence[int],
    photon_occupations: Sequence[int],
    cutoff: int,
    J: float,
    omega_r: float,
    omega_q: float,
    g: float,
    times: Sequence[float] | np.ndarray,
) -> dict[str, np.ndarray]:
    r"""Evolve exactly in the initial state's excitation sector, to many times at once.

    One eigendecomposition of the small sector Hamiltonian serves every time.

    Returns:
        Arrays keyed ``time``, ``n0..``, ``z0..`` (PennyLane's :math:`Z`, so
        :math:`+1` in the ground state), ``n_photons`` and ``n_total``.

    Raises:
        ValueError: If the sector is too large, or the state exceeds the cutoff.
    """
    qubits = tuple(int(q) for q in qubit_occupations)
    photons = tuple(int(p) for p in photon_occupations)
    total = sum(qubits) + sum(photons)
    if max(photons, default=0) >= cutoff:
        raise ValueError(f"initial photon occupation {photons} does not fit a cutoff of {cutoff}")
    dim = sector_dimension(n_sites, total, cutoff)
    if dim > MAX_SECTOR_DIM:
        raise ValueError(
            f"the {total}-excitation sector of {n_sites} sites has dimension {dim}, above the "
            f"{MAX_SECTOR_DIM} limit; the exact reference is only cheap while the excitation "
            "number is small"
        )

    basis = sector_basis(n_sites, total, cutoff)
    energies, vectors = np.linalg.eigh(sector_hamiltonian(basis, n_sites, J, omega_r, omega_q, g))
    psi0 = np.zeros(len(basis), dtype=complex)
    psi0[basis.index((qubits, photons))] = 1.0
    coeffs = vectors.conj().T @ psi0

    t = np.asarray(times, dtype=float)
    weights = np.abs((np.exp(-1j * np.outer(t, energies)) * coeffs) @ vectors.T) ** 2
    photon_counts = np.array([state[1] for state in basis], dtype=float)
    z_values = np.array([[1 if q == 0 else -1 for q in state[0]] for state in basis], dtype=float)

    out: dict[str, np.ndarray] = {"time": t}
    for k in range(n_sites):
        out[f"n{k}"] = weights @ photon_counts[:, k]
        out[f"z{k}"] = weights @ z_values[:, k]
    out["n_photons"] = weights @ photon_counts.sum(axis=1)
    out["n_total"] = np.full(t.shape, float(total))
    return out


def exact_observables(
    n_sites: int,
    qubit_occupations: Sequence[int],
    photon_occupations: Sequence[int],
    cutoff: int,
    J: float,
    omega_r: float,
    omega_q: float,
    g: float,
    time: float,
) -> dict[str, float]:
    """Return the sector-exact ``n0.., z0.., n_total`` at a single ``time``."""
    series = exact_time_series(
        n_sites, qubit_occupations, photon_occupations, cutoff, J, omega_r, omega_q, g, [time]
    )
    return {k: float(v[0]) for k, v in series.items() if k not in ("time", "n_photons")}


# ---------------------------------------------------------------------------
# Trotter step
# ---------------------------------------------------------------------------


def jch_trotter_step(
    J: float,
    omega_r: float,
    omega_q: float,
    g: float,
    tau: float,
    qumode_wires: Sequence[Any],
    qubit_wires: Sequence[Any],
) -> None:
    r"""Queue one first-order Trotter step of the JCH Hamiltonian.

    Each gate parameter follows hybridlane's documented gate convention:

    - ``Beamsplitter(theta, 0)`` is :math:`\exp[-i(\theta/2)(a^\dagger b + a b^\dagger)]`,
      so hopping needs :math:`\theta = 2 J \tau`.
    - ``Rotation(theta)`` is :math:`\exp[-i\theta n]`, so :math:`\theta = \omega_r \tau`.
    - ``RZ(theta)`` is :math:`\exp[-i(\theta/2)Z]`; the qubit term is
      :math:`(\omega_q/2)\sigma^z = -(\omega_q/2) Z`, so :math:`\theta = -\omega_q \tau`.
    - ``JaynesCummings(theta, 0)`` is
      :math:`\exp[-i\theta(\sigma^- a^\dagger + \sigma^+ a)]`, so :math:`\theta = g \tau`.

    Hopping is applied on even bonds then odd bonds, a brick-wall ordering.
    """
    n_sites = len(qumode_wires)
    if len(qubit_wires) != n_sites:
        raise ValueError(
            f"one qubit per cavity is required: got {len(qubit_wires)} qubits "
            f"for {n_sites} cavities"
        )
    for parity in (0, 1):
        for site in range(parity, n_sites - 1, 2):
            hqml.Beamsplitter(2 * J * tau, 0, wires=[qumode_wires[site], qumode_wires[site + 1]])
    for m in qumode_wires:
        hqml.Rotation(omega_r * tau, wires=m)
    for q in qubit_wires:
        qml.RZ(-omega_q * tau, wires=q)
    for q, m in zip(qubit_wires, qumode_wires, strict=True):
        hqml.JaynesCummings(g * tau, 0, wires=[q, m])


def total_excitation_number(qumode_wires: Sequence[Any], qubit_wires: Sequence[Any]):
    r"""Return the conserved :math:`\hat N = \sum_i n_i + \sum_i (1 - Z_i)/2` as an observable."""
    terms = [hqml.N(m) for m in qumode_wires]
    for q in qubit_wires:
        terms.append(0.5 * qml.Identity(q) - 0.5 * qml.Z(q))
    return qml.sum(*terms)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


@register("jch_simulation", sizes=(1, 2, 3, 4, 5, 6))
class JCHSimulation(Benchmark):
    r"""Trotterized Jaynes-Cummings-Hubbard time evolution.

    The score is :math:`1 - \varepsilon`, where :math:`\varepsilon` is the worst
    deviation of any local observable from its exact value, over every site and
    every Trotter step, normalized to the observable's range: :math:`[0, N]` for
    :math:`\langle n_i\rangle` and :math:`[-1, 1]` for :math:`\langle Z_i\rangle`.
    Each normalized deviation lies in :math:`[0, 1]`, so the score does too: 1
    when the circuit follows the true dynamics exactly, falling as the step
    size grows.

    Size is the number of cavity/qubit pairs. Everything else is a knob:
    ``J``, ``omega_r``, ``omega_q``, ``g``, the total ``time``, the number of
    Trotter ``steps``, and the initial state.
    """

    family = Family.SIMULATION
    size_label = "n_sites"
    reference = (
        "Jaynes-Cummings-Hubbard Trotterization, as benchmarked in HyQBench "
        "(custom_gates/jch_sim.py), in the standard sign convention."
    )
    default_cutoff = 8
    ideal_tolerance = 1e-3
    """Tight, because the guarded quantity is an exact conservation law."""

    MIN_CUTOFF = 2
    """A qumode needs at least two levels even when no photon ever reaches it."""

    default_metrics = (
        "num_qubits",
        "num_qumodes",
        "depth",
        "total_gates",
        "hybrid_gates",
        "entangling_gates",
        "mean_photon_number",
    )

    def __init__(
        self,
        size: int,
        *,
        J: float = 0.3,
        omega_r: float = 1.0,
        omega_q: float = 1.0,
        g: float = 0.5,
        time: float = 4.0,
        steps: int = 40,
        excitations: Sequence[int] | None = None,
        photons: Sequence[int] | None = None,
    ) -> None:
        r"""Build the benchmark on ``size`` cavity/qubit pairs.

        Args:
            size: Number of cavity/qubit pairs.
            J: Photon hopping strength between neighbouring cavities.
            omega_r: Cavity frequency.
            omega_q: Qubit splitting; ``omega_q == omega_r`` is resonance.
            g: Jaynes-Cummings qubit-cavity coupling.
            time: Total evolution time. The default covers most of a vacuum
                Rabi period, :math:`\pi / g`.
            steps: Number of first-order Trotter steps, so
                :math:`\tau = \text{time}/\text{steps}`.
            excitations: 0 or 1 per qubit. Defaults to one excitation on
                qubit 0, the vacuum-Rabi probe.
            photons: Initial photon number per cavity. Defaults to empty
                cavities. Non-zero entries need Fock preparation, which
                allocates an ancilla qubit per cavity.
        """
        super().__init__(
            size,
            J=float(J),
            omega_r=float(omega_r),
            omega_q=float(omega_q),
            g=float(g),
            time=float(time),
            steps=int(steps),
            excitations=None if excitations is None else tuple(int(e) for e in excitations),
            photons=None if photons is None else tuple(int(p) for p in photons),
        )

    def validate(self) -> None:
        """Check the step count and the initial-state occupations."""
        super().validate()
        if self._params["steps"] < 1:
            raise ValueError(f"steps must be at least 1, got {self._params['steps']}")
        for name in ("excitations", "photons"):
            value = self._params[name]
            if value is not None and len(value) != self._size:
                raise ValueError(
                    f"{name} has length {len(value)}, expected {self._size} for {self._size} sites"
                )
        if any(e not in (0, 1) for e in self.excitations):
            raise ValueError(f"excitations must be 0 or 1, got {self.excitations}")
        if any(p < 0 for p in self.photons):
            raise ValueError(f"photons must be non-negative, got {self.photons}")

    # -- instance description -------------------------------------------------

    @property
    def excitations(self) -> tuple[int, ...]:
        """Initial qubit occupations, defaulting to one excitation on qubit 0."""
        value = self.params["excitations"]
        return value if value is not None else tuple(int(i == 0) for i in range(self.size))

    @property
    def photons(self) -> tuple[int, ...]:
        """Initial cavity occupations, defaulting to empty cavities."""
        value = self.params["photons"]
        return value if value is not None else (0,) * self.size

    @property
    def n_excitations(self) -> int:
        """The conserved total excitation number of the initial state."""
        return sum(self.excitations) + sum(self.photons)

    @property
    def steps(self) -> int:
        """The number of Trotter steps."""
        return int(self.params["steps"])

    @property
    def tau(self) -> float:
        """The Trotter step size, ``time / steps``."""
        return float(self.params["time"]) / self.steps

    @property
    def qubit_wires(self) -> list[Any]:
        """One qubit wire per site."""
        return [f"q{i}" for i in range(self.size)]

    @property
    def qumode_wires(self) -> list[Any]:
        """One qumode wire per site."""
        return [f"m{i}" for i in range(self.size)]

    # -- circuits ---------------------------------------------------------------

    def _prepare_initial_state(self) -> None:
        """Queue the Fock and qubit preparation, without any evolution.

        Fock preparation comes first: ``FockState`` is only expanded into
        native gates if nothing has acted on its qumode yet.
        """
        for i, (m, photon_count) in enumerate(zip(self.qumode_wires, self.photons, strict=True)):
            if photon_count:
                hqml.FockState(photon_count, [f"anc{i}", m])
        for q, excited in zip(self.qubit_wires, self.excitations, strict=True):
            if excited:
                qml.X(q)

    def _register_wires(self) -> None:
        """Queue identities so every wire's type can be inferred at zero steps."""
        for q in self.qubit_wires:
            qml.RZ(0.0, wires=q)
        for m in self.qumode_wires:
            hqml.Rotation(0.0, wires=m)

    def _evolve(self, n_steps: int) -> None:
        """Queue ``n_steps`` Trotter steps at this instance's step size."""
        p = self.params
        for _ in range(n_steps):
            jch_trotter_step(
                p["J"],
                p["omega_r"],
                p["omega_q"],
                p["g"],
                self.tau,
                self.qumode_wires,
                self.qubit_wires,
            )

    def prepare(self) -> None:
        """Prepare the initial state, then apply every Trotter step."""
        self._prepare_initial_state()
        self._evolve(self.steps)

    def prepare_stage(self, stage: Any) -> None:
        """Prepare the state after ``stage`` Trotter steps; ``None`` is the full circuit."""
        if stage is None:
            self.prepare()
            return
        self._prepare_initial_state()
        if stage == 0:
            self._register_wires()
        self._evolve(int(stage))

    # -- observables ------------------------------------------------------------

    def _local_observables(self, suffix: str = "") -> dict[str, Any]:
        obs: dict[str, Any] = {}
        for k, m in enumerate(self.qumode_wires):
            obs[f"n{k}{suffix}"] = lambda m=m: hqml.expval(hqml.N(m))
        for k, q in enumerate(self.qubit_wires):
            obs[f"z{k}{suffix}"] = lambda q=q: hqml.expval(qml.Z(q))
        return obs

    def observables(self) -> Mapping[str, Any]:
        """Per-site photon number and qubit polarization, at the end and after every step.

        ``n0``, ``z0``, ... are the final values, on the full circuit; ``n0@s``,
        ``z0@s``, ... are the same after ``s`` steps, ``s < steps``, each stage
        in a circuit of its own.
        """
        obs = self._local_observables()
        for s in range(self.steps):
            obs |= self._local_observables(f"@{s}")
        return obs

    def stage_of(self, key: str) -> Any:
        """Return the step count a key is measured after; ``None`` for the final values."""
        return int(key.split("@")[1]) if "@" in key else None

    @property
    def transient_observables(self) -> frozenset[str]:  # ty:ignore[invalid-method-override]
        """The per-step values feed the score and are then dropped from the result."""
        return frozenset(k for k in self.observables() if "@" in k)

    # -- reference and score ----------------------------------------------------

    @cached_property
    def _exact(self) -> dict[str, np.ndarray]:
        p = self.params
        return exact_time_series(
            self.size,
            self.excitations,
            self.photons,
            self.resolve_cutoff(),
            p["J"],
            p["omega_r"],
            p["omega_q"],
            p["g"],
            np.arange(self.steps + 1) * self.tau,
        )

    def exact(self) -> dict[str, float]:
        """Return the sector-exact observables at the final time."""
        return {k: float(v[-1]) for k, v in self._exact.items() if k not in ("time", "n_photons")}

    def exact_trajectory(self) -> dict[str, np.ndarray]:
        """Return the sector-exact observables at every step time, keyed like :meth:`trajectory`."""
        return {"step": np.arange(self.steps + 1), **{k: v.copy() for k, v in self._exact.items()}}

    def _deviations(self, measured: Mapping[str, Any]) -> np.ndarray:
        """Return the worst normalized deviation at each step ``0..steps``."""
        scale_n = max(self.n_excitations, 1)
        worst = np.zeros(self.steps + 1)
        for s in range(self.steps + 1):
            suffix = "" if s == self.steps else f"@{s}"
            for k in range(self.size):
                dn = abs(real(measured[f"n{k}{suffix}"]) - self._exact[f"n{k}"][s]) / scale_n
                dz = abs(real(measured[f"z{k}{suffix}"]) - self._exact[f"z{k}"][s]) / 2.0
                worst[s] = max(worst[s], dn, dz)
        return worst

    def derived(self, measured: Mapping[str, Any]) -> dict[str, Any]:
        r"""Return the conserved total and the trajectory error summary.

        ``n_total`` is summed from the final per-site values rather than measured
        as one operator, because a Fock initial state allocates ancilla qubits and
        an operator across the resulting mixed wire set fails inside the device.
        ``final_score`` is what a final-time-only score would have been.
        """
        total = sum(real(measured[f"n{k}"]) for k in range(self.size))
        total += sum((1.0 - real(measured[f"z{k}"])) / 2.0 for k in range(self.size))
        worst = self._deviations(measured)
        step = int(np.argmax(worst))
        return {
            "n_total": total,
            "max_deviation": float(worst.max()),
            "worst_step": step,
            "worst_time": step * self.tau,
            "final_score": clamp01(1.0 - float(worst[-1])),
        }

    def score(self, measured: Mapping[str, Any]) -> float:
        """Return 1 minus the worst normalized deviation over sites and steps."""
        return clamp01(1.0 - float(measured["max_deviation"]))

    def ideal(self) -> dict[str, Any]:
        """Return the conserved total; deviations from the exact dynamics are the score itself."""
        return {"n_total": float(self.n_excitations), "tau": self.tau}

    # -- truncation -------------------------------------------------------------

    def resolve_cutoff(self) -> int:
        r"""Return the smallest *exact* Fock truncation, :math:`N + 1`.

        :math:`\hat N` is conserved, so no amplitude can reach a Fock level above
        :math:`N`; the cutoff :math:`N + 1` is exact, not an approximation. This
        relies on the Jaynes-Cummings (rotating-wave) coupling: a counter-rotating
        term, a drive or squeezing would break it, and the ``n_total`` guard in
        :meth:`ideal` would catch that.
        """
        return max(self.n_excitations + 1, self.MIN_CUTOFF)

    def check_cutoff(self, cutoff: int) -> None:
        r"""Require at least :math:`N + 1` Fock levels.

        :math:`N` excitations can all pile into one cavity, so level :math:`N`
        must exist. Below that the truncated gates reflect amplitude at the
        boundary and the dynamics is wrong, without breaking conservation.
        """
        required = self.n_excitations + 1
        if cutoff < required:
            raise ValueError(
                f"a cutoff of {cutoff} cannot represent {self.n_excitations} excitations: all of "
                f"them may occupy one cavity, so at least {required} Fock levels are needed"
            )

    # -- convenience for notebooks ----------------------------------------------

    def trajectory(
        self, *, device: str | None = None, cutoff: int | None = None
    ) -> dict[str, np.ndarray]:
        """Return the circuit's observables after every Trotter step.

        Keyed like :meth:`exact_trajectory`, plus ``n_photons`` and ``n_total``.
        """
        from ..core.device import DEFAULT_DEVICE, graph_decomposition, make_device

        resolved = cutoff if cutoff is not None else self.resolve_cutoff()
        self.check_cutoff(resolved)
        dev = make_device(device or DEFAULT_DEVICE, cutoff=resolved)
        local = self._local_observables()
        keys = list(local)
        rows = []
        with graph_decomposition():
            for s in range(self.steps + 1):

                def qfunc(s: int = s) -> Any:
                    self.prepare_stage(s)
                    built = self._local_observables()
                    return tuple(built[key]() for key in keys)

                rows.append([real(v) for v in qml.QNode(qfunc, dev)()])
        out: dict[str, np.ndarray] = {
            "step": np.arange(self.steps + 1),
            "time": np.arange(self.steps + 1) * self.tau,
        }
        for j, key in enumerate(keys):
            out[key] = np.array([row[j] for row in rows])
        out["n_photons"] = np.sum([out[f"n{k}"] for k in range(self.size)], axis=0)
        out["n_total"] = out["n_photons"] + np.sum(
            [(1 - out[f"z{k}"]) / 2 for k in range(self.size)], axis=0
        )
        return out
