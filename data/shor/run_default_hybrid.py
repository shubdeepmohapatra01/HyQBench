"""Run the full CV-DV Shor circuit U_{a,N,m} on hybridlane's default.hybrid device.

Initial states enter as qml.FockStateVector on modes A, B, C (the device's own
state preparation); the circuit is hybridlane's ModularTranslate, decomposed by
the graph decomposition into native hybridlane gates; the readout is mode A's
reduced density matrix from the device, turned into the homodyne P density.
"""

import json
import math
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import hybridlane as hqml  # noqa: E402
import pennylane as qml  # noqa: E402

from hyqbench.benchmarks.shor import (  # noqa: E402
    ModularTranslate,
    fock_amplitudes,
    fock_momentum_density,
    multiplicative_order,
    post_process,
    shor_modulus,
)
from hyqbench.benchmarks.shor_lattice import SQRT_PI, FockComb  # noqa: E402
from hyqbench.benchmarks.shor_reference import Grid, comb_wavefunction, gaussian_wavefunction  # noqa: E402
from hyqbench.core.device import graph_decomposition  # noqa: E402

# Working directory for the GKP density matrices and the run log.
W = os.path.join(os.environ.get("SHOR_WORK_DIR", os.path.dirname(os.path.abspath(__file__))), "")


def amplitudes(x, psi, cutoff):
    c = fock_amplitudes(x, psi, cutoff)
    captured = float(np.vdot(c, c).real)
    return c / math.sqrt(captured), captured


def initial_states(kind, N, m, dims):
    R = 2 ** (m - 1)
    if kind == "ideal":
        delta_a, kappa_a = 0.3, 2.0 ** (1 - m)
        ga = Grid(4096, 0.01)
        psi_a = comb_wavefunction(ga, kappa_a, delta_a, 1.0, center=R, window=(-0.5, 2 * R - 0.5))
        gb = Grid(8192, 0.02)
        psi_b = comb_wavefunction(gb, 1.0, 0.02, float(N), center=0.0)
        xa, xb = ga.x, gb.x
    elif kind.startswith("prep"):
        n_cd = int(kind[4:])
        rho = np.load(W + f"gkp/rho_ncd{n_cd}.npy")
        A = FockComb.from_density_matrix(rho, scale=2 * SQRT_PI, center=R)
        B = FockComb.from_density_matrix(rho, scale=2 * SQRT_PI / N, center=0.0)
        # dominant eigencomponent (weight reported)
        xa = np.arange(-8, 8 + 2 * R, 0.005)
        xb = np.arange(-120, 120, 0.01)
        psi_a = A.component(0)(xa) * math.sqrt(0.005)
        psi_b = B.component(0)(xb) * math.sqrt(0.01)
        delta_a = 0.0
        for j in range(1):
            pass
        delta_a = float(np.sqrt(-np.log(1)) if False else 0)  # placeholder, set below
        delta_a = {2: 0.0796, 4: 0.0563, 6: 0.0459, 8: 0.0398}[n_cd]
        kappa_a = 2 * SQRT_PI * {2: 0.282, 4: 0.199, 6: 0.163, 8: 0.141}[n_cd]
    delta_c = delta_a / 2**m
    gc = Grid(8192, delta_c / 8)
    psi_c = gaussian_wavefunction(gc, delta_c, 0.0)
    cA, capA = amplitudes(xa, psi_a, dims["A"])
    cB, capB = amplitudes(xb, psi_b, dims["B"])
    cC, capC = amplitudes(gc.x, psi_c, dims["C"])
    return (cA, cB, cC), {"captured_A": capA, "captured_B": capB, "captured_C": capC,
                         "delta_a": delta_a, "kappa_a": kappa_a, "delta_c": delta_c}


def run(a, N, m, kind, dims):
    (cA, cB, cC), info = initial_states(kind, N, m, dims)
    dev = qml.device("default.hybrid", wires=["q", "A", "B", "C"], wire_dims={"q": 2, **dims})

    @qml.qnode(dev)
    def circuit():
        qml.FockStateVector(cA, wires="A")
        qml.FockStateVector(cB, wires="B")
        qml.FockStateVector(cC, wires="C")
        ModularTranslate(a, N, m, wires=["q", "A", "B", "C"])
        return hqml.density_matrix(wires=["A"])

    t0 = time.time()
    with graph_decomposition():
        rho = np.asarray(circuit())
    secs = time.time() - t0
    q = shor_modulus(N)
    ok = np.array([post_process(c / q, a, N) is not None for c in range(q)])
    reach = 6 / (2 * math.pi * max(info["delta_a"], 0.03))
    w = np.arange(-reach, reach, 1 / (16 * q))
    dens = fock_momentum_density(rho, w)
    cell = np.round(q * (w - np.floor(w))).astype(int) % q
    p = float(np.trapezoid(np.where(ok[cell], dens, 0.0), w))
    p_rand = float(ok.mean())
    tail_A = float(np.real(np.trace(rho)[()] if False else np.real(np.diag(rho)[-max(2, dims['A'] // 10):].sum())))
    return {"N": N, "a": a, "r": multiplicative_order(a, N), "m": m, "kind": kind, "dims": dims,
            "p": p, "p_rand": p_rand, "score": max(0.0, (p - p_rand) / (1 - p_rand)),
            "trace_rho_A": float(np.real(np.trace(rho))), "tail_A_final": tail_A,
            "secs": round(secs, 1), **info}


if __name__ == "__main__":
    kind = sys.argv[1]
    a = int(sys.argv[2])
    dA, dB, dC = (int(v) for v in sys.argv[3].split(","))
    res = run(a, 15, 2, kind, {"A": dA, "B": dB, "C": dC})
    print(json.dumps(res), flush=True)
    with open(W + "hl_runs.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
