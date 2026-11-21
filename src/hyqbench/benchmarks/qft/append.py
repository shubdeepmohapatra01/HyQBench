r"""Hybrid CV-DV QFT with two appended qubits removing the grid phase.

The register is :math:`N = a + n + 2` qubits,
:math:`|+\rangle^{a}\otimes|\psi\rangle_n\otimes|00\rangle`. With the two
appended :math:`|0\rangle` as the least significant bits, every input index
:math:`s` is a multiple of 4, so the kernel's :math:`(-1)^s` is identically 1
and the transform factorizes as
:math:`U(|\psi\rangle|00\rangle) = |{+}{+}\rangle\otimes U|\psi\rangle` on the
appended pair. The output register is therefore

.. code-block:: text

    input    [ |+>^a    |psi>_n   |00>  ]
    output   [ |+>|+>   U|psi>_n  |0>^a ]

and the answer sits on ``q[2 : 2+n]``, whatever :math:`a` is. The price is
two extra qubits: the Fock cutoff grows like :math:`4^N`, so each appended
qubit costs a factor of about 4.

The default configuration (:math:`n = 1`, :math:`a = 1`, :math:`\lambda = 1`,
:math:`r = 1`) is the reference QuTiP notebook's; its stored sweeps are in
``data/qft/append``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ...core import register
from ._common import HybridQFTBase, reduced_density_matrix, state_fidelity

APPENDED_QUBITS = 2
r"""The :math:`|00\rangle` appended below the data (Liu Eq. 81)."""


@register("qft_append", sizes=(1, 2))
class QFTAppend(HybridQFTBase):
    r"""Fourier-transform :math:`n` qubits through a qumode, with two appended qubits.

    Reports ``plus_block_fidelity`` (the appended pair returning to
    :math:`|{+}{+}\rangle`) on top of the shared figures of merit; see
    :mod:`hyqbench.benchmarks.qft`.
    """

    n_append = APPENDED_QUBITS

    def derived(self, measured: Mapping[str, Any]) -> dict[str, Any]:
        r"""Shared figures of merit plus the appended block's return to :math:`|{+}{+}\rangle`."""
        out = super().derived(measured)
        idx = [self.qubit_wires.index(w) for w in self.plus_block_wires]
        plus = np.ones(2**self.n_append) / np.sqrt(2**self.n_append)
        rho = reduced_density_matrix(np.asarray(measured["register"]), self.n_total, idx)
        out["plus_block_fidelity"] = state_fidelity(rho, plus)
        return out
