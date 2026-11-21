r"""Hybrid CV-DV QFT with one Z gate removing the grid phase (no appended qubits).

The register is :math:`N = a + n` qubits, :math:`|+\rangle^{a}\otimes|\psi\rangle_n`.
The realized kernel is exactly :math:`Z_\mathrm{LSB}\,F_{2^N}\,Z_\mathrm{LSB}`,
so one Z on the least significant wire before the transfer, and one after it,
leave the Fourier transform itself:

.. math::

    K_{us} \propto \omega^{(u-m)(s-m)} = (-1)^u\,\omega^{us}\,(-1)^s,
    \qquad m = 2^{N-1},

which needs the shift pair :math:`(-\lambda, +\lambda')`; the paper's literal
signs give a kernel orthogonal to it. The output Z is the identity whenever
:math:`a \ge 1` (the ancillas return to :math:`|0\rangle^a`, so :math:`u` is
even) and is kept so the circuit matches the reference gate for gate.

.. code-block:: text

    input    [ |+>^a    |psi>_n ]
    output   [ U|psi>_n  |0>^a  ]

Against the appended variant: the same phase correction at one gate instead
of two qubits, so a 16x smaller Fock cutoff and room for more ancillas. The
cost depends on the input. At :math:`a = 1`, :math:`\lambda = 1`, :math:`r = 1`:

=========  ===================  ===================
input      Z fix: F / purity    append: F / purity
=========  ===================  ===================
|0>        0.960 / 0.923        0.997 / 0.995
|+>        0.801 / 0.689        0.801 / 0.690
|i>        0.779 / 0.665        0.800 / 0.689
=========  ===================  ===================

The appended zeros also keep the data less entangled with the ancilla and the
qumode, which no gate on the data alone can recover.

Credit: the single-Z rule and the displacement order were derived by our
collaborator Xingxin, whose QuTiP notebook the reference values in
``data/qft/zfix`` come from.
"""

from __future__ import annotations

import pennylane as qml

from ...core import register
from ._common import HybridQFTBase


@register("qft_zfix", sizes=(1, 2, 3))
class QFTZFix(HybridQFTBase):
    r"""Fourier-transform :math:`n` qubits through a qumode, with a Z on the LSB.

    ``phase_fix=False`` drops both Z gates, which leaves the transform wrong by
    :math:`(-1)^s`. See :mod:`hyqbench.benchmarks.qft` for the figures of merit.
    """

    n_append = 0

    def __init__(self, size: int, *, phase_fix: bool = True, **kwargs) -> None:
        """Build the benchmark; ``phase_fix`` toggles the two Z gates."""
        super().__init__(size, **kwargs)
        self._params["phase_fix"] = bool(phase_fix)

    def _phase_in(self) -> None:
        r"""Z on the least significant wire, before :math:`T`."""
        if self.params["phase_fix"]:
            qml.Z(self.lsb_wire)

    def _phase_out(self) -> None:
        r"""Z on the least significant wire, after :math:`T^\dagger`."""
        if self.params["phase_fix"]:
            qml.Z(self.lsb_wire)
