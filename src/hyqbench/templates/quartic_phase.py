r"""Quartic phase gate :math:`Q(r) = e^{-i r \hat{x}^4}` for a single qumode.

hybridlane ships phase gates up to :math:`\hat{x}^3` (``CubicPhase``); its
``Kerr`` gate is :math:`\hat{n}^2`, not :math:`\hat{x}^4`. This gate is defined
the same way as ``CubicPhase``: by its Fock-space matrix, the exponential of
the fourth power of the truncated :math:`\hat{x}` (:math:`\hat{x} = (a +
a^\dagger)/\sqrt 2`). It is therefore a **simulation gate** on
``default.hybrid``, on the same footing as ``CubicPhase``, which Bosonic Qiskit
does not support either. A hardware implementation would need synthesis.
"""

from typing import ClassVar

import hybridlane as hl
import pennylane as qml
from hybridlane.ops.mixins import FockRepresentation
from pennylane.decomposition.symbolic_decomposition import adjoint_rotation
from pennylane.operation import CVOperation
from pennylane.typing import TensorLike
from pennylane.wires import WiresLike


class QuarticPhase(CVOperation, FockRepresentation):
    r"""Quartic phase gate :math:`Q(r) = e^{-i r \hat{x}^4}`.

    **Details**:

    * Number of wires: 1
    * Wire arguments: ``[qumode]``
    * Number of parameters: 1
    * Number of dimensions per parameter: ``(0,)``
    """

    num_params = 1
    num_wires = 1
    ndim_params = (0,)
    grad_method = "F"

    resource_keys: ClassVar = set()

    def __init__(self, r: TensorLike, wires: WiresLike, id: str | None = None):  # noqa: D107
        super().__init__(r, wires=wires, id=id)

    def adjoint(self):  # noqa: D102
        return QuarticPhase(-self.parameters[0], wires=self.wires)

    def label(self, decimals=None, base_label=None, cache=None):  # noqa: D102
        return super().label(decimals=decimals, base_label=base_label or "Q4", cache=cache)

    @staticmethod
    def compute_fock_matrix(wire_dims: tuple[int, ...], r) -> TensorLike:
        """Return :math:`e^{-i r x^4}` on the truncated Fock space."""
        x = hl.math.asarray(hl.X.compute_fock_matrix(wire_dims), like=r)
        return hl.math.expm(-1j * r * hl.math.linalg.matrix_power(x, 4))


qml.add_decomps("Adjoint(QuarticPhase)", adjoint_rotation)
