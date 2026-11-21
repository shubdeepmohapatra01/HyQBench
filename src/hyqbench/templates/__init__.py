r"""CV-DV templates and gates that hyqbench needs but hybridlane does not yet ship.

* ``StateTransferCVtoDV`` / ``StateTransferDVtoCV``: the non-Abelian QSP state
  transfer of Liu et al., built from public hybridlane gates.
* ``ECDLayer``: the echoed-conditional-displacement ansatz layer, likewise.
* ``QuarticPhase``: :math:`e^{-ir\hat x^4}`, defined by its Fock matrix exactly
  as hybridlane defines ``CubicPhase``; a simulation gate.

They live here so that hyqbench depends on the released hybridlane alone.
"""

from .ecd_layer import ECDLayer, random_ecd_params
from .quartic_phase import QuarticPhase
from .state_transfer import StateTransferCVtoDV, StateTransferDVtoCV

__all__ = [
    "ECDLayer",
    "QuarticPhase",
    "StateTransferCVtoDV",
    "StateTransferDVtoCV",
    "random_ecd_params",
]
