r"""CV-DV templates that hyqbench needs but hybridlane does not yet ship.

``StateTransferCVtoDV`` / ``StateTransferDVtoCV`` (the non-Abelian QSP state
transfer of Liu et al.) and ``ECDLayer`` (the echoed-conditional-displacement
ansatz layer) are not part of the hybridlane release on PyPI. They live here,
built only from public hybridlane gates, so that hyqbench depends on released
hybridlane alone.
"""

from .ecd_layer import ECDLayer, random_ecd_params
from .state_transfer import StateTransferCVtoDV, StateTransferDVtoCV

__all__ = [
    "ECDLayer",
    "StateTransferCVtoDV",
    "StateTransferDVtoCV",
    "random_ecd_params",
]
