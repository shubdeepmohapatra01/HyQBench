r"""Hybrid CV-DV quantum Fourier transform, in two variants.

Both run QFT Protocol 2 of Liu *et al.* (arXiv:2408.14729, Sec. V-B2) and
differ only in how the residual :math:`(-1)^s` grid phase is removed:

* :class:`QFTAppend` (``"qft_append"``): two qubits in :math:`|0\rangle`
  appended below the data;
* :class:`QFTZFix` (``"qft_zfix"``): one Z on the least significant wire,
  before and after the transfer.

The shared pipeline and figures of merit are documented in :mod:`._common`.
"""

from ._common import (
    DEFAULT_ANCILLAS,
    DEFAULT_LAMBDA,
    DEFAULT_SQUEEZING,
    KETS,
    HybridQFTBase,
    dft_matrix,
    population_fidelity,
    product_state,
    reciprocal_lambda,
    reduced_density_matrix,
    required_fock_level,
    state_fidelity,
)
from .append import APPENDED_QUBITS, QFTAppend
from .zfix import QFTZFix

__all__ = [
    "APPENDED_QUBITS",
    "DEFAULT_ANCILLAS",
    "DEFAULT_LAMBDA",
    "DEFAULT_SQUEEZING",
    "KETS",
    "HybridQFTBase",
    "QFTAppend",
    "QFTZFix",
    "dft_matrix",
    "population_fidelity",
    "product_state",
    "reciprocal_lambda",
    "reduced_density_matrix",
    "required_fock_level",
    "state_fidelity",
]
