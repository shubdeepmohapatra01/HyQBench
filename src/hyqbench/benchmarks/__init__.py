r"""The benchmarks themselves.

Importing this package registers every benchmark, which is what makes
:func:`~hyqbench.core.registry.list_benchmarks` complete. Benchmarks are added
one module at a time; each new module is imported here.
"""

from .cat_state import CatState, HybridCatState
from .gkp_state import GKPState, HybridGKPState
from .qft import QFTAppend, QFTZFix
from .state_transfer import CVtoDVTransfer, DVtoCVTransfer

__all__ = [
    "CVtoDVTransfer",
    "CatState",
    "DVtoCVTransfer",
    "GKPState",
    "HybridCatState",
    "HybridGKPState",
    "QFTAppend",
    "QFTZFix",
]
