r"""The benchmarks themselves.

Importing this package registers every benchmark, which is what makes
:func:`~hyqbench.core.registry.list_benchmarks` complete. Benchmarks are added
one module at a time; each new module is imported here.
"""

from .cat_state import CatState, HybridCatState
from .cv_qaoa import CVQAOA
from .ecd_vqe import ECDKnapsackVQE
from .gkp_state import GKPState, HybridGKPState
from .jch_simulation import JCHSimulation
from .qft import QFTAppend, QFTZFix
from .state_transfer import CVtoDVTransfer, DVtoCVTransfer

__all__ = [
    "CVQAOA",
    "CVtoDVTransfer",
    "CatState",
    "DVtoCVTransfer",
    "ECDKnapsackVQE",
    "GKPState",
    "HybridCatState",
    "HybridGKPState",
    "JCHSimulation",
    "QFTAppend",
    "QFTZFix",
]
