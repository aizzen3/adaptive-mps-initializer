"""
Adaptive MPS Initializer.
"""

from .api import (
    adaptive_mps_from_function,
    adaptive_mps_from_statevector,
)

from .builders import statevector_from_function
from .mps import statevector_to_mps
from .circuits import physical_statevector_from_mps_circuit
from .metrics import state_fidelity
from .report import analyze_statevector
from .state import QuantumState


prepare_from_function = adaptive_mps_from_function
prepare_from_statevector = adaptive_mps_from_statevector


__all__ = [
    "adaptive_mps_from_function",
    "adaptive_mps_from_statevector",
    "prepare_from_function",
    "prepare_from_statevector",
    "physical_statevector_from_mps_circuit",
    "state_fidelity",
    "statevector_from_function",
    "statevector_to_mps",
    "analyze_statevector",
    "QuantumState",
]
