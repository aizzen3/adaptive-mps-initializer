# Adaptive MPS Initializer

Build Qiskit circuits from a 1D function or a quantum statevector using matrix product states (MPS). One installation gives you two packages.

- **`mps_initializer`** — Start here if you have a fidelity target. It searches for the smallest bond dimension (D) that meets your compression target.
- **`mps_layered_initializer`** — Choose this to fix D at 2 or 3 and explore how the number of circuit layers affects fidelity.

## Install once

Use Python 3.10 or newer. With Git installed, run this in the Python environment where you want to use the library.

```bash
python -m pip install git+https://github.com/aizzen3/adaptive-mps-initializer.git
```

If you already have the source code, run `python -m pip install .` from the repository root instead. Either command installs both Python packages and their dependencies.

## Prepare a circuit

Run this in a Python script or notebook in the same environment.

```python
import numpy as np
from mps_initializer import prepare_from_function

result = prepare_from_function(
    lambda x: np.sin(2 * np.pi * x),
    n_qubits=8,
    fidelity_threshold=0.999,
)

circuit = result["circuit"]
report = result["report"]
print("Bond dimension", report["chosen_max_bond_dim"])
print("Circuit fidelity", report["circuit_preparation_fidelity"])
print(circuit.draw("text"))
```

This samples 256 amplitudes on the default interval from 0 to 1. The circuit can include extra bond qubits. Use `result["mps"]` to access the compressed state or `circuit.draw("mpl")` for a graphical diagram.

## What should I import?

### Adaptive preparation and analysis · `mps_initializer`

Use `from mps_initializer import prepare_from_statevector` or replace the name with any entry below.

| Import | What it does |
|---|---|
| `prepare_from_function` | Samples a function on 2ⁿ points and returns a circuit, compressed MPS and report. |
| `prepare_from_statevector` | Returns the same outputs from amplitudes of length 2ⁿ. Try `prepare_from_statevector([1, 0, 0, 1])` for a Bell state. |
| `QuantumState` | Validates and normalizes amplitudes and provides the qubit count. |
| `statevector_from_function` | Returns the statevector, sample points and function values. |
| `statevector_to_mps` | Decomposes a statevector into MPS tensors with an optional bond dimension limit. |
| `analyze_statevector` | Reports bond dimensions, entanglement and compression results. |
| `state_fidelity` | Compares two states. A fidelity of 1 means a perfect match. |
| `physical_statevector_from_mps_circuit` | Extracts the physical statevector and measures leakage into other bond states. |

`adaptive_mps_from_function` and `adaptive_mps_from_statevector` are aliases for the corresponding `prepare_*` functions.

### Fixed bond dimension and layers · `mps_layered_initializer`

Start with `from mps_layered_initializer import simulate_bond2, simulate_bond3`. Both take a function and `n_qubits`, try layer counts up to `max_layers`, and return the highest-fidelity result. Check `result["report"]["scan_history"]` to compare fidelity, circuit depth and gate counts.

| Import | What it does |
|---|---|
| `simulate_bond2` | Scans D = 2 circuits, up to 20 layers by default. |
| `simulate_bond3` | Tests one D = 3 layer by default. Increase `max_layers` to scan more. |
| `repeated_bond2_layers_from_function`, `repeated_bond2_layers_from_statevector` | Builds successive D = 2 layers and returns the layer history. |
| `repeated_bond3_layers_from_function`, `repeated_bond3_layers_from_statevector` | Builds successive D = 3 layers and returns the layer history. |
| `bond3_ancilla_layer_from_function`, `bond3_ancilla_layer_from_statevector` | Builds a single D = 3 layer using auxiliary qubits. |

All layered functions return a dictionary with `circuit`, `prepared_statevector` and `report`. Read the achieved fidelity with `result["report"]["fidelity"]`.
