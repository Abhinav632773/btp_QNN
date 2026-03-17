# Non-Centralized QNN for Cell-Free MIMO Systems

> **Reference:** Narottama et al., *"Non-Centralized Quantum Neural Networks for Cell-Free MIMO Systems"*, IEEE TWC Vol. 25, 2026.

---

## Quick Start (Windows)

```powershell
# Step 1: Double-click setup_windows.bat   (installs everything)
#         OR open PowerShell here and run:

python -m pip install qiskit qiskit-aer pennylane pennylane-qiskit tqdm numpy matplotlib scipy pytest

# Step 2: Run the project
python main.py

# Step 3: Run unit tests
python -m pytest tests\ -v
```

### If `python` is not recognised:
1. Download Python from https://www.python.org/downloads/
2. During install: **tick "Add Python to PATH"**
3. Restart PowerShell, then try again

---

## Quick Start (Mac / Linux)

```bash
pip3 install -r requirements.txt
python3 main.py
python3 -m pytest tests/ -v
```

---

## Project Structure

```
QNN_CellFree_MIMO_v2\
│
├── main.py                  ← Run this  (python main.py)
├── setup_windows.bat        ← Double-click to install deps on Windows
├── setup_windows.ps1        ← PowerShell installer (alternative)
├── requirements.txt         ← All Python dependencies
├── README.md
│
├── src\
│   ├── config.py            ← All parameters from Table III
│   ├── channel_model.py     ← Rayleigh + ULA channel, imperfect CSI (Eq.3)
│   ├── rates.py             ← R_{m→k}, R_k, MR precoding, Phi (Eqs.4-5,14,18)
│   ├── cloud_qnn.py         ← Cloud QNN — QISKIT AerSimulator (Eqs.10-14)
│   ├── edge_qnn.py          ← Edge QNN  — PENNYLANE default.qubit (Eqs.19-20)
│   ├── baseline.py          ← Greedy search baseline (Appendix C, Algo 4)
│   ├── trainer.py           ← Two-stage training (Algorithm 1)
│   ├── evaluate.py          ← Monte Carlo evaluation (Section V)
│   └── plot.py              ← Figs 4, 5, 6 from the paper
│
├── tests\
│   └── test_all.py          ← pytest unit tests
│
├── results\
│   └── qnn_results.png      ← Auto-generated after running main.py
│
└── docs\
    ├── BTP_pdf.pdf
    └── qnn_implementation_guide.docx
```

---

## Library Usage

### Cloud QNN → Qiskit + Qiskit Aer (`src\cloud_qnn.py`)

```python
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import HGate, RZGate, RYGate, CZGate, CXGate
```

| Gate | Paper Equation | Purpose |
|------|---------------|---------|
| `HGate` | Eq.11 | Superposition before encoding |
| `RZGate(phi)` | Eq.11 | Encode channel h_{m,k} as rotation angle |
| `RYGate(theta)` | Eq.12 | **Trainable weights** |
| `CZGate` | Eq.12 | Entangle neurons within a layer |
| `CXGate` | Eq.12 | Connect layers |
| `AerSimulator(statevector)` | — | Exact simulation |

### Edge QNN → PennyLane (`src\edge_qnn.py`)

```python
import pennylane as qml
from pennylane import numpy as pnp

dev   = qml.device('default.qubit', wires=N_user)
qnode = qml.QNode(circuit, dev, diff_method='parameter-shift')
grad  = qml.grad(loss_fn)(theta)
```

| Operation | Paper | Purpose |
|-----------|-------|---------|
| `qml.Hadamard` | Eq.19 | Superposition |
| `qml.RZ(phi)` | Eq.19 | Channel encoding |
| `qml.RY(theta)` | Eq.20 | **Trainable weights** |
| `qml.CZ` | Eq.20 | Entanglement |
| `qml.PauliZ` | — | Measurement |
| `qml.grad` + `parameter-shift` | Appendix B | Gradient |

---

## Parameters (Table III of Paper)

| Parameter | Value | Description |
|-----------|-------|-------------|
| N_AP | 4 | Access Points |
| N_user | 3 | Users |
| N_Tx | 2 | Antennas per AP |
| kappa | 2.3 | Path-loss exponent |
| mu_d | 0.1 | Interference factor |
| rho | pi/2 | Transmit SNR |
| r_penalty | -10 | Penalty (unserved user) |
| N_data | 100 | Samples/episode |
| N_epoch | 100 | Training episodes |
| lr_base | 0.01 | Learning rate |
