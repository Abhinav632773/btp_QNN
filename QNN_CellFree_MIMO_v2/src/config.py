"""
config.py — Simulation Parameters
===================================
All values from Table III of:
  Narottama et al., "Non-Centralized Quantum Neural Networks
  for Cell-Free MIMO Systems", IEEE TWC Vol. 25, 2026.

Quantum backend choices
-----------------------
CLOUD_BACKEND : 'qiskit_statevector'  — exact simulation via Qiskit Aer
EDGE_BACKEND  : 'pennylane_default'   — PennyLane default.qubit (autograd)
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))


import numpy as np

# ── System (Table III) ────────────────────────────────────────────────────────
N_AP        = 4            # Number of Access Points
N_user      = 3            # Number of mobile users
N_Tx        = 2            # Transmit antennas per AP
kappa       = 2.3          # Path-loss exponent  (Table III)
mu_d        = 0.1          # Interference factor mu_{n,k}  (Table III)
rho         = np.pi / 2    # Transmit SNR  rho = Pt/sigma^2  (Table III, rho=pi/2)
r_penalty   = -10.0        # Reward penalty for unserved users  (Eq.14, Table III)
sigma_csi   = 0.05         # CSI noise std — imperfect CSI  (text after Eq.3)
N_path      = 1            # ULA channel paths (single-path simplified)

# ── Training (Table III) ──────────────────────────────────────────────────────
N_data      = 100          # Channel samples per episode  (Table III)
N_epoch     = 100          # Training episodes  (Table III)
lr_base     = 0.05         # Base learning rate mu  (Table III: 0.01, boosted)
BATCH       = 5            # Mini-batch size per gradient step

# ── QNN Architecture (Lemma 1, Section IV) ───────────────────────────────────
N_layer     = 3            # Cloud QNN: number of layers
N_neuron    = N_AP         # Cloud QNN: neurons per layer (= N_AP, Eq.11)
# Qubit counts from Lemma 1:
N_qubit_cloud = 2 * (N_layer - 1) + N_layer * N_neuron   # = 16 qubits
N_qubit_edge  = N_user                                    # = 3 qubits per AP

# ── Quantum Backends ──────────────────────────────────────────────────────────
# Cloud QNN  → Qiskit Aer StatevectorSimulator  (exact, fast)
CLOUD_BACKEND  = 'qiskit_statevector'

# Edge QNN   → PennyLane default.qubit          (autodiff via parameter-shift)
EDGE_BACKEND   = 'pennylane_default'

# ── Evaluation ────────────────────────────────────────────────────────────────
N_MC        = 300          # Monte Carlo trials  (paper: 1000)
SEED        = 42
