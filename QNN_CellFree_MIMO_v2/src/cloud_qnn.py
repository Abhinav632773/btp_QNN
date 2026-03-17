"""
cloud_qnn.py — Cloud QNN via Qiskit
======================================
Implements U_cloud = U_connect(θ) ∘ U_encode(Ĥ)  (Eq.10)

Libraries used
--------------
  qiskit               : QuantumCircuit, QuantumRegister, ClassicalRegister
  qiskit_aer           : AerSimulator (statevector mode) — exact simulation
  qiskit.circuit.library: RZGate, RYGate, CZGate, CXGate, HGate (Appendix A)

Architecture (Lemma 1 + Eqs.10–12)
------------------------------------
  Qubits   : N_qubit_cloud = 2*(N_layer-1) + N_layer*N_neuron   (= 16)
  Encoding : H gate + RZ(h_{m,k}) on qubit m for each AP  (Eq.11)
  Connect  : RY(θ_{l,n}) trainable + CZ neuron + CX layer  (Eq.12)
  Output   : <Z> expectation on first N_AP qubits → decode → γ

Training
--------
  Loss     : L_assign = (Q_assign − Φ_assign)²           (Eq.13)
  Reward   : Q_assign = −min_k R_k(γ | v^MR)             (Eq.14)
  Gradient : parameter-shift rule (Appendix B)
             ∇_θ L = 0.5 * [L(θ+π/2) − L(θ−π/2)]
  LR decay : μ_i = μ / sqrt(episode + 1)                 (Section V)
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))


import numpy as np

# ── Qiskit imports ─────────────────────────────────────────────────────────────
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, ParameterVector
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import Estimator as AerEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.circuit.library import (
    HGate, RZGate, RYGate, CZGate, CXGate
)

from config import N_AP, N_user, N_Tx, N_layer, N_neuron, N_qubit_cloud, r_penalty
from rates import mr_precoding, rate_user_k, ideal_capacity


class CloudQNN:
    """
    Cloud Quantum Neural Network — transmitter-user assignment.

    Uses Qiskit QuantumCircuit with parameterised RY gates as trainable
    weights. The AerSimulator (statevector mode) provides exact expectation
    values without shot noise.

    Parameters
    ----------
    seed : int
        Random seed for parameter initialisation.
    """

    def __init__(self, seed: int = 42):
        self.nq   = N_qubit_cloud                           # 16 qubits (Lemma 1)
        rng       = np.random.default_rng(seed)
        # θ^cloud_{l,n}: shape (N_layer, N_neuron) — trainable RY angles (Eq.12)
        self.theta = rng.uniform(-np.pi, np.pi, (N_layer, N_neuron))
        # Qiskit statevector simulator backend
        self._sim = AerSimulator(method='statevector')

    # ── qubit index helper ────────────────────────────────────────────────────
    def _q(self, layer: int, neuron: int) -> int:
        """Map (layer, neuron) → qubit index in the full register."""
        return layer * N_neuron + neuron

    # ── circuit builder ───────────────────────────────────────────────────────
    def build_circuit(self, H: np.ndarray) -> QuantumCircuit:
        """Construct the full QNN circuit U_cloud for a given channel H.

        Steps
        -----
        1. Encoding  U_encode(Ĥ)  — Eq.11
           For each AP m: apply H gate then RZ(h_{m,k}) for each user k.
        2. Connection U_connect(θ) — Eq.12
           For each layer:
             (a) RY(θ_{l,n}) on each neuron qubit   [trainable weights]
             (b) CZ between adjacent neurons         [neuron entanglement]
             (c) CX from last neuron to first of next layer  [layer connection]

        Parameters
        ----------
        H : channel estimate,  shape (N_AP, N_user, N_Tx)

        Returns
        -------
        qc : QuantumCircuit  (nq qubits, N_AP classical bits for measurement)
        """
        qr = QuantumRegister(self.nq, name='q')
        cr = ClassicalRegister(N_AP, name='c')
        qc = QuantumCircuit(qr, cr)

        # ── Encoding: U_cloud_encode(H_hat)  (Eq.11) ──────────────────────
        # "For each AP m: H gate then RZ(h_{m,k}) on qubit m"
        for m in range(N_AP):
            q = m                                           # qubit m ↔ AP m
            qc.h(qr[q])                                    # Hadamard (superposition)
            for k in range(N_user):
                phi = float(np.real(H[m, k, 0]))           # encode channel as angle
                qc.rz(phi, qr[q])                          # RZ gate  (Eq.11)

        # ── Connection: U_cloud_connect(θ)  (Eq.12) ───────────────────────
        for l in range(N_layer):
            # (a) RY trainable weights — θ^cloud_{l,n}
            for nn in range(N_neuron):
                q = self._q(l, nn)
                if q < self.nq:
                    qc.ry(float(self.theta[l, nn]), qr[q]) # RY(θ)  (Eq.12)

            # (b) CZ: entangle adjacent neurons within layer  (Eq.12)
            for nn in range(N_neuron - 1):
                qa, qb = self._q(l, nn), self._q(l, nn + 1)
                if qa < self.nq and qb < self.nq:
                    qc.cz(qr[qa], qr[qb])                  # CZ gate (Appendix A)

            # (c) CX: connect last neuron of layer l → first of layer l+1 (Eq.12)
            if l < N_layer - 1:
                qa = self._q(l, N_neuron - 1)
                qb = self._q(l + 1, 0)
                if qa < self.nq and qb < self.nq:
                    qc.cx(qr[qa], qr[qb])                  # CNOT/CX (Appendix A)

        return qc

    # ── forward pass (Qiskit statevector) ─────────────────────────────────────
    def forward(self, H: np.ndarray) -> np.ndarray:
        """Run QNN circuit and return ⟨Z⟩ on the first N_AP qubits.

        Uses Qiskit's Statevector for exact simulation (no shot noise).

        Returns
        -------
        outputs : float array of shape (N_AP,),  values in [-1, 1]
        """
        qc = self.build_circuit(H)
        sv = Statevector(qc)                                # exact statevector
        outputs = np.zeros(N_AP)
        for m in range(N_AP):
            # ⟨Z⟩_m = Tr(Z_m ρ) = P(|0⟩) − P(|1⟩)
            probs   = sv.probabilities([m])                 # [P(0), P(1)] for qubit m
            outputs[m] = float(probs[0] - probs[1])
        return outputs

    # ── decoder ───────────────────────────────────────────────────────────────
    def decode(self, outputs: np.ndarray) -> np.ndarray:
        """Decode ⟨Z⟩ outputs → assignment matrix γ ∈ {0,1}^{N_AP×N_user}.

        Mapping (text after Eq.12):
            o_norm = (o_m + 1) / 2          # [-1,1] → [0,1]
            user_m = floor(o_norm * N_user)  # → user index

        Constraint Eq.(6c) / (8c): rho_k ≥ 1 — each user gets ≥ 1 AP.
        Enforced by re-assigning from over-served users.
        """
        gamma = np.zeros((N_AP, N_user), dtype=int)
        for m in range(N_AP):
            o_norm = (outputs[m] + 1.0) / 2.0
            k = int(np.clip(np.floor(o_norm * N_user), 0, N_user - 1))
            gamma[m, k] = 1

        # Enforce: every user must have ≥ 1 AP  (Eq.6c)
        for k in range(N_user):
            if gamma[:, k].sum() == 0:
                counts  = gamma.sum(axis=0)
                rich_k  = int(np.argmax(counts))
                rich_ap = int(np.where(gamma[:, rich_k] == 1)[0][0])
                gamma[rich_ap, rich_k] = 0
                gamma[rich_ap, k]      = 1
        return gamma

    # ── loss / reward ─────────────────────────────────────────────────────────
    def compute_loss(self, H: np.ndarray, gamma: np.ndarray) -> float:
        """Training loss  L_assign  (Eq.13).

            L = ||Q_assign − Φ_assign||²

        Q_assign = −min_k R_k(γ | v^MR)    (Eq.14)
        Φ_assign = mean eigenvalue capacity  (Eq.14, target reference)
        """
        V_mr = mr_precoding(H)
        rates = []
        for k in range(N_user):
            if gamma[:, k].sum() == 0:
                rates.append(r_penalty)                    # penalty for Eq.8c violation
            else:
                rates.append(rate_user_k(H, k, V_mr, gamma))
        Q   = -min(rates)                                  # Eq.14
        Phi = np.mean([ideal_capacity(H, m) for m in range(N_AP)])
        return float((Q - Phi) ** 2)

    # ── parameter-shift gradient ───────────────────────────────────────────────
    def parameter_shift_grad(self, H: np.ndarray) -> np.ndarray:
        """Compute gradient of L_assign via parameter-shift rule (Appendix B).

            ∇_θ L(θ) = 0.5 * [L(θ + π/2) − L(θ − π/2)]
                      = (L⁺ − L⁻) / (2 sin(π/2))    [sin(π/2)=1]
        """
        shift = np.pi / 2
        grad  = np.zeros_like(self.theta)
        for l in range(N_layer):
            for nn in range(N_neuron):
                # L(θ + shift)
                self.theta[l, nn] += shift
                L_plus  = self.compute_loss(H, self.decode(self.forward(H)))
                # L(θ − shift)
                self.theta[l, nn] -= 2 * shift
                L_minus = self.compute_loss(H, self.decode(self.forward(H)))
                # restore
                self.theta[l, nn] += shift
                grad[l, nn] = 0.5 * (L_plus - L_minus)
        return grad

    # ── training step ──────────────────────────────────────────────────────────
    def train_step(self, H: np.ndarray, lr: float) -> tuple:
        """One gradient-descent update on a single channel sample.

        Parameters
        ----------
        H  : channel estimate  (N_AP, N_user, N_Tx)
        lr : current learning rate  (decayed externally)

        Returns
        -------
        loss  : float
        gamma : assignment matrix (N_AP, N_user)
        """
        grad        = self.parameter_shift_grad(H)
        self.theta -= lr * grad                             # SGD update
        outputs     = self.forward(H)
        gamma       = self.decode(outputs)
        loss        = self.compute_loss(H, gamma)
        return loss, gamma

    # ── deployment inference ────────────────────────────────────────────────────
    def infer(self, H: np.ndarray) -> np.ndarray:
        """Deployment phase: run trained circuit and return γ  (Algorithm 1)."""
        return self.decode(self.forward(H))
