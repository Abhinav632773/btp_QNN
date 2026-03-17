"""
edge_qnn.py — Edge QNN via PennyLane
========================================
Implements U^[m] = U_connect^[m](θ) ∘ U_encode^[m](ĥ_m, γ_m)  (Eq.19)

Libraries
---------
  pennylane            : QNode, qml.device, gates, qml.grad
  pennylane.numpy(pnp) : differentiable numpy for trainable parameters

Architecture (Lemma 1 + Eqs.19-20)
------------------------------------
  Qubits   : N_user = 3                             (Lemma 1)
  Encoding : Hadamard + RZ(h_{m,k}) per qubit       (Eq.19)
  Connect  : RY(θ) + CZ chain + wrap CZ + CZ+RY+CZ  (Eq.20)
  Output   : qml.PauliZ expectations → decode → v_m

Training
--------
  Loss     : L_precode = (Q_precode − Φ_precode)²   (Eq.17)
  Reward   : Q_precode = −R_{m->k}(v_m | γ)         (Eq.16)
  Target   : Φ_precode = eigenvalue capacity         (Eq.18)
  Gradient : qml.grad  diff_method='parameter-shift' (Appendix B)
  LR decay : μ_i = μ / sqrt(episode + 1)            (Section V)

Key fix (NonDifferentiableError / ArrayBox fix)
-----------------------------------------------
  ALL constants must be pre-computed as plain Python floats/lists
  BEFORE defining loss_fn — never call pnp.array() or float()
  inside loss_fn because qml.grad traces every operation on theta.
  Only theta and values derived from it via the QNode stay on tape.
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from config import N_AP, N_user, N_Tx
from rates  import rate_mk, ideal_capacity

# Module-level constants from config (imported once)
from config import rho as rho_val, mu_d as mu_d_val


class EdgeQNN:
    """
    Edge Quantum Neural Network for AP m.

    One instance per AP. All N_AP instances trained in parallel (Algorithm 3).

    Parameters
    ----------
    m    : int   AP index (0 … N_AP-1)
    seed : int   RNG seed for parameter initialisation
    """

    def __init__(self, m: int, seed: int = 0):
        self.m      = m
        self.n      = N_user                        # N_user qubits (Lemma 1)

        # θ^[m]_k : one trainable RY angle per qubit (Eq.20)
        rng         = np.random.default_rng(seed)
        self.theta  = pnp.array(
            rng.uniform(-np.pi, np.pi, N_user),
            requires_grad=True
        )

        # PennyLane device — default.qubit: exact statevector simulation
        self.dev    = qml.device('default.qubit', wires=self.n)

        # QNode: circuit + parameter-shift gradient (Appendix B)
        self._qnode = qml.QNode(
            self._circuit,
            self.dev,
            diff_method='parameter-shift'
        )

    # ── Quantum Circuit ───────────────────────────────────────────────────────
    def _circuit(self, theta, enc_angles, gamma_m):
        """
        Full U^[m] circuit  (Eqs.19-20).

        Encoding U^[m]_encode  (Eq.19)
        --------------------------------
          For each qubit k (= user k):
            qml.Hadamard(k)          — superposition
            qml.RZ(h_{m,k}, k)      — encode channel value as rotation
            qml.RZ(pi/4, k)         — encode assignment flag if gamma_m[k]=1

        Connection U^[m]_connect  (Eq.20)
        -----------------------------------
          Step 1 : RY(theta[0]) on qubit 0
          Step 2 : CZ chain  k = 1 .. N_user-1
          Step 3 : RY(theta[k]) on all qubits
          Step 4 : wrap-around CZ(0, N_user-1)
          Step 5 : CZ chain again
          Step 6 : CZ + RY(theta[k]) + CZ  per adjacent qubit pair

        Returns
        -------
        qml.math.stack of PauliZ expectations — shape (N_user,)
        Returned as a stacked tensor so qml.grad can trace through it.
        """

        # ── Encoding (Eq.19) ─────────────────────────────────────────────────
        for k in range(N_user):
            qml.Hadamard(wires=k)                       # H gate  (Appendix A)
            qml.RZ(float(enc_angles[k]), wires=k)       # RZ — channel encoding
            if int(gamma_m[k]) == 1:
                qml.RZ(np.pi / 4, wires=k)             # assignment flag

        # ── Connection (Eq.20) ───────────────────────────────────────────────
        # Step 1
        qml.RY(theta[0], wires=0)

        # Step 2: CZ chain
        for k in range(1, N_user):
            qml.CZ(wires=[k, k - 1])

        # Step 3: RY on all qubits
        for k in range(N_user):
            qml.RY(theta[k], wires=k)

        # Step 4: wrap-around CZ
        if N_user > 1:
            qml.CZ(wires=[0, N_user - 1])

        # Step 5: CZ chain again
        for k in range(1, N_user):
            qml.CZ(wires=[k, k - 1])

        # Step 6: CZ + RY + CZ per pair
        for k in range(1, N_user):
            qml.CZ(wires=[k, k - 1])
            qml.RY(theta[k], wires=k)
            qml.CZ(wires=[k, k - 1])

        # Measurement — stack keeps tensor on autograd tape
        return qml.math.stack(
            [qml.expval(qml.PauliZ(k)) for k in range(N_user)]
        )

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _enc_angles(self, h_m: np.ndarray) -> np.ndarray:
        """Extract plain float encoding angles from channel h_m  (Eq.19)."""
        return np.array([float(np.real(h_m[k, 0])) for k in range(N_user)])

    # ── Forward pass (inference only) ─────────────────────────────────────────
    def forward(self, h_m: np.ndarray, gamma_m: np.ndarray) -> np.ndarray:
        """
        Run QNN circuit and return PauliZ expectations as plain numpy array.
        Safe to call float() here because we are NOT inside qml.grad.

        Returns
        -------
        meas : float array shape (N_user,), values in [-1, 1]
        """
        enc  = self._enc_angles(h_m)
        meas = self._qnode(self.theta, enc, gamma_m)
        return np.array([float(x) for x in meas])

    # ── Precoding decoder (inference only) ────────────────────────────────────
    def decode_precoding(self, meas: np.ndarray) -> np.ndarray:
        """
        Decode plain float measurements → normalised complex v_m ∈ C^{N_Tx}.

        Real and imaginary components paired from adjacent measurements.
        Normalised to satisfy power constraint ||v_m||² ≤ 1  (Eq.15b).

        Safe to use np.array / float here — called outside qml.grad only.
        """
        meas_np = np.array([float(x) for x in meas])
        v = np.array([
            meas_np[j % N_user] + 1j * meas_np[(j + 1) % N_user]
            for j in range(N_Tx)
        ])
        return v / (np.linalg.norm(v) + 1e-12)         # Eq.15b normalisation

    # ── Loss (plain float, for logging) ───────────────────────────────────────
    def compute_loss(self, H: np.ndarray, gamma: np.ndarray,
                     V_all: np.ndarray) -> float:
        """
        L_precode = (Q_precode − Φ_precode)²   (Eq.17)
        Q_precode = −R_{m->k}(v_m | γ)          (Eq.16)
        Φ_precode = eigenvalue capacity           (Eq.18)
        """
        ak  = int(np.where(gamma[self.m] == 1)[0][0]) if gamma[self.m].any() else 0
        Q   = -rate_mk(H, self.m, ak, V_all)
        Phi = ideal_capacity(H, self.m)
        return float((Q - Phi) ** 2)

    # ── PennyLane Gradient via Parameter-Shift ─────────────────────────────────
    def _pennylane_grad(self, h_m: np.ndarray, gamma_m: np.ndarray,
                        H: np.ndarray, gamma: np.ndarray,
                        V_all: np.ndarray) -> np.ndarray:
        """
        Compute ∇_θ L_precode using qml.grad (parameter-shift, Appendix B).

        CRITICAL RULES to avoid NonDifferentiableError / ArrayBox TypeError:
        ------------------------------------------------------------------
        1. Pre-compute ALL constants outside loss_fn as plain Python
           floats or lists — NEVER call pnp.array() inside loss_fn.
        2. NEVER call float() or np.array() on anything derived from
           theta inside loss_fn — those are ArrayBox objects.
        3. Use qml.math.log / qml.math.sqrt inside loss_fn (not np.log).
        4. Only theta flows through the autograd tape.
        """

        # ── Pre-compute ALL constants as plain Python ─────────────────────────
        enc      = self._enc_angles(h_m)               # plain numpy array
        m        = self.m
        ak       = int(np.where(gamma[m] == 1)[0][0]) if gamma[m].any() else 0

        Phi      = float(ideal_capacity(H, m))          # plain float constant
        log2     = float(np.log(2.0))                   # plain float constant

        # Channel as plain Python lists (not pnp — constants)
        hr = np.real(H[m, ak]).tolist()                 # list of plain floats
        hi = np.imag(H[m, ak]).tolist()                 # list of plain floats

        # Interference from all other APs — plain float (constant w.r.t. theta)
        interf_val = float(sum(
            rho_val * mu_d_val * abs(np.dot(H[n, ak], V_all[n])) ** 2
            for n in range(N_AP) if n != m
        ))

        # ── loss_fn — only theta is differentiated ────────────────────────────
        def loss_fn(theta):
            """
            Everything here must stay differentiable w.r.t. theta.
            meas = f(theta) via QNode — do NOT call float() on meas.
            All other values are plain Python scalars/lists (safe).
            """
            # Circuit output — shape (N_user,), on autograd tape
            meas = self._qnode(theta, enc, gamma_m)

            # Decode to normalised I/Q — using list comprehensions (safe)
            # meas[k] is an ArrayBox — arithmetic ops are fine, float() is NOT
            r = [meas[j % N_user]       for j in range(N_Tx)]  # real parts
            i = [meas[(j+1) % N_user]   for j in range(N_Tx)]  # imag parts

            # Norm: use qml.math for differentiable sqrt/sum
            norm = qml.math.sqrt(
                sum(r[j]**2 + i[j]**2 for j in range(N_Tx))
            ) + 1e-12

            vr = [r[j] / norm for j in range(N_Tx)]    # normalised real
            vi = [i[j] / norm for j in range(N_Tx)]    # normalised imag

            # Signal power: rho * |h^T v_m|^2
            # hr, hi are plain Python lists — safe to multiply with ArrayBox
            dot_r  = sum(hr[j]*vr[j] - hi[j]*vi[j] for j in range(N_Tx))
            dot_i  = sum(hr[j]*vi[j] + hi[j]*vr[j] for j in range(N_Tx))
            signal = rho_val * (dot_r**2 + dot_i**2)   # rho_val = plain float

            # SINR — interf_val is plain float, signal is on tape
            sinr = signal / (interf_val + 1.0)

            # Rate using qml.math.log (not np.log — that breaks on ArrayBox)
            R_mk = qml.math.log(1.0 + sinr) / log2     # log2 = plain float

            # Loss: (Q − Phi)² — Phi is plain float
            return (-R_mk - Phi) ** 2

        # Compute gradient via parameter-shift rule
        grad_fn = qml.grad(loss_fn)
        return np.array(grad_fn(self.theta))

    # ── Training Step ─────────────────────────────────────────────────────────
    def train_step(self, H: np.ndarray, gamma: np.ndarray,
                   V_all: np.ndarray, lr: float) -> tuple:
        """
        One gradient-descent step for AP m  (Algorithm 3).

        Parameters
        ----------
        H     : full channel  (N_AP, N_user, N_Tx)
        gamma : current assignment matrix  (N_AP, N_user)
        V_all : current precoding matrix   (N_AP, N_Tx)
        lr    : current learning rate (decayed by trainer)

        Returns
        -------
        loss  : float
        v_new : updated normalised precoding vector for AP m
        """
        h_m     = H[self.m]
        gamma_m = gamma[self.m]

        # Gradient via parameter-shift
        grad       = self._pennylane_grad(h_m, gamma_m, H, gamma, V_all)

        # SGD update — keep requires_grad=True for next iteration
        self.theta = pnp.array(self.theta - lr * grad, requires_grad=True)

        # Get updated precoding and loss for logging
        meas   = self.forward(h_m, gamma_m)
        v_new  = self.decode_precoding(meas)
        V_new  = V_all.copy()
        V_new[self.m] = v_new
        loss   = self.compute_loss(H, gamma, V_new)

        return loss, v_new

    # ── Deployment Inference ──────────────────────────────────────────────────
    def infer(self, h_m: np.ndarray, gamma_m: np.ndarray) -> np.ndarray:
        """
        Deployment phase: run trained circuit → decode → v_m  (Algorithm 1).

        Returns
        -------
        v_m : normalised complex precoding vector, shape (N_Tx,)
        """
        meas = self.forward(h_m, gamma_m)
        return self.decode_precoding(meas)
