"""
rates.py — Downlink Rate & Precoding Utilities
================================================
Implements the rate expressions from Section III-A:

  R_{m->k}(v_m)  : rate for user k served by AP m        (Eq.4)
  R_k            : combined rate for user k across all APs (Eq.5)
  v_MR_m         : max-ratio precoding, used during Stage 1 (Section IV-A)
  ideal_cap(H,m) : eigenvalue-based ideal capacity Phi    (Eqs.14, 18)
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))


import numpy as np
from config import N_AP, N_user, N_Tx, rho, mu_d


# ── Downlink rates ────────────────────────────────────────────────────────────

def rate_mk(H: np.ndarray, m: int, k: int, V: np.ndarray) -> float:
    """Single-AP downlink rate  R_{m->k}  (Eq.4).

    R = log2( 1 + rho*|h^T_{m,k} v_m|^2
                  / (rho * sum_{n!=m} mu_{n,k}*|h^T_{n,k} v_n|^2 + 1) )

    Parameters
    ----------
    H : channel matrix  (N_AP, N_user, N_Tx)
    m : AP index
    k : user index
    V : precoding matrix  (N_AP, N_Tx)

    Returns
    -------
    rate : float  (bps/Hz)
    """
    signal = rho * abs(H[m, k] @ V[m]) ** 2
    interf = sum(rho * mu_d * abs(H[n, k] @ V[n]) ** 2
                 for n in range(N_AP) if n != m)
    return float(np.log2(1.0 + signal / (interf + 1.0)))


def rate_user_k(H: np.ndarray, k: int, V: np.ndarray, gamma: np.ndarray) -> float:
    """Combined user rate  R_k  from all assigned APs  (Eq.5).

    R_k = log2( 1 + sum_{m in A_k} rho*|h^T_{m,k} v_m|^2
                    / (rho * sum_{n not in A_k} mu_{n,k}*|h^T_{n,k} v_n|^2 + 1) )

    Returns 0 if user k has no assigned AP.
    """
    Am = [m for m in range(N_AP) if gamma[m, k] == 1]
    if not Am:
        return 0.0
    signal = sum(rho * abs(H[m, k] @ V[m]) ** 2 for m in Am)
    interf = sum(rho * mu_d * abs(H[n, k] @ V[n]) ** 2
                 for n in range(N_AP) if n not in Am)
    return float(np.log2(1.0 + signal / (interf + 1.0)))


def sum_rate(H: np.ndarray, V: np.ndarray, gamma: np.ndarray) -> float:
    """Total sum rate across all users."""
    return sum(rate_user_k(H, k, V, gamma) for k in range(N_user))


def min_rate(H: np.ndarray, V: np.ndarray, gamma: np.ndarray) -> float:
    """Min user rate — the max-min optimisation objective  (Eq.6a)."""
    rates = [rate_user_k(H, k, V, gamma) for k in range(N_user)]
    return float(min(rates))


# ── Precoding ─────────────────────────────────────────────────────────────────

def mr_precoding(H: np.ndarray) -> np.ndarray:
    """Maximum-ratio precoding  v^MR_m = h*_m / ||h*_m||  (Section IV-A).

    Used during Stage 1 (cloud training) to keep precoding static
    while optimising transmitter-user assignment.

    Returns
    -------
    V : complex array of shape (N_AP, N_Tx),  ||v_m|| = 1 for each m
    """
    V = np.zeros((N_AP, N_Tx), dtype=complex)
    for m in range(N_AP):
        h = np.conj(H[m].mean(axis=0))           # average over users
        V[m] = h / (np.linalg.norm(h) + 1e-12)
    return V


# ── Ideal capacity reference ──────────────────────────────────────────────────

def ideal_capacity(H: np.ndarray, m: int) -> float:
    """Ideal (interference-free) capacity reference  Phi  (Eqs.14, 18).

    Phi = -sum_i  log2( 1 + lambda_i / N_lambda * rho )

    where { lambda_i } are eigenvalues of  H_m @ H_m^dag,
    and N_lambda is their count.

    Returned as a negative float so it can be used directly as the
    reward target in the loss functions (Eqs.13, 17).
    """
    gram = H[m] @ H[m].conj().T                  # (N_user, N_user)
    lams = np.maximum(np.real(np.linalg.eigvalsh(gram)), 0.0)
    N_lam = len(lams) + 1e-9
    return -float(sum(np.log2(1.0 + l / N_lam * rho) for l in lams))
