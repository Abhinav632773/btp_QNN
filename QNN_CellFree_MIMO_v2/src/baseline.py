"""
baseline.py — Search-Based Assignment Baseline
================================================
Implements Algorithm 4 (Appendix C) from the paper:

  Greedy iterative search that assigns each AP to the user
  with the highest received SINR.

  For comparison with the QNN framework in Fig. 4.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))


import numpy as np
from config import N_AP, N_user, N_Tx
from rates import rate_mk, mr_precoding


def search_based_assignment(H: np.ndarray) -> tuple:
    """Algorithm 4: greedy max-SINR transmitter-user assignment.

    For each iteration:
      For each user k:
        Find AP j* = argmax_j  Γ_{j->k}  where j not yet assigned
        Set γ_{j*, k} = 1

    Uses max-ratio precoding v^MR throughout  (Appendix C).

    Parameters
    ----------
    H : channel estimate  (N_AP, N_user, N_Tx)

    Returns
    -------
    gamma : binary assignment matrix  (N_AP, N_user)
    V_mr  : max-ratio precoding       (N_AP, N_Tx)
    """
    V_mr    = mr_precoding(H)
    gamma   = np.zeros((N_AP, N_user), dtype=int)
    assigned = set()                                    # set S in Algorithm 4

    while len(assigned) < N_AP:
        for k in range(N_user):
            best_j, best_sinr = -1, -np.inf
            for j in range(N_AP):
                if j in assigned:
                    continue
                # Γ_{j->k}: received SINR at user k from AP j  (Appendix C)
                sinr = rate_mk(H, j, k, V_mr)
                if sinr > best_sinr:
                    best_sinr = sinr
                    best_j    = j
            if best_j >= 0:
                gamma[best_j, k] = 1
                assigned.add(best_j)
            if len(assigned) >= N_AP:
                break

    return gamma, V_mr
