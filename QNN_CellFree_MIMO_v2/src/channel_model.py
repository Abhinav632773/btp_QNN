"""
channel_model.py — Cell-Free MIMO Channel Model
=================================================
Implements Eq.3 from the paper:

    h^[j]_{m,k} = (1/sqrt(N_path)) * sum_n  g^[j]_{m,k} * a(phi_n)

where:
    g^[j]_{m,k} ~ CN(0,  d^{-kappa}_{m,k})      Rayleigh gain   (Section V)
    a(phi_n)    = { exp(-i*2*pi*phi_n*z) }        ULA steering    (Eq. after Eq.3)
    z in Z      = { n - 0.5*(N_Tx-1) }            antenna indices

Imperfect CSI (text after Eq.3):
    H_hat = H + n_CSI,   n_CSI ~ CN(0, sigma_csi^2)
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))


import numpy as np
from config import N_AP, N_user, N_Tx, kappa, N_path, sigma_csi


def ula_steering(phi: float, N_Tx: int) -> np.ndarray:
    """ULA steering vector  a(phi) = exp(-i*2*pi*phi*z),  z in Z.

    Parameters
    ----------
    phi   : departure angle (radians, normalised)
    N_Tx  : number of transmit antennas

    Returns
    -------
    a : complex array of shape (N_Tx,)
    """
    Z = np.arange(N_Tx) - 0.5 * (N_Tx - 1)          # Z = {n - 0.5*(N_Tx-1)}
    return np.exp(-1j * 2 * np.pi * phi * Z)


def generate_channel() -> np.ndarray:
    """Generate one realisation of the Cell-Free MIMO channel matrix H.

    Channel model (Eq.3):
        h_{m,k} = (1/sqrt(N_path)) * sum_{n=1}^{N_path}  g_{m,k,n} * a(phi_n)

    Rayleigh gain  g_{m,k,n} ~ CN(0, d^{-kappa}_{m,k})
    Normalised distance  d_{m,k} ~ Uniform[0.1, 1]   (Section V)

    Returns
    -------
    H : complex array of shape (N_AP, N_user, N_Tx)
    """
    H = np.zeros((N_AP, N_user, N_Tx), dtype=complex)
    for m in range(N_AP):
        for k in range(N_user):
            d_mk  = np.random.uniform(0.1, 1.0)           # normalised AP-user distance
            sigma = d_mk ** (-kappa / 2)                  # path-loss scaling
            for _ in range(N_path):
                phi = np.random.uniform(-0.5, 0.5)        # random departure angle
                a   = ula_steering(phi, N_Tx)
                g   = (np.random.randn() + 1j * np.random.randn()) / np.sqrt(2) * sigma
                H[m, k] += g * a / np.sqrt(N_path)
    return H


def add_csi_noise(H: np.ndarray) -> np.ndarray:
    """Add channel estimation noise: H_hat = H + n_CSI  (text after Eq.3).

    n_CSI ~ CN(0, sigma_csi^2)

    Parameters
    ----------
    H : true channel,  shape (N_AP, N_user, N_Tx)

    Returns
    -------
    H_hat : noisy channel estimate, same shape
    """
    noise = (np.random.randn(*H.shape) + 1j * np.random.randn(*H.shape))
    noise *= sigma_csi / np.sqrt(2)
    return H + noise


def make_dataset(size: int) -> list:
    """Generate `size` independent (H_true, H_hat) pairs.

    Returns
    -------
    list of (H_true, H_hat) tuples, each array shape (N_AP, N_user, N_Tx)
    """
    dataset = []
    for _ in range(size):
        H_true = generate_channel()
        H_hat  = add_csi_noise(H_true)
        dataset.append((H_true, H_hat))
    return dataset
