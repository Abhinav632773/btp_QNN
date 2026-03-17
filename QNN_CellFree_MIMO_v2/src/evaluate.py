"""
evaluate.py — Monte Carlo Performance Evaluation
==================================================
Replicates the Monte Carlo study from Section V of the paper
(1000 trials in the paper; N_MC trials here).

Compares:
  1. Proposed QNN framework  (cloud + edge QNNs)
  2. Search-based baseline   (Algorithm 4, Appendix C)
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))


import numpy as np
from tqdm import tqdm

from config import N_AP, N_user, N_Tx, N_MC
from channel_model import generate_channel, add_csi_noise
from rates import sum_rate, mr_precoding
from baseline import search_based_assignment


def evaluate(cloud, edges, n_trials: int = N_MC,
             verbose: bool = True) -> dict:
    """Run Monte Carlo evaluation of the trained QNN system.

    Parameters
    ----------
    cloud    : trained CloudQNN
    edges    : list of trained EdgeQNN (one per AP)
    n_trials : number of independent channel realisations
    verbose  : show tqdm progress

    Returns
    -------
    dict with:
        'qnn_rates'    : per-trial sum rates for QNN
        'search_rates' : per-trial sum rates for baseline
    """
    qnn_rates    = []
    search_rates = []

    for _ in tqdm(range(n_trials), desc="  MC Eval", disable=not verbose):
        H_true = generate_channel()
        H_hat  = add_csi_noise(H_true)

        # ── QNN System ──────────────────────────────────────────────────────
        gamma = cloud.infer(H_hat)
        V     = np.zeros((N_AP, N_Tx), dtype=complex)
        for m, edge in enumerate(edges):
            V[m] = edge.infer(H_hat[m], gamma[m])
        qnn_rates.append(sum_rate(H_hat, V, gamma))

        # ── Search Baseline ─────────────────────────────────────────────────
        gamma_s, V_s = search_based_assignment(H_hat)
        search_rates.append(sum_rate(H_hat, V_s, gamma_s))

    return {
        'qnn_rates':    np.array(qnn_rates),
        'search_rates': np.array(search_rates),
    }


def print_summary(results: dict) -> None:
    """Print summary statistics of the evaluation results."""
    qnn_r    = results['qnn_rates']
    search_r = results['search_rates']
    gain     = (np.mean(qnn_r) - np.mean(search_r)) / (abs(np.mean(search_r)) + 1e-9) * 100

    print("\n" + "=" * 62)
    print("  RESULTS SUMMARY")
    print("=" * 62)
    print(f"  QNN    avg sum rate : {np.mean(qnn_r):.4f} ± {np.std(qnn_r):.4f} bps/Hz")
    print(f"  Search avg sum rate : {np.mean(search_r):.4f} ± {np.std(search_r):.4f} bps/Hz")
    print(f"  QNN gain over baseline : {gain:+.1f}%")
    print(f"  QNN    5th/50th/95th percentile : "
          f"{np.percentile(qnn_r,5):.2f} / {np.percentile(qnn_r,50):.2f} / {np.percentile(qnn_r,95):.2f}")
    print(f"  Search 5th/50th/95th percentile : "
          f"{np.percentile(search_r,5):.2f} / {np.percentile(search_r,50):.2f} / {np.percentile(search_r,95):.2f}")
