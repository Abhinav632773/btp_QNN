"""
plot.py — Result Visualisation
================================
Generates plots matching Figures 4, 5, and 6 from the paper:

  Fig 4 : Achieved user sum rate  (QNN vs search baseline)
  Fig 5 : Cloud QNN training loss (transmitter-user assignment)
  Fig 6 : Edge QNN training loss  (transmit precoding per AP)
  Extra : CDF of user sum rate

Saved to: results/qnn_results.png
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))


import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

from config import N_AP, N_user, N_Tx, kappa, rho, mu_d, N_epoch

PALETTE = ['#58a6ff', '#ff7b72', '#ffa657', '#3fb950', '#d2a8ff']
BG      = '#161b22'
FIG_BG  = '#0d1117'
GRID    = '#30363d'
TXT     = '#e6edf3'
AX_LBL  = '#8b949e'


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(BG)
    ax.set_title(title, color=TXT,    fontsize=10, fontweight='bold', pad=8)
    ax.set_xlabel(xlabel, color=AX_LBL, fontsize=9)
    ax.set_ylabel(ylabel, color=AX_LBL, fontsize=9)
    ax.tick_params(colors=AX_LBL, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.grid(True, color=GRID, linestyle='--', alpha=0.6, lw=0.7)
    ax.legend(facecolor='#21262d', edgecolor=GRID, labelcolor=TXT, fontsize=8)


def plot_results(cloud_losses: list,
                 edge_losses:  list,
                 qnn_rates:    np.ndarray,
                 search_rates: np.ndarray,
                 save_path:    str = 'results/qnn_results.png') -> None:
    """Save the 4-panel result figure.

    Parameters
    ----------
    cloud_losses  : list of per-episode cloud training losses
    edge_losses   : list (N_AP) of per-episode edge losses
    qnn_rates     : sum-rate array from QNN  (N_MC,)
    search_rates  : sum-rate array from baseline  (N_MC,)
    save_path     : output path (relative to project root)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig = plt.figure(figsize=(15, 10))
    fig.patch.set_facecolor(FIG_BG)
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)
    ep  = np.arange(1, len(cloud_losses) + 1)

    # ── Fig 4: Sum Rate  ──────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    n_trials = len(qnn_rates)
    ax1.plot(qnn_rates,    color=PALETTE[0], lw=1.2, alpha=0.7,
             label=f'QNN  (μ = {np.mean(qnn_rates):.2f})')
    ax1.plot(search_rates, color=PALETTE[1], lw=1.2, alpha=0.7,
             label=f'Search  (μ = {np.mean(search_rates):.2f})')
    ax1.axhline(np.mean(qnn_rates),    color=PALETTE[0], ls='--', lw=2)
    ax1.axhline(np.mean(search_rates), color=PALETTE[1], ls='--', lw=2)
    ax1.legend()
    _style(ax1, 'Fig 4: Achieved User Sum Rate\n(QNN Framework vs Search Baseline)',
           'Monte Carlo Trial', 'Sum Rate (bps/Hz)')

    # ── Fig 5: Cloud QNN Loss  ────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(ep, cloud_losses, color=PALETTE[2], lw=1.8,
             label='Cloud QNN  (Qiskit AerSimulator)')
    w   = max(1, len(cloud_losses) // 8)
    sm  = np.convolve(cloud_losses, np.ones(w) / w, mode='valid')
    ax2.plot(np.arange(w, len(cloud_losses) + 1), sm,
             color='white', lw=2, ls='--', label=f'Smoothed (w={w})')
    ax2.legend()
    _style(ax2,
           'Fig 5: Cloud QNN Training Loss\n'
           'Qiskit: H + RZ + RY + CZ + CX gates\n'
           'Gradient: parameter-shift rule',
           'Training Episode', 'L_assign')

    # ── Fig 6: Edge QNN Loss  ─────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    for m in range(N_AP):
        ax3.plot(ep, edge_losses[m],
                 color=PALETTE[m % len(PALETTE)], lw=1.4, alpha=0.8,
                 label=f'AP {m + 1}')
    avg_edge = np.mean(edge_losses, axis=0)
    ax3.plot(ep, avg_edge, color='white', lw=2.2, ls='--', label='Average')
    ax3.legend()
    _style(ax3,
           'Fig 6: Edge QNN Training Loss\n'
           'PennyLane: Hadamard + RZ + RY + CZ\n'
           'Gradient: qml.grad  parameter-shift',
           'Training Episode', 'L_precode')

    # ── CDF  ──────────────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    for vals, lbl, col in [(qnn_rates,    'QNN Framework', PALETTE[0]),
                            (search_rates, 'Search Baseline', PALETTE[1])]:
        sv  = np.sort(vals)
        cdf = np.arange(1, len(sv) + 1) / len(sv)
        ax4.plot(sv, cdf, color=col, lw=2.5, label=lbl)
    ax4.legend()
    _style(ax4, 'CDF of User Sum Rate', 'Sum Rate (bps/Hz)', 'CDF')

    fig.suptitle(
        f'Non-Centralized QNN for Cell-Free MIMO  '
        f'(Narottama et al., IEEE TWC 2026)\n'
        f'N_AP={N_AP}, N_user={N_user}, N_Tx={N_Tx}, '
        f'κ={kappa}, ρ={rho:.2f}, μ_d={mu_d}  |  '
        f'Cloud: Qiskit Aer  ·  Edge: PennyLane',
        color=TXT, fontsize=10, fontweight='bold', y=0.99
    )

    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  Plot saved → {save_path}")
