"""
trainer.py — Two-Stage QNN Training Pipeline
=============================================
Implements Algorithm 1 from the paper:

  Phase 0 : Dataset generation
  Phase 1 : Cloud QNN training  (Algorithm 2)
  Phase 2 : Edge QNN training   (Algorithm 3)
  Deploy  : Inference on new channel realisations

Learning rate schedule  (Section V):
    μ_i = μ_base / sqrt(episode + 1)    — decaying step size
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))


import numpy as np
from tqdm import tqdm

from config import (N_AP, N_user, N_Tx, N_data, N_epoch, lr_base, BATCH, SEED)
from channel_model import make_dataset, generate_channel, add_csi_noise
from rates import mr_precoding, sum_rate
from cloud_qnn import CloudQNN
from edge_qnn   import EdgeQNN


def train(verbose: bool = True) -> dict:
    """Run the full two-stage QNN training protocol (Algorithm 1).

    Parameters
    ----------
    verbose : print progress if True

    Returns
    -------
    results : dict with keys
        'cloud'       : trained CloudQNN instance
        'edges'       : list of trained EdgeQNN instances (one per AP)
        'cloud_losses': list of per-episode cloud training losses
        'edge_losses' : list (N_AP) of per-episode edge training losses
    """
    np.random.seed(SEED)

    if verbose:
        print("=" * 62)
        print("  Non-Centralized QNN for Cell-Free MIMO  (Narottama 2026)")
        print("=" * 62)
        print(f"  Cloud backend  : Qiskit AerSimulator (statevector)")
        print(f"  Edge backend   : PennyLane default.qubit (parameter-shift)")
        print(f"  N_AP={N_AP}  N_user={N_user}  N_Tx={N_Tx}")
        print(f"  N_epoch={N_epoch}  N_data={N_data}  lr_base={lr_base}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    if verbose:
        print("\n  Generating channel dataset ...")
    dataset = make_dataset(N_data)

    # ── Model init ────────────────────────────────────────────────────────────
    cloud = CloudQNN(seed=SEED)
    edges = [EdgeQNN(m, seed=SEED + m) for m in range(N_AP)]

    # ── Phase 1: Cloud QNN  (Algorithm 2) ─────────────────────────────────────
    if verbose:
        print("\n── Phase 1: Cloud QNN Training (Algorithm 2) ──")
        print("   Library: Qiskit  |  Simulator: AerSimulator statevector")
        print("   Gates: HGate, RZGate (encoding), RYGate (weights), CZGate, CXGate")

    cloud_losses = []
    ep_iter = tqdm(range(N_epoch), desc="  Cloud", disable=not verbose)
    for ep in ep_iter:
        lr     = lr_base / np.sqrt(ep + 1)          # decaying LR (Section V)
        idx    = np.random.choice(len(dataset), min(BATCH, len(dataset)),
                                  replace=False)
        ep_ls  = []
        for i in idx:
            _, H_hat     = dataset[i]
            L, _         = cloud.train_step(H_hat, lr)
            ep_ls.append(L)

        mean_L = float(np.mean(ep_ls))
        cloud_losses.append(mean_L)
        ep_iter.set_postfix({'loss': f'{mean_L:.3f}', 'lr': f'{lr:.5f}'})

    # ── Phase 2: Edge QNNs  (Algorithm 3) ─────────────────────────────────────
    if verbose:
        print("\n── Phase 2: Edge QNN Training (Algorithm 3) ──")
        print("   Library: PennyLane  |  Device: default.qubit")
        print("   Gates: qml.Hadamard, qml.RZ (encoding), qml.RY (weights), qml.CZ")
        print("   Gradient: qml.grad with diff_method='parameter-shift' (Appendix B)")

    edge_losses = [[] for _ in range(N_AP)]
    ep_iter2 = tqdm(range(N_epoch), desc="  Edges", disable=not verbose)
    for ep in ep_iter2:
        lr    = lr_base / np.sqrt(ep + 1)
        idx   = np.random.choice(len(dataset), min(BATCH, len(dataset)),
                                 replace=False)
        ep_ls = [[] for _ in range(N_AP)]

        for i in idx:
            _, H_hat = dataset[i]

            # Cloud infers assignment  (step 5 in Algorithm 1)
            gamma    = cloud.infer(H_hat)

            # Initialise V_all with max-ratio precoding
            V_all    = mr_precoding(H_hat)

            # Each edge trains on its own AP independently (parallel in practice)
            for m, edge in enumerate(edges):
                L, v_m   = edge.train_step(H_hat, gamma, V_all, lr)
                V_all[m] = v_m                             # update for next AP
                ep_ls[m].append(L)

        for m in range(N_AP):
            edge_losses[m].append(float(np.mean(ep_ls[m])))

        avg_L = float(np.mean([edge_losses[m][-1] for m in range(N_AP)]))
        ep_iter2.set_postfix({'avg_loss': f'{avg_L:.3f}', 'lr': f'{lr:.5f}'})

    return {
        'cloud':        cloud,
        'edges':        edges,
        'cloud_losses': cloud_losses,
        'edge_losses':  edge_losses,
    }


def deploy(cloud: CloudQNN, edges: list,
           H: np.ndarray = None) -> dict:
    """Deployment phase of Algorithm 1.

    If H is None, a fresh channel is generated.

    Returns
    -------
    dict with 'gamma', 'V', 'H_hat', 'sum_rate'
    """
    if H is None:
        from channel_model import generate_channel, add_csi_noise
        H_true = generate_channel()
        H_hat  = add_csi_noise(H_true)
    else:
        H_hat = H

    # Step 1: Cloud infers assignment
    gamma = cloud.infer(H_hat)

    # Step 2: Each edge infers its precoding vector in parallel
    V = np.zeros((N_AP, N_Tx), dtype=complex)
    for m, edge in enumerate(edges):
        V[m] = edge.infer(H_hat[m], gamma[m])

    sr = sum_rate(H_hat, V, gamma)
    return {'gamma': gamma, 'V': V, 'H_hat': H_hat, 'sum_rate': sr}
