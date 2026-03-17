"""
main.py — Entry Point
======================
Run from the QNN_CellFree_MIMO_v2 folder:

    Windows:   python main.py
    Mac/Linux: python3 main.py

If you get ModuleNotFoundError, run setup first:
    Windows:   setup_windows.bat   (double-click it)
    Mac/Linux: pip3 install -r requirements.txt

Reference
---------
  Narottama et al., "Non-Centralized Quantum Neural Networks for
  Cell-Free MIMO Systems", IEEE TWC Vol. 25, 2026.
"""

import sys, os

# Make src/ importable regardless of working directory (Windows safe)
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC  = os.path.join(_HERE, 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# Check dependencies before anything else
def check_deps():
    missing = []
    for pkg, imp in [('numpy','numpy'),('matplotlib','matplotlib'),
                     ('qiskit','qiskit'),('qiskit_aer','qiskit_aer'),
                     ('pennylane','pennylane'),('tqdm','tqdm')]:
        try: __import__(imp)
        except ImportError: missing.append(pkg)
    if missing:
        print("\n" + "="*62)
        print("  MISSING:", ', '.join(missing))
        print("="*62)
        print("\n  Windows: double-click  setup_windows.bat")
        print("  OR run:  python -m pip install " + ' '.join(missing))
        sys.exit(1)

check_deps()

import numpy as np
from config   import N_AP, N_user, N_Tx, SEED
from trainer  import train, deploy
from evaluate import evaluate, print_summary
from plot     import plot_results

np.random.seed(SEED)

RESULTS_DIR  = os.path.join(_HERE, 'results')
RESULTS_PLOT = os.path.join(RESULTS_DIR, 'qnn_results.png')
os.makedirs(RESULTS_DIR, exist_ok=True)

def main():
    results = train(verbose=True)
    cloud, edges = results['cloud'], results['edges']
    cloud_L, edge_L = results['cloud_losses'], results['edge_losses']

    print("\n── Monte Carlo Evaluation ──")
    eval_res = evaluate(cloud, edges, verbose=True)
    print_summary(eval_res)

    print("\n── Example Deployment ──")
    dep = deploy(cloud, edges)
    print(f"\n  Assignment matrix gamma:")
    print(dep['gamma'])
    for m in range(N_AP):
        users = np.where(dep['gamma'][m] == 1)[0]
        print(f"  AP{m+1}: v={np.round(dep['V'][m],3)},  norm={np.linalg.norm(dep['V'][m]):.4f},  user(s){users+1}")
    print(f"  Sum rate: {dep['sum_rate']:.4f} bps/Hz")

    plot_results(cloud_L, edge_L, eval_res['qnn_rates'],
                 eval_res['search_rates'], save_path=RESULTS_PLOT)
    print(f"\n  Plot saved to: {RESULTS_PLOT}")
    print("\n  Done.")

if __name__ == '__main__':
    main()
