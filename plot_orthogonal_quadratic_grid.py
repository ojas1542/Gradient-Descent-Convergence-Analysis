"""
plot_orthogonal_quadratic_grid.py

Produces TWO 3x3 grids of training log loss plots for:
    - Regime:     orthogonal
    - Activation: quadratic
    - Rows:       width m in [5, 10, 25]
    - Columns:    noise variance in [0.0, 0.25, 1.0]

Grid 1 (orthogonal_quadratic_3x3_raw.png):      raw training log loss
Grid 2 (orthogonal_quadratic_3x3_ergodic.png):  ergodic averaged log loss

Y-axis is log(loss) so values are negative when loss < 1, matching
the plots produced by run_experiment.py.  Each subplot has its own
independent y-axis.

Usage:
    python plot_orthogonal_quadratic_grid.py
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import math
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.two_layer_NN import TwoLayerNN
from models.train_NN import train, ergodic_losses
from utils.data import orthogonal_data
from utils.plots import COLORS

# ── Experiment constants (must match run_experiment.py) ──────────────────────
D          = 100
EPOCHS     = 70
NOISE_VARS = [0.0, 0.25, 1.0]
Ms         = [5, 10, 25]
REGIME     = "orthogonal"
ACTIVATION = "quadratic"

TARGET_AS = {
    5:  [0.3, 0.9, 1.0, 1.2, 1.8],
    10: [0.3, 0.9, 1.0, 1.2, 1.8],
    25: [0.3, 0.9, 1.0, 1.2, 1.6],
}

PHASE_NAMES = ["Monotonic", "Catapult", "Catapult(max)", "Periodic", "Chaotic"]

N_TRAIN = 80
N_TEST  = 80


# ── Helper: safe log ─────────────────────────────────────────────────────────
def to_log_loss(losses):
    """
    Convert a list/tensor of raw loss values to log(loss).
    Matches what run_experiment.py plots on its log-scale y-axis.
    Values < 1 become negative, which is the expected behaviour.
    """
    return [math.log(max(v, 1e-12)) for v in losses]


# ── Helper: compute etas ─────────────────────────────────────────────────────
def compute_etas(X, y, m):
    norms_sq = (X ** 2).sum(dim=1)
    y_max    = (norms_sq * y).max().item()
    scale    = (m ** 0.5) * D * N_TRAIN
    return [(a * scale) / (2 * y_max) for a in TARGET_AS[m]]


# ── Collect results for every (m, sigma) cell ────────────────────────────────
def collect_results():
    """
    Returns a nested dict:
        results[m][sigma] = {
            "log_train_losses":         list of log-loss arrays (one per phase),
            "log_ergodic_train_losses": list of ergodic log-loss arrays,
            "labels":                   list of legend strings,
        }
    """
    results = {}

    for m in Ms:
        results[m] = {}
        for sigma in NOISE_VARS:
            print(f"\n  m={m} | sigma²={sigma}")

            data = orthogonal_data(N_TRAIN, D, m, sigma=sigma)
            etas = compute_etas(data["X"], data["y"], m)

            log_train_losses         = []
            log_ergodic_train_losses = []

            for eta in tqdm(etas, desc=f"    m={m} sigma={sigma} step-sizes"):
                model = TwoLayerNN(d=D, m=m, activation=ACTIVATION)

                out = train(
                    model  = model,
                    X      = data["X"],
                    y      = data["y"],
                    X_test = data["X"],
                    y_test = data["y"],
                    eta    = eta,
                    epochs = EPOCHS,
                )

                erg = ergodic_losses(
                    model       = model,
                    checkpoints = out["checkpoints"],
                    X           = data["X"],
                    y           = data["y"],
                )

                # convert to log scale here so both grids use the same values
                log_train_losses.append(to_log_loss(out["train_losses"]))
                log_ergodic_train_losses.append(to_log_loss(erg))

            labels = [
                f"η={eta:.3g} ({name})"
                for eta, name in zip(etas, PHASE_NAMES)
            ]

            results[m][sigma] = {
                "log_train_losses":         log_train_losses,
                "log_ergodic_train_losses": log_ergodic_train_losses,
                "labels":                   labels,
            }

    return results


# ── Generic 3×3 grid drawer ──────────────────────────────────────────────────
def draw_grid(results, loss_key, suptitle, out_path):
    """
    loss_key  : "log_train_losses" or "log_ergodic_train_losses"
    suptitle  : figure title string
    out_path  : filename to save
    """
    n_rows = len(Ms)
    n_cols = len(NOISE_VARS)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        # NO sharey — every subplot keeps its own y scale
    )

    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.01)

    x_axis = list(range(EPOCHS))

    for row_idx, m in enumerate(Ms):
        for col_idx, sigma in enumerate(NOISE_VARS):
            ax     = axes[row_idx][col_idx]
            cell   = results[m][sigma]
            losses = cell[loss_key]
            labels = cell["labels"]

            for phase_idx, (loss_curve, label) in enumerate(
                zip(losses, labels)
            ):
                color = COLORS[phase_idx] if phase_idx < len(COLORS) else None

                ax.plot(
                    x_axis, loss_curve,
                    color     = color,
                    linewidth = 1.5,
                    label     = label,
                )

            ax.set_xlabel("Iterations",  fontsize=9)
            ax.set_ylabel("Log Loss",    fontsize=9)
            ax.set_title(
                f"Width m={m} | σ²={sigma}",
                fontsize=10,
                fontweight="bold",
            )

            ax.autoscale(axis="y")
            ax.tick_params(labelsize=8)

            # one shared legend — top-right of the first row, last column
            if row_idx == 0 and col_idx == n_cols - 1:
                ax.legend(
                    fontsize       = 7,
                    loc            = "upper right",
                    framealpha     = 0.7,
                    title          = "Phase",
                    title_fontsize = 8,
                )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved → {out_path}")
    plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Collecting results for orthogonal + quadratic …")
    results = collect_results()

    print("\nDrawing Grid 1 — raw training log loss …")
    draw_grid(
        results   = results,
        loss_key  = "log_train_losses",
        suptitle  = (
            f"Training Log Loss — {REGIME} data, {ACTIVATION} activation"
        ),
        out_path  = "orthogonal_quadratic_3x3_raw.png",
    )

    print("\nDrawing Grid 2 — ergodic averaged log loss …")
    draw_grid(
        results   = results,
        loss_key  = "log_ergodic_train_losses",
        suptitle  = (
            f"Ergodic Training Log Loss — {REGIME} data, {ACTIVATION} activation"
        ),
        out_path  = "orthogonal_quadratic_3x3_ergodic.png",
    )

    print("\nDone! Two PNG files saved in your STA_243 folder.")
