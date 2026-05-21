import sys
import os

from utils.plots import plot_phase_comparison, plot_test_losses, COLORS
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from tqdm import tqdm

from models.two_layer_NN import TwoLayerNN
from models.train_NN import train,ergodic_losses
from utils.data import orthogonal_data, gaussian_data

D         = 100       # input dimension
EPOCHS    = 70        # number of gradient descent epochs
NOISE_VARS = [0.0, 0.25, 1.0]

Ms = [5, 10, 25]

# Regime config: data generator + sample sizes
SIM_CONFIGS = {
    "orthogonal": {"data_fn": orthogonal_data, "n_train": 80,   "n_test": 80},
    "gaussian":   {"data_fn": gaussian_data,   "n_train": 5000, "n_test": 500},
}

TARGET_AS = {
    5:  [0.3, 0.9, 1.0, 1.2, 1.8],
    10: [0.3, 0.9, 1.0, 1.2, 1.8],
    25: [0.3, 0.9, 1.0, 1.2, 1.6],
}

ETAS_CONFIG = {
    ("orthogonal", "relu"): {                    # exploratory sweep — same data as orth+quad
        5:  [500, 2000, 10000, 30000, 100000],
        10: [500, 2000, 10000, 30000, 100000],
        25: [500, 2000, 10000, 30000, 100000],
    },
    ("gaussian", "quadratic"): {                 # paper non-orth + quadratic
        5:  [10, 20, 30, 40, 50],
        10: [10, 20, 30, 40, 50],
        25: [12, 24, 36, 48, 60],
    },
    ("gaussian", "relu"): {                      # paper non-orth + ReLU
        5:  [60, 120, 180, 240, 300],
        10: [60, 120, 180, 240, 300],
        25: [60, 120, 180, 240, 300],
    },
}

# (regime, activation) pairs to run
CONFIGS = [
    ("orthogonal", "quadratic"),
    ("orthogonal", "relu"),
    ("gaussian",   "quadratic"),
    ("gaussian",   "relu"),
]

PHASE_NAMES = ["Monotonic", "Catapult", "Catapult(max)", "Periodic", "Chaotic"]


def compute_etas(X, y, m, d, n):
    norms_sq = (X ** 2).sum(dim=1)          # should all be ~1 for orthonormal X
    y_max    = (norms_sq * y).max().item()
    scale    = ((m ** 0.5)*d*n)

    etas = [(a * scale) / (2 * y_max) for a in TARGET_AS[m]]
    return etas


def get_etas(regime, activation, m, data, n_train):
    if (regime, activation) == ("orthogonal", "quadratic"):
        return compute_etas(data["X"], data["y"], m, D, n_train)
    return ETAS_CONFIG[(regime, activation)][m]


def run_width(m, activation, regime) -> None:
    """
    Run simulation for given hidden layer width, activation function, and data regime.
    """

    cfg     = SIM_CONFIGS[regime]
    data_fn = cfg["data_fn"]
    n_train = cfg["n_train"]
    n_test  = cfg["n_test"]

    print(f"\n{'='*60}")
    print(f"  {activation} | {regime} data | m = {m} | n_train = {n_train}")
    print(f"{'='*60}")

    results = {}

    for sigma in NOISE_VARS:
        print(f"\n  Noise variance = {sigma}")

        train_losses         = []
        test_losses          = []
        ergodic_train_losses = []
        ergodic_test_losses  = []

        data      = data_fn(n_train, D, m, sigma=sigma)
        test_data = data_fn(n_test,  D, m, sigma=sigma, U=data["U"], seed=1200)

        etas   = get_etas(regime, activation, m, data, n_train)
        labels = [f"η={eta:.3g} ({name})"
                  for eta, name in zip(etas, PHASE_NAMES)]

        for eta in tqdm(etas, desc="  Step-sizes"):

            model = TwoLayerNN(d=D, m=m, activation=activation)

            out = train(
                model  = model,
                X      = data["X"],
                y      = data["y"],
                X_test = test_data["X"],
                y_test = test_data["y"],
                eta    = eta,
                epochs = EPOCHS,
            )

            erg_loss = ergodic_losses(
                model       = model,
                checkpoints = out["checkpoints"],
                X           = data["X"],
                y           = data["y"]
            )

            erg_test_loss = ergodic_losses(
                model       = model,
                checkpoints = out["checkpoints"],
                X           = test_data["X"],
                y           = test_data["y"]
            )

            train_losses.append(out["train_losses"])
            test_losses.append(out["test_losses"])
            ergodic_train_losses.append(erg_loss)
            ergodic_test_losses.append(erg_test_loss)

        results[float(sigma)] = {
            "train_losses":         train_losses,
            "ergodic_train_losses": ergodic_train_losses,
            "test_losses":          test_losses,
            "ergodic_test_losses":  ergodic_test_losses,
            "step_size_labels":     labels,
        }

    plot_phase_comparison(
        results=results,
        noise_vars=NOISE_VARS,
        title=f'Training Log Loss — width {m}, {regime}, {activation}',
        filename=f'm{m}_{regime}_{activation}.png',
        activation=activation
    )

    plot_test_losses(
        results=results,
        noise_vars=NOISE_VARS,
        step_size_labels=PHASE_NAMES,
        title=f'Test Log Loss — width {m}, {regime}, {activation}',
        filename=f'test_m{m}_{regime}_{activation}.png',
    )



def main():
    for m in Ms:
        for regime, activation in CONFIGS:
            run_width(m, activation, regime)


if __name__ == "__main__":
    main()