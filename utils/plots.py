
import sys
import os

import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid", font_scale=1.1)
FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# Phase labels matching the paper's numbering
PHASE_LABELS = {
    0: "Monotonic",
    1: "Catapult",
    2: "Catapult (max)",
    3: "Periodic",
    4: "Chaotic",
}


COLORS = sns.color_palette("tab10", n_colors=5)

def plot_training_losses(train_losses,step_size_labels,title,filename,log_scale = True) -> None:

    fig, ax = plt.subplots(figsize=(7, 4))

    for i, (losses, label) in enumerate(zip(train_losses, step_size_labels)):
        ax.plot(losses.numpy(), label=label, color=COLORS[i], linewidth=1.2)

    ax.set_xlabel("Iterations")
    ax.set_ylabel("Log Loss" if log_scale else "Loss")
    ax.set_title(title)
    ax.legend(fontsize=9)

    if log_scale:
        ax.set_yscale("log")

    _save(fig, filename)


import torch
import os
import matplotlib.pyplot as plt
import numpy as np



def plot_test_losses(results, noise_vars, step_size_labels, title, filename, log_scale=True):
    n_rows = len(noise_vars)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 4 * n_rows))

    if n_rows == 1:
        axes = [axes]

    subtitles = ["Test Loss", "Ergodic Test Loss"]

    for row, noise_var in enumerate(noise_vars):
        r = results[float(noise_var)]
        data_cols = [r["test_losses"], r["ergodic_test_losses"]]

        for col, (data, subtitle) in enumerate(zip(data_cols, subtitles)):
            ax = axes[row][col]
            for i, (d, label) in enumerate(zip(data, step_size_labels)):
                d_np   = d.detach().cpu().numpy()
                plot_d = np.log(d_np + 1e-12) if log_scale else d_np
                ax.plot(plot_d, label=label, color=COLORS[i], linewidth=1.2)

            if row == 0:
                ax.set_title(subtitle, fontsize=11)
            ax.set_xlabel("Iterations")
            ax.set_ylabel(f"σ²={noise_var}\n" + ("Log Loss" if log_scale else "Loss"))
            ax.legend(fontsize=7)
            ax.grid(True, linestyle="--", alpha=0.6)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, filename)


def plot_phase_comparison(results,noise_vars,title,filename,activation = "quadratic"):

    n_rows = len(noise_vars)
    fig, axes = plt.subplots(n_rows, 2, figsize=(18, 4 * n_rows))

    if n_rows == 1:
        axes = [axes] 

    subtitles = ["Training Loss", "Ergodic Training Loss"]

    for row, noise_var in enumerate(noise_vars):
        r = results[float(noise_var)]
        data_cols = [
            r["train_losses"],
            r["ergodic_train_losses"],
        ]
        use_log = [True, True] 

        for col, (data, subtitle, do_log) in enumerate(
                zip(data_cols, subtitles, use_log)):
            ax = axes[row][col]
            for i, (d, label) in enumerate(
                    zip(data, r["step_size_labels"])):
                
                if do_log:
                    plot_d = torch.log(d + 1e-12).numpy()
                else:
                    plot_d = d.numpy()
                    
                ax.plot(plot_d, label=label, color=COLORS[i], linewidth=1.2)
            
            if row == 0:
                ax.set_title(subtitle, fontsize=11)
            
            ax.set_xlabel("Iterations")
            ax.set_ylabel(
                f"σ²={noise_var}\n" +
                ("Log Loss" if do_log else "Loss")
            )
            ax.legend(fontsize=7)
            ax.grid(True)

    fig.suptitle(
        title,
        fontsize=13, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    _save(fig, filename)


def _save(fig, filename):
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")
