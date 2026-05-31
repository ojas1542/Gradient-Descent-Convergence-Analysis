# Modified `track_runtime.py`

import sys
import os
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiment as exp

exp.CONFIGS = [
    (regime, activation)
    for regime, activation in exp.CONFIGS
    if regime.lower() == "orthogonal"
    and activation.lower() == "quadratic"
]

# Number of repeated timing runs for averaging
N_RUNS = 50

train_records = []
ergodic_records = []


def _build_key_sequence():
    """
    Yield (m, regime, activation, sigma, phase) in the exact order that
    train() will be called during the experiment run.
    """
    for m in exp.Ms:
        for regime, activation in exp.CONFIGS:
            for sigma in exp.NOISE_VARS:
                for phase in exp.PHASE_NAMES:
                    yield (m, regime, activation, sigma, phase)



def _build_ergodic_key_sequence():
    """
    ergodic_losses() is called TWICE per phase in run_experiment.py —
    once for train loss and once for test loss.
    """
    for m in exp.Ms:
        for regime, activation in exp.CONFIGS:
            for sigma in exp.NOISE_VARS:
                for phase in exp.PHASE_NAMES:
                    yield (m, regime, activation, sigma, phase, "train")
                    yield (m, regime, activation, sigma, phase, "test")


_original_train = exp.train
_original_ergodic_losses = exp.ergodic_losses


# Runtime accumulators
train_runtime_totals = defaultdict(float)
train_runtime_counts = defaultdict(int)

ergodic_runtime_totals = defaultdict(float)
ergodic_runtime_counts = defaultdict(int)


def _timed_train(*args, **kwargs):
    key = next(_train_key_iter)

    t0 = time.perf_counter()
    result = _original_train(*args, **kwargs)
    elapsed = time.perf_counter() - t0

    train_runtime_totals[key] += elapsed
    train_runtime_counts[key] += 1

    return result


def _timed_ergodic_losses(*args, **kwargs):
    key = next(_ergodic_key_iter)

    t0 = time.perf_counter()
    result = _original_ergodic_losses(*args, **kwargs)
    elapsed = time.perf_counter() - t0

    ergodic_runtime_totals[key] += elapsed
    ergodic_runtime_counts[key] += 1

    return result


# Patch both functions inside run_experiment's namespace
exp.train = _timed_train
exp.ergodic_losses = _timed_ergodic_losses


def _fmt(seconds: float) -> str:
    if seconds >= 60:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m {s:015.7f}s"
    return f"{seconds:.7f}s"


def build_average_records():
    train_records = []
    ergodic_records = []

    for key, total_time in train_runtime_totals.items():
        m, regime, activation, sigma, phase = key
        avg_time = total_time / train_runtime_counts[key]

        train_records.append({
            "width": m,
            "regime": regime,
            "activation": activation,
            "noise_var": sigma,
            "phase": phase,
            "runtime_s": avg_time,
        })

    for key, total_time in ergodic_runtime_totals.items():
        m, regime, activation, sigma, phase, call_type = key
        avg_time = total_time / ergodic_runtime_counts[key]

        ergodic_records.append({
            "width": m,
            "regime": regime,
            "activation": activation,
            "noise_var": sigma,
            "phase": phase,
            "call_type": call_type,
            "runtime_s": avg_time,
        })

    return train_records, ergodic_records


def save_runtime_csv(records, path="runtime_results.csv"):
    import csv

    fieldnames = [
        "width",
        "regime",
        "activation",
        "noise_var",
        "phase",
        "runtime_s",
    ]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in records:
            row = row.copy()
            row["runtime_s"] = f"{row['runtime_s']:.7f}"
            writer.writerow(row)

    print(f"\nAverage train runtime CSV saved to: {os.path.abspath(path)}")



def save_ergodic_runtime_csv(records, path="ergodic_runtime_results.csv"):
    import csv

    fieldnames = [
        "width",
        "regime",
        "activation",
        "noise_var",
        "phase",
        "call_type",
        "runtime_s",
    ]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in records:
            row = row.copy()
            row["runtime_s"] = f"{row['runtime_s']:.7f}"
            writer.writerow(row)

    print(f"Average ergodic runtime CSV saved to: {os.path.abspath(path)}")


def _print_table(records, title):
    W_WIDTH = 7
    W_REGIME = 12
    W_ACT = 12
    W_NOISE = 10
    W_PHASE = 14
    W_TIME = 18

    header = (
        f"{'Width':>{W_WIDTH}} "
        f"{'Regime':<{W_REGIME}} "
        f"{'Activation':<{W_ACT}} "
        f"{'Noise Var':>{W_NOISE}} "
        f"{'Phase':<{W_PHASE}} "
        f"{'Avg Runtime':>{W_TIME}}"
    )

    sep = "-" * len(header)

    print("\n")
    print("=" * len(header))
    print(f"  {title}")
    print("=" * len(header))
    print(header)
    print(sep)

    total = 0.0

    for rec in records:
        total += rec["runtime_s"]

        print(
            f"{rec['width']:>{W_WIDTH}} "
            f"{rec['regime']:<{W_REGIME}} "
            f"{rec['activation']:<{W_ACT}} "
            f"{rec['noise_var']:>{W_NOISE}.2f} "
            f"{rec['phase']:<{W_PHASE}} "
            f"{_fmt(rec['runtime_s']):>{W_TIME}}"
        )

    print(sep)
    print(
        f"{'':>{W_WIDTH}} {'':>{W_REGIME}} {'':>{W_ACT}} "
        f"{'':>{W_NOISE}} {'AVERAGE TOTAL':<{W_PHASE}} "
        f"{_fmt(total):>{W_TIME}}"
    )
    print("=" * len(header))


if __name__ == "__main__":

    for run_idx in range(N_RUNS):
        print(f"\n===== TIMING RUN {run_idx + 1}/{N_RUNS} =====")

        # Reset iterators each run
        _train_key_iter = _build_key_sequence()
        _ergodic_key_iter = _build_ergodic_key_sequence()

        exp.main()

    train_records, ergodic_records = build_average_records()

    _print_table(train_records, "AVERAGE TRAIN RUNTIME SUMMARY")
    _print_table(ergodic_records, "AVERAGE ERGODIC RUNTIME SUMMARY")

    save_runtime_csv(train_records, "runtime_results.csv")
    save_ergodic_runtime_csv(
        ergodic_records,
        "ergodic_runtime_results.csv",
    )

