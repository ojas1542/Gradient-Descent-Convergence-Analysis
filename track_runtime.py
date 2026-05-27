import sys
import os
import time
import importlib
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiment as exp

runtime_records = []

import itertools

def _build_key_sequence():
    """
    Yield (m, regime, activation, sigma, phase) in the exact order that
    train() will be called during the full experiment run.
    """
    for m in exp.Ms:
        for regime, activation in exp.CONFIGS:
            for sigma in exp.NOISE_VARS:
                for phase in exp.PHASE_NAMES:
                    yield (m, regime, activation, sigma, phase)

_key_iter = _build_key_sequence()

_original_train = exp.train   # keep a reference to the real function

def _timed_train(*args, **kwargs):
    key = next(_key_iter)          # (m, regime, activation, sigma, phase)
    t0  = time.perf_counter()
    result = _original_train(*args, **kwargs)
    elapsed = time.perf_counter() - t0

    m, regime, activation, sigma, phase = key
    runtime_records.append({
        "width":      m,
        "regime":     regime,
        "activation": activation,
        "noise_var":  sigma,
        "phase":      phase,
        "runtime_s":  elapsed,
    })
    return result

# Patch the name inside run_experiment's own namespace
exp.train = _timed_train

def _fmt(seconds: float) -> str:
    if seconds >= 60:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m {s:015.7f}s"
    return f"{seconds:.7f}s"


def save_runtime_csv(path: str = "runtime_results.csv") -> None:
    """Write every individual phase record plus subtotal/total rows to a CSV."""
    import csv

    noise_totals  = defaultdict(float)
    config_totals = defaultdict(float)
    grand_total   = 0.0

    for rec in runtime_records:
        k_noise  = (rec["width"], rec["regime"], rec["activation"], rec["noise_var"])
        k_config = (rec["width"], rec["regime"], rec["activation"])
        noise_totals[k_noise]   += rec["runtime_s"]
        config_totals[k_config] += rec["runtime_s"]
        grand_total             += rec["runtime_s"]

    rows = []
    prev_noise_key  = None
    prev_config_key = None

    for rec in runtime_records:
        m      = rec["width"]
        regime = rec["regime"]
        act    = rec["activation"]
        sigma  = rec["noise_var"]
        phase  = rec["phase"]
        rt     = rec["runtime_s"]

        k_noise  = (m, regime, act, sigma)
        k_config = (m, regime, act)

        # Insert subtotal rows when group changes
        if prev_noise_key is not None and k_noise != prev_noise_key:
            rows.append({
                "width": prev_noise_key[0], "regime": prev_noise_key[1],
                "activation": prev_noise_key[2], "noise_var": prev_noise_key[3],
                "phase": "SUBTOTAL", "runtime_s": f"{noise_totals[prev_noise_key]:.7f}",
            })
        if prev_config_key is not None and k_config != prev_config_key:
            rows.append({
                "width": prev_config_key[0], "regime": prev_config_key[1],
                "activation": prev_config_key[2], "noise_var": "",
                "phase": "CONFIG TOTAL", "runtime_s": f"{config_totals[prev_config_key]:.7f}",
            })

        rows.append({
            "width": m, "regime": regime, "activation": act,
            "noise_var": f"{sigma:.2f}", "phase": phase,
            "runtime_s": f"{rt:.7f}",
        })

        prev_noise_key  = k_noise
        prev_config_key = k_config

    # Close out final groups
    if prev_noise_key:
        rows.append({
            "width": prev_noise_key[0], "regime": prev_noise_key[1],
            "activation": prev_noise_key[2], "noise_var": prev_noise_key[3],
            "phase": "SUBTOTAL", "runtime_s": f"{noise_totals[prev_noise_key]:.7f}",
        })
    if prev_config_key:
        rows.append({
            "width": prev_config_key[0], "regime": prev_config_key[1],
            "activation": prev_config_key[2], "noise_var": "",
            "phase": "CONFIG TOTAL", "runtime_s": f"{config_totals[prev_config_key]:.7f}",
        })

    rows.append({
        "width": "", "regime": "", "activation": "", "noise_var": "",
        "phase": "GRAND TOTAL", "runtime_s": f"{grand_total:.7f}",
    })

    fieldnames = ["width", "regime", "activation", "noise_var", "phase", "runtime_s"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n  Runtime CSV saved to: {os.path.abspath(path)}")


def print_runtime_table() -> None:
    W_WIDTH = 7
    W_REGIME = 12
    W_ACT   = 12
    W_NOISE  = 10
    W_PHASE  = 14
    W_TIME   = 18

    header = (
        f"{'Width':>{W_WIDTH}} "
        f"{'Regime':<{W_REGIME}} "
        f"{'Activation':<{W_ACT}} "
        f"{'Noise Var':>{W_NOISE}} "
        f"{'Phase':<{W_PHASE}} "
        f"{'Runtime':>{W_TIME}}"
    )
    sep = "-" * len(header)

    print("\n")
    print("=" * len(header))
    print("  RUNTIME SUMMARY")
    print("=" * len(header))
    print(header)
    print(sep)

    noise_totals  = defaultdict(float)
    config_totals = defaultdict(float)
    grand_total   = 0.0

    prev_key = None
    for rec in runtime_records:
        m      = rec["width"]
        regime = rec["regime"]
        act    = rec["activation"]
        sigma  = rec["noise_var"]
        phase  = rec["phase"]
        rt     = rec["runtime_s"]

        noise_totals[(m, regime, act, sigma)] += rt
        config_totals[(m, regime, act)]       += rt
        grand_total                           += rt

        cur_key = (m, regime, act, sigma)
        if prev_key is not None and cur_key != prev_key:
            prev_m, prev_regime, prev_act, prev_sigma = prev_key
            print(
                f"{'':>{W_WIDTH}} {'':>{W_REGIME}} {'':>{W_ACT}} "
                f"{'':>{W_NOISE}} {'  subtotal':<{W_PHASE}} "
                f"{_fmt(noise_totals[prev_key]):>{W_TIME}}"
            )
            print(sep)
            if (m, regime, act) != (prev_m, prev_regime, prev_act):
                print(
                    f"{'':>{W_WIDTH}} {'':>{W_REGIME}} {'':>{W_ACT}} "
                    f"{'':>{W_NOISE}} {'  CONFIG TOTAL':<{W_PHASE}} "
                    f"{_fmt(config_totals[(prev_m, prev_regime, prev_act)]):>{W_TIME}}"
                )
                print("=" * len(header))

        print(
            f"{m:>{W_WIDTH}} "
            f"{regime:<{W_REGIME}} "
            f"{act:<{W_ACT}} "
            f"{sigma:>{W_NOISE}.2f} "
            f"{phase:<{W_PHASE}} "
            f"{_fmt(rt):>{W_TIME}}"
        )
        prev_key = cur_key

    # close out last group
    if prev_key is not None:
        prev_m, prev_regime, prev_act, _ = prev_key
        print(
            f"{'':>{W_WIDTH}} {'':>{W_REGIME}} {'':>{W_ACT}} "
            f"{'':>{W_NOISE}} {'  subtotal':<{W_PHASE}} "
            f"{_fmt(noise_totals[prev_key]):>{W_TIME}}"
        )
        print(sep)
        print(
            f"{'':>{W_WIDTH}} {'':>{W_REGIME}} {'':>{W_ACT}} "
            f"{'':>{W_NOISE}} {'  CONFIG TOTAL':<{W_PHASE}} "
            f"{_fmt(config_totals[(prev_m, prev_regime, prev_act)]):>{W_TIME}}"
        )

    print("=" * len(header))
    print(
        f"{'':>{W_WIDTH}} {'':>{W_REGIME}} {'':>{W_ACT}} "
        f"{'':>{W_NOISE}} {'  GRAND TOTAL':<{W_PHASE}} "
        f"{_fmt(grand_total):>{W_TIME}}"
    )
    print("=" * len(header))


if __name__ == "__main__":
    exp.main()
    print_runtime_table()
    save_runtime_csv("runtime_results.csv")
