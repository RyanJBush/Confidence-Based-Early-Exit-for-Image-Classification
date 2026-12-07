"""Frozen threshold rule.

Given validation-set exit confidences and per-image correctness of the exit head and of
the full-depth path, choose the threshold that MAXIMIZES the number of early exits subject to

    (full-depth errors - routed errors-equivalent) i.e. 100 * (acc_full - acc_routed) <= budget_pp

Candidates are the distinct observed confidences (exit rule is `conf >= threshold`, so tied
confidences always exit together) plus +inf, the always-full-depth fallback, which has zero
accuracy cost by construction and is chosen when no finite candidate fits the budget.
"""

import math

import numpy as np


def routed_accuracy(conf, exit_ok, full_ok, threshold: float) -> tuple[float, float]:
    """(routed accuracy, exit rate) for a given threshold."""
    conf, exit_ok, full_ok = np.asarray(conf), np.asarray(exit_ok, bool), np.asarray(full_ok, bool)
    exited = conf >= threshold
    return float(np.where(exited, exit_ok, full_ok).mean()), float(exited.mean())


def select_threshold(conf, exit_ok, full_ok, budget_pp: float) -> dict:
    conf = np.asarray(conf, dtype=np.float64)
    exit_ok = np.asarray(exit_ok, bool)
    full_ok = np.asarray(full_ok, bool)
    n = len(conf)

    order = np.argsort(-conf, kind="stable")  # most confident first
    c = conf[order]
    cum_exit_ok = np.cumsum(exit_ok[order])
    cum_full_ok = np.cumsum(full_ok[order])
    full_correct = int(full_ok.sum())

    # k = number exiting; valid only where the k-th and (k+1)-th confidences differ (tie groups)
    ks = np.arange(1, n + 1)
    valid = np.ones(n, bool)
    valid[:-1] = c[:-1] > c[1:]
    routed_correct = cum_exit_ok + (full_correct - cum_full_ok)
    extra_errors = full_correct - routed_correct
    feasible = valid & (extra_errors * 100.0 <= budget_pp * n + 1e-9)

    curve = [
        {"threshold": float(c[k - 1]), "n_exit": int(k), "routed_acc": float(routed_correct[k - 1] / n)}
        for k in ks[valid]
    ]

    if feasible.any():
        k = int(ks[feasible].max())
        thr, rc, fallback = float(c[k - 1]), int(routed_correct[k - 1]), False
    else:
        k, thr, rc, fallback = 0, math.inf, full_correct, True

    return {
        "threshold": thr,
        "n_exit": k,
        "n": n,
        "exit_rate": k / n,
        "full_acc": full_correct / n,
        "routed_acc": rc / n,
        "drop_pp": 100.0 * (full_correct - rc) / n,
        "budget_pp": budget_pp,
        "fallback": fallback,
        "curve": curve,
    }
