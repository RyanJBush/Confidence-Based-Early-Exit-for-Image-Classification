"""Threshold-selection rule tests (written before the selector)."""

import math

import numpy as np
import pytest

from early_exit.threshold import routed_accuracy, select_threshold


def test_picks_most_exits_within_budget():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    exit_ok = np.array([1, 1, 0, 0], bool)
    full_ok = np.ones(4, bool)
    r = select_threshold(conf, exit_ok, full_ok, budget_pp=25.0)  # 1 extra error of 4 allowed
    assert r["threshold"] == 0.7 and r["n_exit"] == 3
    r = select_threshold(conf, exit_ok, full_ok, budget_pp=24.9)  # 0 extra errors allowed
    assert r["threshold"] == 0.8 and r["n_exit"] == 2


def test_falls_back_to_full_depth_when_nothing_fits():
    conf = np.array([0.99, 0.98])
    r = select_threshold(conf, np.zeros(2, bool), np.ones(2, bool), budget_pp=0.0)
    assert r["threshold"] == math.inf and r["n_exit"] == 0 and r["fallback"] is True


def test_ties_exit_together():
    conf = np.array([0.9, 0.9, 0.5])
    exit_ok = np.array([1, 0, 1], bool)
    full_ok = np.ones(3, bool)
    # zero extra errors allowed: cannot exit only the correct 0.9 without its tied twin
    assert select_threshold(conf, exit_ok, full_ok, budget_pp=0.0)["threshold"] == math.inf
    r = select_threshold(conf, exit_ok, full_ok, budget_pp=34.0)  # one extra error allowed
    assert r["threshold"] == 0.5 and r["n_exit"] == 3


def test_exit_helping_counts_as_negative_drop():
    conf = np.array([0.9, 0.8])
    r = select_threshold(conf, np.array([1, 1], bool), np.array([0, 1], bool), budget_pp=0.0)
    assert r["n_exit"] == 2 and r["drop_pp"] == pytest.approx(-50.0)


@pytest.mark.parametrize("seed", range(20))
def test_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 200
    conf = np.round(rng.random(n), 2)  # rounding forces ties
    exit_ok = rng.random(n) < conf
    full_ok = rng.random(n) < 0.9
    budget = float(rng.choice([0.0, 0.5, 1.0, 3.0]))
    r = select_threshold(conf, exit_ok, full_ok, budget_pp=budget)

    base_errs = int((~full_ok).sum())
    best = (0, math.inf)
    for t in sorted(set(conf.tolist())):
        ex = conf >= t
        errs = int((~np.where(ex, exit_ok, full_ok)).sum())
        if (errs - base_errs) * 100 <= budget * n + 1e-9 and ex.sum() > best[0]:
            best = (int(ex.sum()), t)
    assert (r["n_exit"], r["threshold"]) == best
    # reported numbers agree with re-applying the threshold
    acc, rate = routed_accuracy(conf, exit_ok, full_ok, r["threshold"])
    assert rate * n == r["n_exit"]
    assert acc == pytest.approx(r["routed_acc"])
