"""Gradio-free logic for the demo, so it can be unit-tested."""

import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from early_exit.data import CLASSES  # noqa: E402


def load_cached_predictions(path=ROOT / "results" / "test_predictions.csv") -> dict[str, np.ndarray]:
    """Threshold-independent per-image outputs saved by evaluate.py."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        "true": np.array([int(r["true"]) for r in rows]),
        "exit_label": np.array([int(r["exit_label"]) for r in rows]),
        "exit_conf": np.array([float(r["exit_conf"]) for r in rows]),
        "full_pred": np.array([int(r["full_pred"]) for r in rows]),
    }


def stats_at(cache: dict, threshold: float) -> dict:
    exited = cache["exit_conf"] >= threshold
    routed = np.where(exited, cache["exit_label"], cache["full_pred"])
    full_ok, routed_ok = cache["full_pred"] == cache["true"], routed == cache["true"]
    return {
        "exit_rate": float(exited.mean()),
        "routed_acc": float(routed_ok.mean()),
        "full_acc": float(full_ok.mean()),
        "drop_pp": float(100 * (full_ok.mean() - routed_ok.mean())),
        "helped": int((exited & routed_ok & ~full_ok).sum()),
        "harmed": int((exited & ~routed_ok & full_ok).sum()),
    }


def find_examples(cache: dict, threshold: float) -> dict[str, int | None]:
    """Representative test indices at a threshold (None if no such image exists)."""
    conf, true = cache["exit_conf"], cache["true"]
    exited = conf >= threshold
    exit_ok = cache["exit_label"] == true
    full_ok = cache["full_pred"] == true

    def most_confident(mask):
        idx = np.flatnonzero(mask)
        return int(idx[np.argmax(conf[idx])]) if len(idx) else None

    def least_confident(mask):
        idx = np.flatnonzero(mask)
        return int(idx[np.argmin(conf[idx])]) if len(idx) else None

    return {
        "Confidently wrong early exit (highest confidence)": most_confident(exited & ~exit_ok),
        "Harmed by exiting (exit wrong, full depth right)": most_confident(exited & ~exit_ok & full_ok),
        "Helped by exiting (exit right, full depth wrong)": most_confident(exited & exit_ok & ~full_ok),
        "Correct early exit, closest to the threshold": least_confident(exited & exit_ok),
        "Sent to full depth (low exit confidence)": least_confident(~exited),
    }


def describe(true_label: int, routed, full, threshold: float, locked_threshold: float) -> str:
    is_locked = math.isclose(threshold, locked_threshold, rel_tol=0, abs_tol=1e-12)
    setting = ("**LOCKED BENCHMARK SETTING** — the threshold selected on validation and used for every reported number"
               if is_locked else
               "**EXPLORATORY SETTING** — not the locked threshold; numbers at this setting are post-hoc, not results")
    verdict = "correct" if routed.label == true_label else "**wrong**"
    exit_note = ("early exit (deeper block skipped)" if routed.exited
                 else "full depth (exit confidence below threshold)")
    return "\n".join([
        setting,
        "",
        "| | |",
        "|---|---|",
        f"| True label | {CLASSES[true_label]} |",
        f"| Threshold | {threshold:.6f} (locked: {locked_threshold:.6f}) |",
        f"| Exit-head prediction | {CLASSES[routed.exit_label]} |",
        f"| Exit-head confidence | {routed.exit_confidence:.6f} |",
        f"| Path taken | {exit_note} |",
        f"| Early-exit system prediction | {CLASSES[routed.label]} ({verdict}) |",
        f"| Full-depth baseline prediction | {CLASSES[full.label]} "
        f"({'correct' if full.label == true_label else '**wrong**'}) |",
    ])
