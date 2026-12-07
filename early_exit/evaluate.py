"""Evaluate the LOCKED threshold on the official Fashion-MNIST test set, one image at a time.

Usage: python -m early_exit.evaluate
Reads results/threshold.json (refuses to run if the checkpoint or PROTOCOL.md changed since locking).
Writes results/test_metrics.json and results/test_predictions.csv.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from early_exit.data import load_split, to_tensor
from early_exit.routing import exit_confidence, predict_full, predict_routed
from early_exit.select_threshold import file_sha256, load_model
from early_exit.train import batched_outputs

ROOT = Path(__file__).resolve().parent.parent
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0


def load_locked() -> dict:
    locked = json.loads((ROOT / "results" / "threshold.json").read_text())
    if locked["checkpoint_sha256"] != file_sha256(ROOT / "checkpoints" / "model.pt"):
        raise RuntimeError("checkpoint changed since the threshold was locked")
    if locked["protocol_sha256"] != file_sha256(ROOT / "PROTOCOL.md"):
        raise RuntimeError("PROTOCOL.md changed since the threshold was locked")
    locked["threshold"] = float(locked["threshold_repr"]) if locked["threshold_repr"] != "inf" else math.inf
    return locked


def paired_bootstrap_drop_ci(full_ok, routed_ok, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    n = len(full_ok)
    d = full_ok.astype(np.int8) - routed_ok.astype(np.int8)
    idx = rng.integers(0, n, size=(n_resamples, n))
    drops = 100.0 * d[idx].mean(axis=1)
    return [float(np.percentile(drops, 2.5)), float(np.percentile(drops, 97.5))]


def main():
    torch.set_num_threads(1)
    locked = load_locked()
    thr = locked["threshold"]
    model = load_model()
    x, y = load_split("test")
    xt = to_tensor(x)

    rows = []
    for i in range(len(xt)):
        img = xt[i : i + 1]
        r = predict_routed(model, img, thr)
        b = predict_full(model, img)
        rows.append({"index": i, "true": int(y[i]), "exit_label": r.exit_label,
                     "exit_conf": r.exit_confidence, "path": r.path,
                     "routed_pred": r.label, "full_pred": b.label})

    true = np.array([r["true"] for r in rows])
    routed = np.array([r["routed_pred"] for r in rows])
    full = np.array([r["full_pred"] for r in rows])
    exited = np.array([r["path"] == "early" for r in rows])
    full_ok, routed_ok = full == true, routed == true

    # batch-1 vs batched consistency of routing decisions (float differences between kernels)
    ex_b, _ = batched_outputs(model, xt)
    batched_exit = (exit_confidence(ex_b).numpy() >= thr)
    mismatched = int((batched_exit != exited).sum())

    n = len(true)
    metrics = {
        "split": "official_test",
        "n": n,
        "threshold": locked["threshold_repr"],
        "full_depth_acc": float(full_ok.mean()),
        "routed_acc": float(routed_ok.mean()),
        "drop_pp": float(100.0 * (full_ok.mean() - routed_ok.mean())),
        "drop_pp_95ci_paired_bootstrap": paired_bootstrap_drop_ci(full_ok, routed_ok),
        "within_budget": bool(100.0 * (full_ok.mean() - routed_ok.mean()) <= locked["budget_pp"]),
        "budget_pp": locked["budget_pp"],
        "early_exit_rate": float(exited.mean()),
        "n_early_exit": int(exited.sum()),
        "helped_by_exit": int((exited & routed_ok & ~full_ok).sum()),
        "harmed_by_exit": int((exited & ~routed_ok & full_ok).sum()),
        "exited_both_wrong": int((exited & ~routed_ok & ~full_ok).sum()),
        "exited_disagree_both_wrong_diff_label": int((exited & ~routed_ok & ~full_ok & (routed != full)).sum()),
        "exit_head_acc_all_images": float((np.array([r["exit_label"] for r in rows]) == true).mean()),
        "acc_on_exited_subset": {"routed": float(routed_ok[exited].mean()) if exited.any() else None,
                                 "full_depth": float(full_ok[exited].mean()) if exited.any() else None},
        "batched_vs_batch1_exit_decision_mismatches": mismatched,
        "validation_reference": {k: locked[k] for k in ("full_acc", "routed_acc", "drop_pp", "exit_rate")},
    }
    (ROOT / "results" / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(ROOT / "results" / "test_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
