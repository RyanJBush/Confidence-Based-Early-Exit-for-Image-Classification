"""Select and lock the exit threshold on the VALIDATION split only.

Usage: python -m early_exit.select_threshold
Writes results/threshold.json (the locked setting) and results/val_threshold_curve.csv.
"""

import csv
import hashlib
import json
from pathlib import Path

import torch

from early_exit import config
from early_exit.model import EarlyExitCNN
from early_exit.routing import exit_confidence
from early_exit.threshold import select_threshold
from early_exit.train import batched_outputs, load_train_val

ROOT = Path(__file__).resolve().parent.parent


def load_model(path=ROOT / "checkpoints" / "model.pt") -> EarlyExitCNN:
    m = EarlyExitCNN()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    return m.eval()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    _, (xva, yva) = load_train_val()
    model = load_model()
    ex, fu = batched_outputs(model, xva)
    conf = exit_confidence(ex).numpy()
    exit_ok = (ex.argmax(1) == yva).numpy()
    full_ok = (fu.argmax(1) == yva).numpy()
    r = select_threshold(conf, exit_ok, full_ok, budget_pp=config.ACCURACY_BUDGET_PP)

    curve = r.pop("curve")
    with open(ROOT / "results" / "val_threshold_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["threshold", "n_exit", "routed_acc"])
        w.writeheader()
        w.writerows(curve)

    locked = {
        "split": "validation",
        **r,
        "threshold_repr": repr(r["threshold"]),
        "exit_head_acc": float(exit_ok.mean()),
        "checkpoint_sha256": file_sha256(ROOT / "checkpoints" / "model.pt"),
        "protocol_sha256": file_sha256(ROOT / "PROTOCOL.md"),
    }
    (ROOT / "results" / "threshold.json").write_text(json.dumps(locked, indent=2))
    print(json.dumps(locked, indent=2))


if __name__ == "__main__":
    main()
