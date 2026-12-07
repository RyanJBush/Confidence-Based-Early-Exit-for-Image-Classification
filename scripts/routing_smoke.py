"""Run one real Fashion-MNIST test image through each inference path and count block calls.

Usage: python scripts/routing_smoke.py [--checkpoint checkpoints/model.pt] [--index 0]
Without a checkpoint the weights are random (seeded); routing behaviour is the same.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from early_exit.data import CLASSES, load_split, to_tensor  # noqa: E402
from early_exit.model import EarlyExitCNN  # noqa: E402
from early_exit.routing import predict_full, predict_routed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(0)
    model = EarlyExitCNN()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["state_dict"])
    model.eval()

    x, y = load_split("test")
    img = to_tensor(x[args.index : args.index + 1])

    calls = {n: 0 for n in ("stem", "exit_head", "deep", "final_head")}
    for n in calls:
        getattr(model, n).register_forward_hook(lambda *_, n=n: calls.__setitem__(n, calls[n] + 1))

    def run(name, fn):
        for n in calls:
            calls[n] = 0
        p = fn()
        row = {"run": name, "path": p.path, "pred": CLASSES[p.label], "exit_conf": p.exit_confidence, **dict(calls)}
        print(json.dumps(row))
        return p

    print(json.dumps({"image_index": args.index, "true": CLASSES[int(y[args.index])],
                      "weights": args.checkpoint or "random(seed=0)"}))
    run("baseline_full_depth", lambda: predict_full(model, img))
    run("routed_threshold_0_forces_exit", lambda: predict_routed(model, img, 0.0))
    run("routed_threshold_inf_forces_full", lambda: predict_routed(model, img, math.inf))
    a, b = predict_routed(model, img, math.inf), predict_full(model, img)
    print(json.dumps({"forced_full_equals_baseline_logits": bool(torch.equal(a.logits, b.logits))}))


if __name__ == "__main__":
    main()
