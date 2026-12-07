"""Train the single early-exit network on the frozen train split (never touches the test split).

Usage: python -m early_exit.train [--device cpu|cuda] [--epochs N]
Writes checkpoints/model.pt and results/train_log.json. Final-epoch weights are kept (no early stopping).
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from early_exit import config
from early_exit.data import load_split, to_tensor, train_val_indices
from early_exit.model import EarlyExitCNN

ROOT = Path(__file__).resolve().parent.parent


def load_train_val():
    x, y = load_split("train")
    tr, va = train_val_indices(y)
    return (to_tensor(x[tr]), torch.from_numpy(y[tr])), (to_tensor(x[va]), torch.from_numpy(y[va]))


@torch.inference_mode()
def batched_outputs(model, x, batch_size=1000, device="cpu"):
    """Batched exit logits and full-depth logits (full path = stem -> deep -> final_head)."""
    model.eval()
    ex, fu = [], []
    for i in range(0, len(x), batch_size):
        h = model.stem(x[i : i + batch_size].to(device))
        ex.append(model.exit_head(h).cpu())
        fu.append(model.final_head(model.deep(h)).cpu())
    return torch.cat(ex), torch.cat(fu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "model.pt"))
    args = ap.parse_args()

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    if args.device == "cpu":
        torch.use_deterministic_algorithms(True)

    (xtr, ytr), (xva, yva) = load_train_val()
    model = EarlyExitCNN().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    steps_per_epoch = (len(xtr) + config.BATCH_SIZE - 1) // config.BATCH_SIZE
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    gen = torch.Generator().manual_seed(config.SEED)

    log = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(xtr), generator=gen)
        tot = 0.0
        for i in range(0, len(xtr), config.BATCH_SIZE):
            idx = perm[i : i + config.BATCH_SIZE]
            xb, yb = xtr[idx].to(args.device), ytr[idx].to(args.device)
            exit_logits, final_logits = model(xb)
            loss = F.cross_entropy(final_logits, yb) + config.EXIT_LOSS_WEIGHT * F.cross_entropy(exit_logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        ex, fu = batched_outputs(model, xva, device=args.device)
        row = {
            "epoch": epoch,
            "train_loss": tot / len(xtr),
            "val_acc_exit_head": float((ex.argmax(1) == yva).float().mean()),
            "val_acc_full_depth": float((fu.argmax(1) == yva).float().mean()),
            "seconds": round(time.time() - t0, 1),
        }
        log.append(row)
        print(json.dumps(row), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.cpu()
    torch.save({"state_dict": model.state_dict(), "seed": config.SEED, "epochs": args.epochs,
                "device": args.device, "torch": str(torch.__version__)}, args.out)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
