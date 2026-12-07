"""Batch-size-one inference paths.

predict_full    -- full-depth baseline: stem -> deep -> final_head. Never touches exit_head.
predict_routed  -- stem -> exit_head; exit if max-softmax confidence >= threshold,
                   otherwise continue stem output -> deep -> final_head.

threshold = math.inf is the always-full-depth fallback (no confidence can reach it).
"""

from dataclasses import dataclass

import torch

from early_exit.model import EarlyExitCNN


@dataclass(frozen=True)
class Prediction:
    label: int
    path: str  # "early" or "full"
    logits: torch.Tensor  # logits of the head that produced `label`
    exit_confidence: float | None = None  # max softmax of exit head (routed path only)
    exit_label: int | None = None  # exit-head argmax (routed path only)

    @property
    def exited(self) -> bool:
        return self.path == "early"


def _check_single(x: torch.Tensor) -> None:
    if x.dim() != 4 or x.shape[0] != 1:
        raise ValueError(f"expected a single image of shape (1, C, H, W), got {tuple(x.shape)}")


def exit_confidence(exit_logits: torch.Tensor) -> torch.Tensor:
    """Max softmax probability per row. Shared by routing and threshold selection."""
    return torch.softmax(exit_logits, dim=1).max(dim=1).values


@torch.inference_mode()
def predict_full(model: EarlyExitCNN, x: torch.Tensor) -> Prediction:
    _check_single(x)
    logits = model.final_head(model.deep(model.stem(x)))
    return Prediction(label=int(logits.argmax(dim=1).item()), path="full", logits=logits)


@torch.inference_mode()
def predict_routed(model: EarlyExitCNN, x: torch.Tensor, threshold: float) -> Prediction:
    _check_single(x)
    h = model.stem(x)
    exit_logits = model.exit_head(h)
    conf = float(exit_confidence(exit_logits).item())
    exit_label = int(exit_logits.argmax(dim=1).item())
    if conf >= threshold:
        return Prediction(exit_label, "early", exit_logits, conf, exit_label)
    logits = model.final_head(model.deep(h))
    return Prediction(int(logits.argmax(dim=1).item()), "full", logits, conf, exit_label)
