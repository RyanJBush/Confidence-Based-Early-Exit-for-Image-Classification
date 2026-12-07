"""Routing contract tests (written before the routing code).

Contract:
1. An early exit makes ZERO calls to the deeper block and the final head.
2. A non-exit (or forced full-depth) prediction makes exactly one call each to
   the deeper block and the final head, and its logits equal the baseline's.
3. The full-depth baseline never calls the auxiliary exit head.
4. Exit rule is `confidence >= threshold` (inclusive boundary).
"""

import math

import pytest
import torch

from early_exit.model import EarlyExitCNN
from early_exit.routing import predict_full, predict_routed


class CallCounter:
    """Counts forward calls on a module via a forward hook."""

    def __init__(self, module: torch.nn.Module):
        self.calls = 0
        self._handle = module.register_forward_hook(self._hook)

    def _hook(self, *_):
        self.calls += 1

    def remove(self):
        self._handle.remove()


@pytest.fixture()
def model():
    torch.manual_seed(0)
    m = EarlyExitCNN()
    m.eval()
    return m


@pytest.fixture()
def image():
    g = torch.Generator().manual_seed(1)
    return torch.rand(1, 1, 28, 28, generator=g)


def counters(model):
    return {
        "stem": CallCounter(model.stem),
        "exit_head": CallCounter(model.exit_head),
        "deep": CallCounter(model.deep),
        "final_head": CallCounter(model.final_head),
    }


def test_early_exit_makes_zero_deep_calls(model, image):
    c = counters(model)
    out = predict_routed(model, image, threshold=0.0)  # every confidence >= 0
    assert out.exited is True
    assert out.path == "early"
    assert c["stem"].calls == 1
    assert c["exit_head"].calls == 1
    assert c["deep"].calls == 0, "early exit must not touch the deeper block"
    assert c["final_head"].calls == 0, "early exit must not touch the final head"


def test_no_exit_runs_deep_once(model, image):
    c = counters(model)
    out = predict_routed(model, image, threshold=math.inf)
    assert out.exited is False
    assert out.path == "full"
    assert c["stem"].calls == 1
    assert c["exit_head"].calls == 1
    assert c["deep"].calls == 1
    assert c["final_head"].calls == 1


def test_forced_full_depth_matches_baseline_exactly(model, image):
    routed = predict_routed(model, image, threshold=math.inf)
    base = predict_full(model, image)
    assert routed.label == base.label
    assert torch.equal(routed.logits, base.logits), "same weights, same path => identical logits"


def test_forced_full_depth_matches_baseline_over_many_images(model):
    g = torch.Generator().manual_seed(2)
    xs = torch.rand(64, 1, 1, 28, 28, generator=g)
    for x in xs:
        assert predict_routed(model, x, threshold=math.inf).label == predict_full(model, x).label


def test_baseline_skips_auxiliary_head(model, image):
    c = counters(model)
    out = predict_full(model, image)
    assert out.path == "full"
    assert c["exit_head"].calls == 0, "baseline must skip the auxiliary exit head"
    assert c["stem"].calls == 1 and c["deep"].calls == 1 and c["final_head"].calls == 1


def test_threshold_boundary_is_inclusive(model, image):
    probe = predict_routed(model, image, threshold=math.inf)
    conf = probe.exit_confidence
    assert predict_routed(model, image, threshold=conf).exited is True
    assert predict_routed(model, image, threshold=math.nextafter(conf, math.inf)).exited is False


def test_early_exit_label_is_exit_head_argmax(model, image):
    out = predict_routed(model, image, threshold=0.0)
    with torch.inference_mode():
        exit_logits = model.exit_head(model.stem(image))
    assert out.label == int(exit_logits.argmax(dim=1).item())
    assert torch.equal(out.logits, exit_logits)


def test_routed_rejects_batches(model):
    with pytest.raises(ValueError):
        predict_routed(model, torch.rand(2, 1, 28, 28), threshold=0.5)


def test_training_forward_returns_both_heads(model, image):
    exit_logits, final_logits = model(image)
    assert exit_logits.shape == (1, 10) and final_logits.shape == (1, 10)
