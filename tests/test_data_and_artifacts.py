"""Tests that need the dataset and/or the trained checkpoint; skipped when those are absent."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw" / "train-labels-idx1-ubyte.gz"
CKPT = ROOT / "checkpoints" / "model.pt"
LOCK = ROOT / "results" / "threshold.json"
PRED = ROOT / "results" / "test_predictions.csv"
METRICS = ROOT / "results" / "test_metrics.json"

needs_data = pytest.mark.skipif(not DATA.exists(), reason="run `python -m early_exit.data` first")
needs_model = pytest.mark.skipif(not (DATA.exists() and CKPT.exists() and LOCK.exists()),
                                 reason="needs data, checkpoint and locked threshold")


@needs_data
def test_split_is_frozen_stratified_disjoint():
    from early_exit.data import load_split, train_val_indices
    _, y = load_split("train")
    tr, va = train_val_indices(y)
    assert len(tr) == 50_000 and len(va) == 10_000
    assert len(np.intersect1d(tr, va)) == 0
    assert (np.bincount(y[va]) == 1000).all()
    assert np.array_equal(va, train_val_indices(y)[1])
    assert va[:5].tolist() == train_val_indices(y)[1][:5].tolist()


@needs_model
def test_locked_threshold_reproduces_from_validation():
    from early_exit import config
    from early_exit.routing import exit_confidence
    from early_exit.select_threshold import load_model
    from early_exit.threshold import select_threshold
    from early_exit.train import batched_outputs, load_train_val

    torch.set_num_threads(1)
    locked = json.loads(LOCK.read_text())
    _, (xva, yva) = load_train_val()
    ex, fu = batched_outputs(load_model(), xva)
    conf = exit_confidence(ex).numpy()
    r = select_threshold(conf, (ex.argmax(1) == yva).numpy(), (fu.argmax(1) == yva).numpy(),
                         config.ACCURACY_BUDGET_PP)
    locked_tau = float(locked["threshold_repr"])
    if sys.platform.startswith("linux"):
        # Bit-exact on Linux x86-64 torch CPU builds: verified in the build container and on hosted ubuntu-latest.
        assert repr(r["threshold"]) == locked["threshold_repr"]
        assert r["n_exit"] == locked["n_exit"]
    else:
        # Float rounding differs on other builds. Hosted windows-latest re-selected 0.6718655228614807,
        # one candidate below the locked value, because the rule picks the exact budget edge.
        # Bound the drift instead of requiring bit equality; the locked value is what all results use.
        assert abs(r["n_exit"] - locked["n_exit"]) <= 2
        assert abs(r["threshold"] - locked_tau) < 1e-3
    # On any platform, the LOCKED threshold must route essentially the same validation images.
    assert abs(int((conf >= locked_tau).sum()) - locked["n_exit"]) <= 2


@needs_model
def test_trained_model_routing_on_real_images():
    """At the locked threshold: an exiting image skips the deep block; a non-exiting one matches baseline."""
    from early_exit.data import load_split, to_tensor
    from early_exit.evaluate import load_locked
    from early_exit.routing import predict_full, predict_routed
    from early_exit.select_threshold import load_model

    tau = load_locked()["threshold"]
    model = load_model()
    calls = {"deep": 0}
    model.deep.register_forward_hook(lambda *_: calls.__setitem__("deep", calls["deep"] + 1))
    x, _ = load_split("test")
    xt = to_tensor(x[:200])
    seen = set()
    for i in range(len(xt)):
        calls["deep"] = 0
        r = predict_routed(model, xt[i : i + 1], tau)
        if r.exited:
            assert calls["deep"] == 0
        else:
            assert calls["deep"] == 1
            assert r.label == predict_full(model, xt[i : i + 1]).label
        seen.add(r.path)
        if not math.isinf(tau) and seen == {"early", "full"}:
            break
    assert "full" in seen


@pytest.mark.skipif(not (PRED.exists() and METRICS.exists() and LOCK.exists()), reason="needs evaluation outputs")
def test_demo_stats_match_saved_test_metrics():
    sys.path.insert(0, str(ROOT / "demo"))
    from demo_core import find_examples, load_cached_predictions, stats_at

    locked = json.loads(LOCK.read_text())
    tau = float(locked["threshold_repr"])
    m = json.loads(METRICS.read_text())
    cache = load_cached_predictions()
    s = stats_at(cache, tau)
    assert s["exit_rate"] == pytest.approx(m["early_exit_rate"])
    assert s["routed_acc"] == pytest.approx(m["routed_acc"])
    assert s["helped"] == m["helped_by_exit"] and s["harmed"] == m["harmed_by_exit"]
    ex = find_examples(cache, tau)
    i = ex["Confidently wrong early exit (highest confidence)"]
    if i is not None:
        assert cache["exit_conf"][i] >= tau and cache["exit_label"][i] != cache["true"][i]
