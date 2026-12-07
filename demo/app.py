"""Local demo: change the threshold, inspect one test image and both predictions.

Usage: python demo/app.py   (then open http://127.0.0.1:7860)
Predictions for the shown image are computed live by the real routing code.
Aggregate test-set numbers at non-locked thresholds are exploratory (computed from cached outputs).
"""

import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))

from demo_core import describe, find_examples, load_cached_predictions, stats_at  # noqa: E402
from early_exit.data import load_split, to_tensor  # noqa: E402
from early_exit.evaluate import load_locked  # noqa: E402
from early_exit.routing import predict_full, predict_routed  # noqa: E402
from early_exit.select_threshold import load_model  # noqa: E402

torch.set_num_threads(1)
LOCKED = load_locked()
TAU = LOCKED["threshold"]
MODEL = load_model()
X_RAW, Y = load_split("test")
X = to_tensor(X_RAW)
CACHE = load_cached_predictions()
EXAMPLES = find_examples(CACHE, TAU)  # chosen at the LOCKED threshold


def show(index: int, threshold: float):
    index = int(np.clip(index, 0, len(X) - 1))
    img = X[index : index + 1]
    routed = predict_routed(MODEL, img, threshold)
    full = predict_full(MODEL, img)
    big = np.kron(X_RAW[index], np.ones((8, 8), dtype=np.uint8))  # 224x224 nearest-neighbour
    s = stats_at(CACHE, threshold)
    label = "locked benchmark setting" if threshold == TAU else "exploratory, post-hoc"
    stats = (f"**Test set at this threshold ({label}):** exit rate {s['exit_rate']:.1%}, "
             f"early-exit acc {s['routed_acc']:.2%}, full-depth acc {s['full_acc']:.2%}, "
             f"difference {s['drop_pp']:+.2f} pp, helped {s['helped']}, harmed {s['harmed']}")
    return big, f"Test image #{index}\n\n" + describe(int(Y[index]), routed, full, threshold, TAU), stats


def jump(name: str):
    idx = EXAMPLES.get(name)
    return gr.update(value=idx if idx is not None else 0)


with gr.Blocks(title="Confidence-Based Early Exit") as app:
    gr.Markdown(f"# Confidence-Based Early Exit for Image Classification\n"
                f"Locked benchmark threshold (selected on validation): **{TAU:.6f}**")
    with gr.Row():
        with gr.Column(scale=1):
            thr = gr.Slider(0.10, 1.0, value=TAU, step=0.0005, label="Exit threshold (exit if confidence ≥ threshold)")
            reset = gr.Button("Reset to locked benchmark setting")
            idx = gr.Number(value=EXAMPLES[next(iter(EXAMPLES))] or 0, precision=0, label="Test image index (0–9999)")
            pick = gr.Dropdown([k for k, v in EXAMPLES.items() if v is not None],
                               label="Jump to an example (chosen at the locked threshold)")
        with gr.Column(scale=1):
            image = gr.Image(label="Input (28×28, shown enlarged)", height=240, width=240)
        with gr.Column(scale=2):
            details = gr.Markdown()
    stats = gr.Markdown()

    pick.change(jump, pick, idx)
    reset.click(lambda: TAU, None, thr)
    for comp in (idx, thr):
        comp.change(show, [idx, thr], [image, details, stats])
    app.load(show, [idx, thr], [image, details, stats])

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1")
